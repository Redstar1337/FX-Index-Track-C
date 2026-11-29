"""Recompute the full 2019 search and the dated frozen payout forecasts."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from math import sqrt
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

from audit_methods import common_selection, compare_fields, nominate, paths_by_side, run_policy
from verify_paths import GRID, PACKET, file_sha, write_once


ORDINARY = ["p_price", "p_price_up_minus_down", "return5", "return15", "volatility30", "prior_position",
            "current_range_bps", "prior_range_bps", "spread_bps", "elapsed_sin", "elapsed_cos", "adr_bps"]
FIT_FIELDS = [*ORDINARY, "p_move"]


def verify_bound(relative):
    source = PACKET / relative
    receipt = json.loads(source.read_bytes())
    for name, digest in receipt["files"].items():
        choices = [(root / name).resolve() for root in (PACKET, source.parent)]
        files = {path for path in choices if path.is_relative_to(PACKET) and path.is_file()}
        if len(files) != 1 or file_sha(files.pop()) != digest:
            raise ValueError((relative, name, "bound file missing or changed"))
    return receipt


def local_data(prefix, years):
    frame = prefix.loc[prefix.year.isin(years)].copy().sort_values("t")
    frame["adr_bps"] = 10000 * frame.adr / frame.mid_decision
    assert not frame.t.duplicated().any()
    return frame


def geometry_vector(config, side):
    targets = np.array([.05, .10, .15, .20, .25, .30, .40])
    stops = np.array([.05, .10, .20])
    target, stop, horizon = GRID[config]
    u = float(stop is None)
    t = (target - targets.mean()) / targets.std()
    s = (stop - stops.mean()) / stops.std() if stop is not None else 0
    h = (horizon - 45) / 15
    base = np.array([1., t, t*t, s, s*s, u, h, t*s, t*u, t*h, s*h, u*h])
    return np.r_[base, side * base]


def stored_fit(name):
    source = PACKET / "learn" / name
    obj = json.loads(source.read_bytes())
    matrices = [np.array(obj[k]) for k in ("ordinary_coefficients", "plus_coefficients")]
    if list(obj["features"]) != FIT_FIELDS or obj["ridge"] != .01:
        raise ValueError("stored payout fit does not have the registered model terms")
    return obj, matrices


def scaler(frame):
    f = frame[frame.eligible]
    weights = 1 / f.groupby("date_id").t.transform("size").to_numpy()
    raw = f[FIT_FIELDS].to_numpy()
    centers, scales = [], []
    for series in raw.T:
        keep = np.isfinite(series)
        values, w = series[keep], weights[keep]
        avg = np.average(values, weights=w)
        var = np.average((values-avg)**2, weights=w)
        if np.ptp(values) == 0:
            avg, var = values[0], 1
        centers.append(avg)
        scales.append(sqrt(var))
    return np.asarray(centers), np.asarray(scales)


def design_matrix(frame, means, scales):
    raw = frame[FIT_FIELDS].to_numpy()
    standardized = np.where(np.isfinite(raw), (raw - means) / scales, 0)
    return np.c_[np.ones(len(frame)), standardized]


def verify_fit(frame, paths, receipt, matrices):
    means, scales = scaler(frame)
    np.testing.assert_allclose(means, receipt["feature_means"], rtol=1e-12, atol=3e-12)
    np.testing.assert_allclose(scales, receipt["feature_scales"], rtol=1e-12, atol=3e-12)
    cube = paths[paths.status.isin((1, 4))].copy()
    count = cube.groupby("date_id").t.size()
    assert len(cube) == receipt["labels"] and len(count) == receipt["dates_with_labels"]
    assert (int(count.min()), int(count.max())) == (
        receipt["min_labels_per_supported_date"], receipt["max_labels_per_supported_date"],
    )
    design = design_matrix(frame, means, scales)
    loc = pd.Series(np.arange(len(frame)), index=frame.t)
    max_gradient = []
    for arm, coeff in enumerate(matrices):
        derivative = np.zeros_like(coeff)
        for (config, side), label in cube.groupby(["config_id", "side"], sort=True):
            geo = geometry_vector(int(config), int(side))
            row = loc.loc[label.t].to_numpy()
            x = design[row, :coeff.shape[1]]
            y = label.net_bps.to_numpy()
            weights = 1 / count.loc[label.date_id].to_numpy()
            resid = x @ (geo @ coeff) - y
            derivative += np.outer(geo, (resid*weights) @ x)
        derivative /= len(count)
        derivative += .01 * coeff
        derivative[0, 0] -= .01 * coeff[0, 0]
        error = float(np.max(np.abs(derivative)))
        if error > 2e-10:
            raise AssertionError(("ridge stationarity", arm, error))
        max_gradient.append(error)
    return max_gradient


def readback_forecasts(frame, calls, receipt, matrices, fixed=None):
    x = design_matrix(frame, np.asarray(receipt["feature_means"]), np.asarray(receipt["feature_scales"]))
    keys = frame[["date_id", "t", "eligible"]].reset_index(drop=True)
    errors = []
    for cfg, rows in calls.groupby("config_id", sort=True):
        rows = rows.sort_values("t")
        pd.testing.assert_frame_equal(keys, rows[keys.columns].reset_index(drop=True), check_dtype=False)
        eligible = rows.eligible.to_numpy()
        for name, coefficient in zip(("ordinary", "plus"), matrices, strict=True):
            point = []
            for side, word in ((-1, "short"), (1, "long")):
                g = geometry_vector(int(cfg), side)
                predicted = np.einsum("fg,f,n g->n", coefficient, g, x[:, :coefficient.shape[1]], optimize=True)
                observed = rows[f"{name}_{word}_bps"].to_numpy()
                np.testing.assert_allclose(predicted[eligible], observed[eligible], rtol=1e-10, atol=1e-11)
                if np.any(np.isfinite(observed[~eligible])):
                    raise AssertionError("prediction present on an unavailable clock")
                errors.append(float(np.max(np.abs(predicted[eligible] - observed[eligible]))))
                point.append(observed)
            np.testing.assert_array_equal(nominate(*point, eligible), rows[f"{name}_action"].to_numpy())
        if fixed is not None:
            np.testing.assert_array_equal(np.where(eligible, fixed[str(cfg)], 0), rows.fixed_action)
    return {"configurations": int(calls.config_id.nunique()), "rows": len(calls),
            "action_decisions_checked": len(calls)*(2 + (fixed is not None)),
            "max_abs_forecast_difference_bps": max(errors)}


def verify_ranking(calls, paths, selection):
    books = {}
    for cfg, by_config in calls.groupby("config_id", sort=True):
        history = by_config.sort_values("t")
        side_paths = paths_by_side(paths.loc[paths.config_id.eq(cfg)])
        daily, orders, _ = run_policy(history, side_paths, history.ordinary_action.to_numpy())
        books[int(cfg)] = daily, orders
    ranks, common = common_selection(books)
    published = selection["ranking"]
    assert len(ranks) == 56 and int(common.sum()) == published["common_complete_sessions"]
    assert common.index[~common].tolist() == published["excluded_date_ids"]
    valid = []
    for row in published["rows"]:
        cfg = row["config_id"]
        r = ranks[cfg]
        accepts = (r["common_complete_net_bps_total"] > 0 and r["priced_trades"] >= 50
                   and r["priced_trade_dates"] >= 30 and min(r["wins"], r["losses"]) >= 5)
        compare_fields(dict(r, eligible_win_payoff=accepts), row, ("2019 ordinary", cfg))
        if accepts:
            valid.append(cfg)

    def top(pool, measure):
        return max(pool, key=lambda cfg: (ranks[cfg][measure], ranks[cfg]["common_mean_net_bps_per_session"], -cfg),
                   default=None)

    chosen = {"ev": top(ranks, "common_mean_net_bps_per_session") if common.any() else None,
              "payoff": top(valid, "payoff_ratio"), "win_rate": top(valid, "net_hit_rate")}
    assert chosen == published["selected"]
    fixed = {}
    for cfg in sorted({v for v in chosen.values() if v is not None}):
        subset = calls.loc[calls.config_id.eq(cfg)].sort_values("t")
        side_paths = paths_by_side(paths.loc[paths.config_id.eq(cfg)])
        fixed_books = {}
        for action, name in ((-1, "short"), (1, "long")):
            actions = action * subset.eligible.to_numpy(np.int8)
            fixed_books[name] = run_policy(subset, side_paths, actions)[:2]
        stats, complete = common_selection(fixed_books)
        expected = selection["fixed_by_config"][str(cfg)]
        assert expected["excluded_date_ids"] == complete.index[~complete].tolist()
        for name, row in stats.items():
            compare_fields(row, expected[name], ("2019 fixed policy", cfg, name))
        a = stats["long"]["common_complete_net_bps_total"]
        b = stats["short"]["common_complete_net_bps_total"]
        side = 0 if max(a, b) <= 0 else 1 if a >= b else -1
        assert side == expected["selected_side"]
        fixed[str(cfg)] = side
    return {"profiles": chosen, "qualified_hit_payoff_profiles": valid, "fixed_side_by_configuration": fixed,
            "scheduled_days": len(common), "common_priced_days": int(common.sum()),
            "excluded_2019_date_ids": common.index[~common].tolist()}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("selection", "refit"))
    phase = cli.parse_args().phase
    design = verify_bound("DESIGN_LOCK.json")
    selection = verify_bound("learn/2019_SELECTION.json")
    for y in (2018, 2019):
        verify_bound(f"paths/PATHS_{y}.json")
    prefix = pd.read_parquet(PACKET / "inputs/PREFIX.parquet")
    chain = {"DESIGN_LOCK.json": file_sha(PACKET / "DESIGN_LOCK.json"),
             "learn/2019_SELECTION.json": file_sha(PACKET / "learn/2019_SELECTION.json")}
    if phase == "selection":
        p2018 = pd.read_parquet(PACKET / "paths/PATHS_2018.parquet",
                               columns=["date_id", "t", "side", "config_id", "status", "net_bps"])
        p2019 = pd.read_parquet(PACKET / "paths/PATHS_2019.parquet", columns=[
            "date_id", "t", "side", "config_id", "status", "net_bps", "stress_bps",
            "entry_t", "release_t", "target_first_lo", "target_first_hi",
        ])
        trained, matrices = stored_fit("2018_FIT.json")
        stationary = verify_fit(local_data(prefix, [2018]), p2018, trained, matrices)
        calls = pd.read_parquet(PACKET / "learn/2019_FORECASTS.parquet")
        issued = readback_forecasts(local_data(prefix, [2019]), calls, trained, matrices)
        result = {"refitted_score_gradient_maximum": stationary, "forecast_readback": issued,
                  "ranking": verify_ranking(calls, p2019, selection)}
    else:
        forecast = verify_bound("learn/FORECAST_SEAL.json")
        trained, matrices = stored_fit("2018_2019_REFIT.json")
        paths = pd.concat([pd.read_parquet(PACKET / f"paths/PATHS_{y}.parquet",
                           columns=["date_id", "t", "side", "config_id", "status", "net_bps"])
                           for y in (2018, 2019)], ignore_index=True)
        stationary = verify_fit(local_data(prefix, [2018, 2019]), paths, trained, matrices)
        calls = pd.read_parquet(PACKET / "learn/2020_2021_FORECASTS.parquet")
        issued = readback_forecasts(local_data(prefix, [2020, 2021]), calls, trained, matrices,
                                    forecast["fixed_side_by_config"])
        chain["learn/FORECAST_SEAL.json"] = file_sha(PACKET / "learn/FORECAST_SEAL.json")
        result = {"refitted_score_gradient_maximum": stationary, "forecast_readback": issued}
    result.update({"finished_utc": datetime.now(timezone.utc).isoformat(), "sealed_receipts": chain,
                   "audit_code_sha256": file_sha(PACKET / "audit/verify_development.py"),
                   "audit_method_sha256": file_sha(PACKET / "audit/audit_methods.py"),
                   "reserved_bodies_opened": 0, "evaluation_outcome_bodies_opened": 0})
    write_once("DEVELOPMENT_SELECTION.json" if phase == "selection" else "REFIT_READBACK.json", result)
    print(json.dumps(result if phase == "refit" else {"ranking": result["ranking"], "forecast_readback": issued}))


if __name__ == "__main__":
    main()
