"""Reproduce all frozen-order books, reachability, side and economic bounds."""

from datetime import datetime, timezone
import json
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

from audit_methods import (
    average, calendar_bands, close, compare_fields, outcome_reach, paired_pnl, paths_by_side,
    run_policy, score_brier, score_side, validate_metrics,
)
from verify_development import verify_bound
from verify_paths import PACKET, file_sha, write_once


CONTRASTS = (
    ("ordinary", "cash"), ("ordinary", "fixed"), ("augmented", "cash"),
    ("augmented", "ordinary"), ("augmented", "fixed"),
)
DETAILS = ["gross_bps", "sided_bps", "stop_gap_bps", "target_gap_bps", "reward_risk"]


def read_file(name):
    return pd.read_parquet(PACKET / name)


def compare_frame(a, b, key):
    columns = sorted(a.columns)
    pd.testing.assert_frame_equal(a[columns].sort_values(key).reset_index(drop=True),
                                  b[columns].sort_values(key).reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=3e-11, atol=3e-10)


def full_book_comparison(cfg, name, daily, orders, by_path, got_days, got_orders):
    matched = orders.merge(by_path[["t", "side", *DETAILS]], on=["t", "side"], how="left", validate="one_to_one")
    matched = matched.assign(config_id=cfg, policy=name)
    compare_frame(matched, got_orders, ["date_id", "t"])
    df = daily.assign(config_id=cfg, policy=name, unknown=daily.net.isna(),
                      nominated_signals=daily.eligible - daily["pass"])
    df = df.rename(columns={"scheduled": "scheduled_decisions", "priced": "priced_trades", "known_net": "known_net_bps",
                            "known_stress": "known_stress_bps", "net": "net_bps", "stress": "stress_bps"}).reset_index()
    compare_frame(df[got_days.columns], got_days, ["date_id"])


def matched_edge(sides, selected):
    t = selected.index
    long, short = sides[1].loc[t], sides[-1].loc[t]
    reported = ~long.net_bps.isna() & ~short.net_bps.isna()
    unavailable = long.status.eq(0) | short.status.eq(0)
    priced_twice = long.status.eq(4) & short.status.eq(4)
    results = {
        "selected_clocks": len(t), "resolved_two_side_attempts": int(reported.sum()),
        "two_side_attempts_with_both_priced": int(priced_twice.sum()),
        "counterparty_side_unavailable_attempts": int(unavailable.sum()),
        "unresolved_two_side_attempts": int((~reported & ~unavailable).sum()),
    }
    for label, name in (("normal", "net_bps"), ("stressed", "stress_bps")):
        b, a = long.loc[reported, name], short.loc[reported, name]
        favorite = np.where(selected.loc[reported] == 1, b, a)
        equal = (b.to_numpy() + a.to_numpy()) * .5
        results.update({f"{label}_selected_mean_bps": average(favorite),
                        f"{label}_equal_side_blend_mean_bps": average(equal),
                        f"{label}_selected_minus_blend_mean_bps": average(favorite - equal)})
    return results


def validate_economics(calls, paths, economics, got_days, got_orders, configs):
    all_pairs = {}
    sessions = np.sort(calls.date_id.unique())
    unknown_shared = {}
    checks = 0
    common_data = {}
    for cfg in configs:
        conf = economics["by_config"][str(cfg)]
        sample = calls.loc[calls.config_id.eq(cfg)].sort_values("t")
        book_path = paths.loc[paths.config_id.eq(cfg)]
        side = paths_by_side(book_path)
        actions = {name: sample[field].to_numpy() for name, field in [("ordinary", "ordinary_action"),
                   ("augmented", "plus_action"), ("fixed", "fixed_action")]}
        eligible = sample.eligible.to_numpy(np.int8)
        actions.update(fixed_long=eligible, fixed_short=-eligible, cash=np.zeros_like(eligible))
        books = {}
        for policy, call in actions.items():
            d, o, disposition = run_policy(sample, side, call)
            books[policy] = d, o
            actual_days = got_days.loc[got_days.config_id.eq(cfg) & got_days.policy.eq(policy)]
            actual_orders = got_orders.loc[got_orders.config_id.eq(cfg) & got_orders.policy.eq(policy)]
            full_book_comparison(cfg, policy, d, o, book_path, actual_days, actual_orders)
        year_by_date = sample.drop_duplicates("date_id").set_index("date_id").year
        for span, dates in (("pooled_2020_2021", year_by_date.index),
                            ("2020", year_by_date.index[year_by_date.eq(2020)]),
                            ("2021", year_by_date.index[year_by_date.eq(2021)])):
            report = conf["periods"][span]
            subsets = {}
            for label, (d, o) in books.items():
                subset = (d.loc[dates], o.loc[o.date_id.isin(dates)])
                subsets[label] = subset
                checks += validate_metrics(*subset, report["books"][label], (cfg, span, label))
            for left, right in CONTRASTS:
                title = f"{left}_minus_{right}"
                key = f"config_{cfg:02d}.{title}"
                for stress, kind in ((False, "normal"), (True, "stressed_same_action")):
                    pair, evidence = paired_pnl(subsets[left][0], subsets[right][0], stress)
                    shared = evidence.pop("identical_unknown_residual_candidates")
                    compare_fields(evidence, report["contrasts"][title][kind], (cfg, span, title, kind))
                    checks += len(evidence)
                    if span.startswith("pooled") and not stress:
                        all_pairs[key] = pair
                        unknown_shared[key] = shared
            for label in ("ordinary", "augmented"):
                diag = report["matched_clock_equal_side_diagnostic"][label]
                include = sample.date_id.isin(dates) & (actions[label] != 0)
                nominated = pd.Series(actions[label][include], index=sample.t[include])
                issued = subsets[label][1].set_index("t").side
                for which, sel in (("all_nominated", nominated), ("issued", issued)):
                    rebuilt = matched_edge(side, sel)
                    compare_fields(rebuilt, diag[which], (cfg, span, label, which))
                    checks += len(rebuilt)
        common_data[cfg] = books
    c, intervals = calendar_bands(sessions, all_pairs)
    family = economics["normal_joint_contrast_family"]
    close(c, family["critical_max_abs_standardized_statistic"], "economic max statistic")
    for key, stat in intervals.items():
        compare_fields(stat, family["intervals"][key], key)
    gates = {}
    for cfg, books in common_data.items():
        for name in ("ordinary", "augmented"):
            own = books[name][0]
            allows = own.net.notna().all() and own.net.mean() > 0 and own.stress.mean() > 0
            for control in ("cash", "fixed"):
                matching = intervals[f"config_{cfg:02d}.{name}_minus_{control}"]
                allows = allows and matching["paired_sessions"] == len(own) and (matching["lower_bps"] or 0) > 0
            gates[(cfg, name)] = bool(allows)
        plus = intervals[f"config_{cfg:02d}.augmented_minus_ordinary"]
        gates[(cfg, "incremental_movement")] = bool(gates[(cfg, "augmented")] and
            plus["paired_sessions"] == len(sessions) and (plus["lower_bps"] or 0) > 0)
        for name in ("ordinary", "augmented", "incremental_movement"):
            stated = economics["by_config"][str(cfg)]["economics_gate_pending_independent_verification"][name]
            assert gates[(cfg, name)] == stated["numeric_gate_passed"]
    return {"session_book_rows": len(got_days), "order_book_rows": len(got_orders),
            "coverage_payoff_matched_and_contrast_metrics": checks, "simultaneous_intervals": intervals,
            "critical_max_statistic": c, "shared_unknown_residuals": unknown_shared,
            "numeric_gates": {f"{cfg}.{name}": status for (cfg, name), status in gates.items()}}


def score_summary(period, event, brier, side, sidebooks):
    keys = event.index[period]
    ev = event.loc[keys]
    b = brier.loc[keys]
    s = side.loc[keys]
    known = b.resolved.notna()
    known_df = b.loc[known]
    mean_on_day = known_df.groupby("date_id").mean()
    side_mid = s.loc[s.known_relative].groupby("date_id").mean()
    short, long = sidebooks[-1].loc[keys], sidebooks[1].loc[keys]
    n = int(s.known_relative.sum())
    return {"eligible": len(keys), "sessions": int(ev.date_id.nunique()), "reach_known": int(known.sum()),
            "any_target_lower_count": int(ev.lo.sum()), "any_target_upper_count": int(ev.hi.sum()),
            "definite_long": int(long.target_first_lo.sum()), "possible_long": int(long.target_first_hi.sum()),
            "definite_short": int(short.target_first_lo.sum()), "possible_short": int(short.target_first_hi.sum()),
            "reach_base_rate_known": float(known_df.lo.mean()),
            "ordinary_brier": float(mean_on_day.ordinary_brier.mean()),
            "augmented_brier": float(mean_on_day.augmented_brier.mean()),
            "observed_rate_equal_day": float(mean_on_day.lo.mean()),
            "ordinary_mean_p_equal_day": float(mean_on_day.ordinary_mean.mean()),
            "augmented_mean_p_equal_day": float(mean_on_day.augmented_mean.mean()),
            "sides_paired": n, "side_unknown": len(s) - n,
            "realized_payoff_ties": int(((long.net_bps - short.net_bps) == 0).sum()),
            "ordinary_side_accuracy_equal_day": .5 + float(side_mid.ordinary_minus_chance_resolved.mean()),
            "augmented_side_accuracy_equal_day": .5 + float(side_mid.augmented_minus_chance_resolved.mean())}


def validate_reach(calls, paths, forecasts, configs):
    levels = pd.read_csv(PACKET / "reach/SCORES.csv", dtype={"period": str})
    got_daily = read_file("reach/DAILY.parquet")
    got_intervals = pd.read_csv(PACKET / "reach/INTERVALS.csv")
    days = calls[["date_id", "year"]].drop_duplicates().sort_values("date_id").set_index("date_id").year
    ordinal = ["ordinary_minus_chance", "augmented_minus_chance", "augmented_minus_ordinary"]
    daily_frames = []
    for cfg in configs:
        frame = calls.loc[calls.config_id.eq(cfg)].sort_values("t")
        books = paths_by_side(paths.loc[paths.config_id.eq(cfg)])
        ev = outcome_reach(frame, books[-1], books[1])
        forecasts_cfg = forecasts.loc[forecasts.config_id.eq(cfg)].sort_values("t")
        compare_frame(forecasts_cfg[["date_id", "t", "eligible"]], frame[["date_id", "t", "eligible"]], ["t"])
        brier = score_brier(ev, forecasts_cfg)
        side = score_side(frame, books[-1], books[1])
        rowyears = ev.date_id.map(days)
        for name in ("all", "2020", "2021"):
            period = rowyears.notna() if name == "all" else rowyears.eq(int(name))
            reconstructed = score_summary(period, ev, brier, side, books)
            published = levels.loc[levels.config_id.eq(cfg) & levels.period.eq(name)].squeeze()
            compare_fields(reconstructed, published, (cfg, name, "reach and side levels"))
        for treatment in ("resolved", "adverse", "favorable"):
            same_clock = [("reach", "augmented_minus_ordinary_brier", brier[treatment]),
                          *(("side", name, side[f"{name}_{treatment}"]) for name in ordinal)]
            for family, contrast, metric in same_clock:
                daily = metric.groupby(ev.date_id).mean().to_frame("value")
                daily_frames.append(daily.assign(year=daily.index.map(days), config_id=cfg, family=family,
                                                 contrast=contrast, treatment=treatment).reset_index())
    daily = pd.concat(daily_frames, ignore_index=True)
    compare_frame(daily, got_daily, ["family", "treatment", "config_id", "contrast", "date_id"])
    grades = []
    for (family, treatment), group in daily.groupby(["family", "treatment"]):
        blocks = {}
        for (cfg, contrast), g in group.groupby(["config_id", "contrast"]):
            blocks[(cfg, contrast)] = g.set_index("date_id").value.reindex(days.index)
        critical, stats = calendar_bands(days.index, blocks, draw_kind="choice")
        for (cfg, contrast), row in stats.items():
            got = got_intervals.query("family == @family and treatment == @treatment and config_id == @cfg and contrast == @contrast").squeeze()
            avg = blocks[(cfg, contrast)]
            rebuilt = {"days": row["paired_sessions"], "blocks": row["occupied_blocks"], "estimate": row["mean_bps"],
                       "se": row["standard_error_bps"], "low": row["lower_bps"], "high": row["upper_bps"],
                       "year2020": float(avg.loc[days.eq(2020)].mean()),
                       "year2021": float(avg.loc[days.eq(2021)].mean()), "family_critical": critical}
            compare_fields(rebuilt, got, (family, treatment, cfg, contrast))
            if treatment == "adverse":
                grades.append({"configuration": int(cfg), "family": family, "contrast": contrast, **rebuilt,
                               "positive_simultaneous_lower": rebuilt["low"] is not None and rebuilt["low"] > 0})
    return {"eligible_clock_rows": int(calls.eligible.sum()), "verified_daily_score_rows": len(daily),
            "verified_interval_rows": len(got_intervals), "adverse_intervals": grades}


def verify_chronology(configs, gate, slices):
    gate_hash = file_sha(PACKET / "EVAL_CALL_LOCK.json")
    issue = datetime.fromisoformat(gate["utc"])
    receipts = {}
    for y, path in slices.items():
        locked = verify_bound(path)
        assert locked["config_ids"] == configs and locked["year"] == y
        assert locked["files"]["EVAL_CALL_LOCK.json"] == gate_hash
        assert datetime.fromisoformat(locked["sealed_utc"]) > issue
        boundary = datetime.fromisoformat(f"{y+1}-01-01T00:00:00+00:00" if y < 2021 else "2021-12-21T00:00:00+00:00")
        assert datetime.fromisoformat(locked["source"]["parity_latest_decoded_utc"]) < boundary
        assert all(k.startswith(f"{y}/") for k in locked["source"]["raw_file_sha256"])
        independent = json.loads((PACKET / f"audit/PATH_READBACK_{y}.json").read_bytes())
        assert independent["stage_lock_sha256"] == gate_hash and (independent["checked_rows"] == locked["rows"])
        assert independent["raw_file_sha256"] == locked["source"]["raw_file_sha256"]
        receipts[path] = file_sha(PACKET / path)
    return {"evaluation_lock_sha256": gate_hash, "evaluation_lock_time_utc": issue.isoformat(),
            "evaluation_forecasts_bind_both_heads": True, "raw_paths_bound_after_forecasts": receipts,
            "2022_and_later_observations_opened": 0}


def main():
    gate = verify_bound("EVAL_CALL_LOCK.json")
    configs = gate["selected_config_ids"]
    verify_bound("learn/FORECAST_SEAL.json")
    verify_bound("reach/REACH_FORECAST_SEAL.json")
    chronology = verify_chronology(configs, gate, {y: f"paths/PATHS_{y}.json" for y in (2020, 2021)})
    verify_bound("economics/ECONOMICS_LOCK.json")
    verify_bound("reach/RESULTS.json")
    calls = read_file("learn/2020_2021_FORECASTS.parquet")
    calls["year"] = pd.to_datetime(calls.date_id, unit="D", origin="unix").dt.year
    paths = pd.concat([read_file(f"paths/PATHS_{y}.parquet") for y in (2020, 2021)], ignore_index=True)
    got = json.loads((PACKET / "economics/ECONOMICS.json").read_bytes())
    economics = validate_economics(calls, paths, got, read_file("economics/SESSION_BOOKS.parquet"),
                                   read_file("economics/ORDER_BOOKS.parquet"), configs)
    reach = validate_reach(calls, paths, read_file("reach/REACH_FORECASTS.parquet"), configs)
    result = {"finished_utc": datetime.now(timezone.utc).isoformat(), "configuration_ids": configs,
              "chronology": chronology, "economics_readback": economics, "reach_and_side_readback": reach,
              "verified_artifacts": {p: file_sha(PACKET / p) for p in
                  ("economics/ECONOMICS_LOCK.json", "reach/RESULTS.json", "audit/verify_evaluation.py",
                   "audit/audit_methods.py", "audit/PATH_READBACK_2020.json", "audit/PATH_READBACK_2021.json")}}
    write_once("EVAL_INDEPENDENT_READBACK.json", result)
    print(json.dumps({"economics_readback": {k: economics[k] for k in
        ["session_book_rows", "order_book_rows", "coverage_payoff_matched_and_contrast_metrics", "numeric_gates"]},
        "reach_and_side_readback": reach}, indent=2))


if __name__ == "__main__":
    main()
