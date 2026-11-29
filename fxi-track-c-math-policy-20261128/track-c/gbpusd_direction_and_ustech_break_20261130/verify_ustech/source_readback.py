"""Verify the USTech score, watch clocks and earlier gate inputs without payoffs."""

from hashlib import file_digest
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
LANE = RUN.parent
ORIGINAL = LANE / "adr_leg_experiment_20261129_r2"
CONFIRM = LANE / "ustech_5m_move_confirmation_20261129"
DEEP = LANE / "market_math_deep_20261129"
COMBINATIONS = DEEP / "17_combinations"
SOLVER = DEEP / "stack_solver_review"
ADVISER = LANE / "post_hold_adviser_review_20261129"
PROBABILITIES = ["converged_additive_p0", "converged_additive_p1", "converged_additive_p2"]
COORDINATES = ["market", "t", "frame", "date_id", "year", "stage", "fill", "exit", "mature",
               "feature_supported"]
PARENT_COLUMNS = [
    "pid", "date_id", "year", "decision", "open_minute", "close_minute", "side",
    "blow", "bhigh", "stop_break", "k", "bstart",
]
COMPONENT_FIELDS = {
    "price_vol": [
        "is_index", "quote_body", "rounded_cost_bps", "return1", "return5", "return15", "return30",
        "volatility5", "volatility30", "past_range30", "spread_bps", "return_1_bps", "return_3_bps",
        "return_5_bps", "tr20_bps", "tr5_tr20", "close_from_open_tr20", "range12_tr20",
        "prior_range_bps", "current_range_bps",
    ],
    "momentum_path": [
        "is_index", "quote_body", "rounded_cost_bps", "macd", "macd_change", "rads_level", "rads_gap",
        "ema174_distance", "path_efficiency30", "path_from_open", "return5", "return15", "volatility30",
    ],
    "geometry_time": [
        "is_index", "quote_body", "rounded_cost_bps", "trend", "remaining_range", "approach",
        "volatility_scale", "remaining_bps", "distance_up", "distance_down", "prior_position", "elapsed_sin",
        "elapsed_cos", "past_range30", "diffusion_tail", "weekday",
    ],
}
STACK_FIELDS = ["trend", "remaining_range", "approach", "volatility_scale", "is_index", "rounded_cost_bps"]


def read_json(path):
    return json.loads(path.read_bytes())


def write_once(path, content):
    if path.exists():
        assert path.read_bytes() == content, path
        return
    with path.open("xb") as handle:
        handle.write(content)


def write_json(path, value):
    write_once(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def pin(path, expected):
    first, second = digest(path), digest(path)
    assert first == second == expected, (path, first, second, expected)
    return first


def epoch_minute(day):
    return int(pd.Timestamp(day, tz="UTC").timestamp() // 60)


def data(path, columns, conditions):
    return pd.read_parquet(path, columns=columns, filters=conditions, use_threads=False)


def source_pins():
    results = {}

    def check(path, expected):
        results[path.relative_to(LANE).as_posix()] = pin(path, expected)

    r2 = read_json(ORIGINAL / "DELIVERY.json")["files"]
    prior = read_json(ORIGINAL / "PRIOR_SEAL_USTech.json")
    original_call_lock = read_json(ORIGINAL / "FORWARD_LOCK.json")["files"]
    for name in ("PRIOR_SEAL_USTech.json", "FORWARD_LOCK.json", "FORWARD_SEAL_USTech.json", "leg_sources.py",
                 "leg_paths.py", "leg_watch.py", "ledger.py", "PROTOCOL.md", "PREFORWARD_REVISIONS.md"):
        check(ORIGINAL / name, r2[name])
    for name in ("PARENTS_USTech_5.parquet", "SESSIONS_USTech.parquet"):
        assert r2[name] == prior["files"][name]
        check(ORIGINAL / name, r2[name])
    check(ORIGINAL / "CALL_USTech_5.parquet", original_call_lock["CALL_USTech_5.parquet"])
    confirm_delivery = read_json(CONFIRM / "DELIVERY.json")["files"]
    for name in ("FROZEN_SETTINGS.json", "VERIFICATION.json", "PROTOCOL.md"):
        check(CONFIRM / name, confirm_delivery[name])
    frozen = read_json(CONFIRM / "FROZEN_SETTINGS.json")
    check(DEEP / "DELIVERY.json", frozen["source_master_sha256"])
    for name in (
        "market_math_deep_20261129/17_combinations/PREFIX_USTech.parquet",
        "market_math_deep_20261129/17_combinations/MODELS.joblib",
        "market_math_deep_20261129/17_combinations/REHEARSAL.json",
        "market_math_deep_20261129/17_combinations/build_combinations.py",
        "market_math_deep_20261129/17_combinations/fit_combinations.py",
        "market_math_deep_20261129/project_features.py",
        "market_math_deep_20261129/stack_solver_review/FORECASTS.parquet",
        "market_math_deep_20261129/stack_solver_review/FORECAST_LOCK.json",
        "market_math_deep_20261129/stack_solver_review/NUMERICAL_HEADS.joblib",
    ):
        check(LANE / name, frozen["inputs"][name])
    solver_lock = read_json(SOLVER / "FORECAST_LOCK.json")
    assert solver_lock["forward_label_tables_opened"] == solver_lock["reserve_rows"] == 0
    assert solver_lock["files"]["FORECASTS.parquet"] == results[
        "market_math_deep_20261129/stack_solver_review/FORECASTS.parquet"
    ]
    return results


def source_roster():
    parents = data(ORIGINAL / "PARENTS_USTech_5.parquet", PARENT_COLUMNS, [("year", ">=", 2017)])
    assert parents.year.between(2017, 2021).all() and parents.pid.is_unique
    assert parents.side.isin([-1, 1]).all() and parents.pid.eq(2 * parents.decision + parents.side.lt(0)).all()
    assert parents.decision.sub(parents.open_minute).eq((parents.k + 1) * 5).all()
    assert parents.decision.add(1).lt(parents.close_minute.sub(1)).all()
    calls = data(ORIGINAL / "CALL_USTech_5.parquet", PARENT_COLUMNS[:7], [("year", ">=", 2017)])
    pd.testing.assert_frame_equal(
        parents.loc[parents.year.ge(2018), PARENT_COLUMNS[:7]].sort_values("pid").reset_index(drop=True),
        calls.loc[calls.year.ge(2018)].sort_values("pid").reset_index(drop=True), check_dtype=False,
    )
    return parents.sort_values("pid").reset_index(drop=True)


def earlier_inference(frame, fitted, additive):
    # Rebuild the frozen feature matrix and class scores without running the original issue command.
    log_odds = []
    for name, fields in COMPONENT_FIELDS.items():
        model = fitted["first_stage"][name]
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])
        probs = model.predict_proba(frame[fields].to_numpy()).clip(1e-9, 1)
        log_odds.append(np.log(probs[:, [0, 2]] / probs[:, [1]]))
    coordinates = np.column_stack([*log_odds, frame[STACK_FIELDS].to_numpy()])
    spec = fitted["meta"]["spec"]["base"]
    known = np.isfinite(coordinates)
    normalized = np.clip(np.where(known, (coordinates - spec["mean"]) / spec["sd"], 0), -6, 6)
    design = np.column_stack([normalized, known])
    np.testing.assert_array_equal(additive.classes_, [0, 1, 2])
    logits = np.log(additive.predict_proba(design).clip(1e-9, 1)) / fitted["temperature"]["additive"]
    return softmax(logits, axis=1)


def join_inputs():
    fitted = joblib.load(COMBINATIONS / "MODELS.joblib")["stocked"]
    additive = joblib.load(SOLVER / "NUMERICAL_HEADS.joblib")["stocked"]["additive"][1]
    feature_cols = sorted(set(STACK_FIELDS).union(*COMPONENT_FIELDS.values()))
    prefix = data(
        COMBINATIONS / "PREFIX_USTech.parquet",
        [*COORDINATES, "last_source_start_minute", *feature_cols],
        [("frame", "==", 5), ("stage", "in", ["select", "forward"])],
    ).sort_values("t").reset_index(drop=True)
    assert prefix.t.is_unique and prefix.market.eq("USTech").all()
    assert prefix.last_source_start_minute.eq(prefix.t - 1).all()
    assert prefix.fill.eq(prefix.t + 1).all() and prefix.exit.eq(prefix.t + 31).all()
    assert prefix.mature.eq(prefix.t + 32).all() and prefix.mature.lt(epoch_minute("2021-12-21")).all()
    prior = prefix.loc[prefix.stage.eq("select")].copy()
    assert prior.t.ge(epoch_minute("2017-07-08")).all() and prior.mature.lt(epoch_minute("2017-12-17")).all()
    ready = prior.feature_supported
    prior.loc[ready, PROBABILITIES] = earlier_inference(prior.loc[ready], fitted, additive)
    forward = data(
        SOLVER / "FORECASTS.parquet", [*COORDINATES, *PROBABILITIES],
        [("market", "==", "USTech"), ("frame", "==", 5), ("scope", "==", "stocked"), ("stage", "==", "forward")],
    ).sort_values("t").reset_index(drop=True)
    reference = prefix.loc[prefix.stage.eq("forward")].reset_index(drop=True)
    pd.testing.assert_frame_equal(reference[COORDINATES], forward[COORDINATES], check_dtype=False)
    assert forward[PROBABILITIES].notna().all(axis=1).eq(forward.feature_supported).all()
    replay = earlier_inference(reference.loc[reference.feature_supported], fitted, additive)
    max_error = abs(replay - forward.loc[forward.feature_supported, PROBABILITIES].to_numpy()).max()
    assert max_error <= 1e-12, max_error
    forward["volatility30"] = reference.volatility30
    forecasts = pd.concat([prior, forward], ignore_index=True)
    forecasts["score"] = forecasts[PROBABILITIES[0]] + forecasts[PROBABILITIES[2]]
    supported = forecasts.loc[forecasts.feature_supported]
    np.testing.assert_allclose(supported[PROBABILITIES].sum(axis=1), 1, rtol=0, atol=2e-14)
    assert supported.score.between(0, 1).all()
    prior_ready = forecasts.loc[forecasts.stage.eq("select") & forecasts.feature_supported].sort_values(
        ["score", "t"], kind="stable",
    )
    weights = 1.0 / prior_ready.groupby("date_id").t.transform("size")
    cumulative = weights.cumsum().to_numpy()
    boundary = prior_ready.score.iloc[np.searchsorted(cumulative, 0.9 * cumulative[-1], side="left")]
    expected = read_json(CONFIRM / "FROZEN_SETTINGS.json")["alert_boundaries"]["additive"]
    assert abs(boundary - expected) <= 1e-14
    parents = source_roster()
    observed = forecasts[["t", "date_id", "stage", "score", "volatility30", "feature_supported"]].rename(
        columns={"t": "decision"},
    )
    roster = parents.merge(observed, on=["date_id", "decision"], how="left", validate="one_to_one", indicator=True)
    daily_forecast_max = forecasts.groupby("date_id").t.max()
    roster["last_forecast"] = roster.date_id.map(daily_forecast_max)
    roster["score_available"] = roster.score.notna()
    roster["vol_available"] = roster.volatility30.notna()
    roster["time_third"] = (roster.decision - roster.open_minute) // 130
    return roster, {
        "selection_scheduled_forecasts": len(prior),
        "selection_issued_forecasts": int(ready.sum()),
        "selection_sessions": int(prior.date_id.nunique()),
        "score_threshold": float(expected),
        "score_threshold_readback": float(boundary),
        "max_forward_probability_error": float(max_error),
    }


def count_support(roster, boundary):
    records = {}
    prior = roster.loc[
        roster.decision.ge(epoch_minute("2017-07-08")) & roster.decision.lt(epoch_minute("2017-12-17"))
    ]
    cohorts = {"2017_selection": prior}
    cohorts.update({str(year): roster.loc[roster.year.eq(year)] for year in range(2017, 2022)})
    cohorts["2018_2021"] = roster.loc[roster.year.ge(2018)]
    for key, frame in cohorts.items():
        common = frame.score_available & frame.vol_available
        records[key] = {
            "watches": len(frame),
            "sessions_with_watches": int(frame.date_id.nunique()),
            "exact_stamp": int(frame._merge.eq("both").sum()),
            "issued_score": int(frame.score_available.sum()),
            "finite_volatility": int(frame.vol_available.sum()),
            "common": int(common.sum()),
            "score_admits_common": int((common & frame.score.ge(boundary)).sum()),
            "after_last_forecast": int(frame.decision.gt(frame.last_forecast).sum()),
            "date_without_forecast": int(frame.last_forecast.isna().sum()),
            "time_thirds_common": [int((common & frame.time_third.eq(i)).sum()) for i in range(3)],
            "time_thirds_score_admits": [
                int((common & frame.score.ge(boundary) & frame.time_third.eq(i)).sum()) for i in range(3)
            ],
        }
    known = read_json(ADVISER / "BREAK_CLOCK_SUPPORT.json")["all"]
    forward = records["2018_2021"]
    assert forward["watches"] == known["watch_records"] == 4148
    assert forward["issued_score"] == known["with_issued_score"] == 3519
    assert forward["after_last_forecast"] == known["after_last_forecast"] == 629
    return records


def raw_metadata():
    source = read_json(LANE / "multi_market_ew" / "SOURCES.json")["archives"]["USTech"]
    manifest = Path(source["manifest"])
    pin(manifest, source["manifest_sha256"])
    assert read_json(manifest)["archive"]["sha256"] == source["sha256"]
    prior = read_json(ORIGINAL / "PRIOR_SEAL_USTech.json")
    forward = read_json(ORIGINAL / "FORWARD_SEAL_USTech.json")
    assert prior["tape"] == forward["tape"] == source["sha256"]
    rows = pq.ParquetFile(source["archive"])
    column = rows.schema.names.index("minute_ms")
    intervals = [rows.metadata.row_group(i).column(column).statistics for i in range(rows.num_row_groups)]
    stop = epoch_minute("2022-01-01") * 60_000
    safe = [i for i, span in enumerate(intervals) if span.max < stop]
    return source, intervals, safe, {
        "archive": source["archive"],
        "sealed_archive_sha256": source["sha256"],
        "manifest_sha256": source["manifest_sha256"],
        "row_groups": len(intervals),
        "wholly_pre_2022_row_groups": safe,
        "excluded_row_groups": sorted(set(range(len(intervals))) - set(safe)),
        "reserve_bodies_read": 0,
    }


def main():
    pins = source_pins()
    roster, forecast = join_inputs()
    support = count_support(roster, forecast["score_threshold"])
    _, _, _, metadata = raw_metadata()
    record = {
        "input_hashes": pins,
        "forecast": forecast,
        "watch_support": support,
        "raw_parquet_footer": metadata,
        "trade_outcome_bodies_opened": 0,
        "fits_run": 0,
    }
    write_json(HERE / "SOURCE_READBACK.json", record)
    print(json.dumps({"forecast": forecast, "support": {k: support[k] for k in ("2017_selection", "2018_2021")}},
                     indent=2))


if __name__ == "__main__":
    main()
