"""Prepare the USTech alert using only immutable 2013–21 experiment artifacts."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from math import ceil, sqrt
import os
from pathlib import Path
from statistics import NormalDist
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import joblib
import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
DEEP = LANE / "market_math_deep_20261129"
MAIN = DEEP / "17_combinations"
SOLVER = DEEP / "stack_solver_review"
REVIEW = LANE / "market_math_independent_reviews_20261129"
MASTER = "75435827524ff91227a0f34a7b68104787eb277c75c33a303ba1273674ade498"
ADVISERS = "63d65dd48bf4af6cff71f6bc2bd9a57dee96bf5cdda2dd8f48e7a07e255a3847"
STOP = pd.Timestamp("2021-12-21", tz="UTC")
KEY = ["market", "date_id", "t", "fill", "exit", "mature"]


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(name, record):
    raw = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    target = HERE / name
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError(f"Existing evidence differs for {name}")
    else:
        with target.open("xb") as handle:
            handle.write(raw)


def register():
    current = {n: sha(HERE / n) for n in ("PROTOCOL.md", "freeze.py")}
    path = HERE / "DESIGN_LOCK.json"
    if path.exists():
        assert read(path)["files"] == current
        return
    put("DESIGN_LOCK.json", {"files": current, "issued_utc": datetime.now(timezone.utc).isoformat(),
                             "independent_rows_opened": 0, "primary": "USTech 5m 30-minute 10-bp occurrence"})


def source_pins():
    assert sha(DEEP / "DELIVERY.json") == MASTER and sha(REVIEW / "DELIVERY.json") == ADVISERS
    master = read(DEEP / "DELIVERY.json")
    refs = {str((DEEP / n).relative_to(LANE).as_posix()): master["files"][n] for n in
            ("reviews/17_AUDIT.json", "stack_solver_review/DELIVERY.json", "stack_solver_review/NUMERICAL_HEADS.joblib",
             "stack_solver_review/FORECASTS.parquet", "stack_solver_review/FORECAST_LOCK.json",
             "stack_solver_review/review_solver.py", "project_features.py")}
    audit_file = DEEP / "reviews/17_AUDIT.json"
    assert sha(audit_file) == master["files"]["reviews/17_AUDIT.json"]
    study_files = read(audit_file)["local_artifacts"]
    assert study_files["DELIVERY.json"] == master["experiments"]["17"]["delivery_sha256"]
    for name in ("DELIVERY.json", "PROTOCOL.md", "build_combinations.py", "fit_combinations.py", "MODELS.joblib",
                 "REHEARSAL.json", "SOURCE_USTech.json", "PREFIX_USTech.parquet", "EARLIER_USTech.parquet",
                 "CALENDAR_USTech.csv", "FORECAST_LOCK.json"):
        refs[(MAIN / name).relative_to(LANE).as_posix()] = study_files[name]
    for name in ("ATTRIBUTION_INTERVALS.csv", "ATTRIBUTION_VERIFIED.json", "COMPARISON.md"):
        refs[(REVIEW / name).relative_to(LANE).as_posix()] = read(REVIEW / "DELIVERY.json")["files"][name]
    for name, expected in refs.items():
        assert sha(LANE / name) == expected, name
    return refs


def stage_prefix(stage):
    data = pd.read_parquet(MAIN / "PREFIX_USTech.parquet",
                           filters=[("stage", "==", stage), ("frame", "==", 5)], use_threads=False)
    assert not data.empty and not data.duplicated(KEY).any()
    assert data.market.eq("USTech").all() and data.frame.eq(5).all() and data.stage.eq(stage).all()
    assert data.last_source_start_minute.eq(data.t - 1).all()
    assert data["fill"].eq(data.t + 1).all() and data["exit"].eq(data.t + 31).all()
    assert data.mature.eq(data.t + 32).all()
    assert pd.to_datetime(data.mature, unit="m", utc=True).max() < STOP
    return data.sort_values("t").reset_index(drop=True)


def session_weights(frame):
    return (1.0 / frame.groupby("date_id")["t"].transform("size")).to_numpy()


def quantiles(values, weights, fractions):
    x = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(x)
    assert valid.any() and np.all(weights[valid] > 0)
    order = np.argsort(x[valid], kind="stable")
    coordinates = x[valid][order]
    cum = np.cumsum(weights[valid][order])
    return coordinates[np.searchsorted(cum, np.asarray(fractions) * cum[-1], side="left")]


def cells(frame, breaks):
    local = pd.to_datetime(frame.t, unit="m", utc=True).dt.tz_convert("America/New_York")
    elapsed = (60 * local.dt.hour + local.dt.minute - 570).to_numpy()
    assert np.all((elapsed >= 5) & (elapsed <= 355) & (elapsed % 5 == 0))
    vol = frame.volatility30.to_numpy()
    volbin = np.where(np.isfinite(vol), np.searchsorted(breaks, vol, side="right"), 4)
    return (elapsed // 130) * 5 + volbin


def earlier_rate_table():
    pref = stage_prefix("fit")
    earlier = pd.read_parquet(MAIN / "EARLIER_USTech.parquet", columns=[*KEY, "label"],
                              filters=[("stage", "==", "fit")], use_threads=False)
    obs = pref.loc[pref.feature_supported].merge(earlier, on=KEY, how="left", validate="one_to_one").dropna(subset=["label"])
    assert pd.to_datetime(obs.mature, unit="m", utc=True).max() < pd.Timestamp("2016-12-17", tz="UTC")
    y = obs.label.ne(1).to_numpy(dtype=float)
    assert obs.label.isin([0, 1, 2]).all()
    w = session_weights(obs)
    cuts = quantiles(obs.volatility30, w, [.25, .5, .75])
    groups = cells(obs, cuts)
    totals = np.bincount(groups, weights=w, minlength=15)
    successes = np.bincount(groups, weights=w*y, minlength=15)
    overall = np.average(y, weights=w)
    rates = (successes + overall) / (totals + 1)
    assert len(rates) == 15 and np.all((rates > 0) & (rates < 1))
    return {"n": len(obs), "days": int(obs.date_id.nunique()), "overall": float(overall),
            "volatility30_quartiles": cuts.tolist(), "cell_rates": rates.tolist(),
            "observed_rows_per_cell": np.bincount(groups, minlength=15).tolist(),
            "equal_day_exposure_per_cell": totals.tolist()}


def score_known_prefix(frame, fitted, converged, simple):
    import fit_combinations as f
    source = frame[frame.feature_supported].copy()
    component = f.component_calls(source, fitted["first_stage"])
    matrix = f.stack_variants(source, component, fitted["meta"]["spec"])["additive"]
    three = f.temp_scale(converged.predict_proba(matrix), fitted["temperature"]["additive"])
    single = f.temp_scale(component["price_vol"], fitted["temperature"]["price_vol"])
    for p in (three, single):
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=2e-14, rtol=0)
    result = source[KEY].copy()
    result["additive"] = three[:, 0] + three[:, 2]
    result["price_vol"] = single[:, 0] + single[:, 2]
    result["simple"] = np.asarray(simple["cell_rates"])[cells(source, simple["volatility30_quartiles"])]
    return result


def prepare():
    design = read(HERE / "DESIGN_LOCK.json")
    for name, expected in design["files"].items():
        assert sha(HERE / name) == expected
    inputs = source_pins()
    sys.path.insert(0, str(MAIN))
    import fit_combinations as f
    fitted = joblib.load(MAIN / "MODELS.joblib")["stocked"]
    continued = joblib.load(SOLVER / "NUMERICAL_HEADS.joblib")["stocked"]["additive"][1]
    assert fitted["best_single"] == "price_vol"
    assert sklearn.__version__ == read(SOLVER / "FORECAST_LOCK.json")["sklearn"]
    simple = earlier_rate_table()
    gate = stage_prefix("select")
    assert gate.year.eq(2017).all() and gate.t.ge(f.SELECTION_START).all() and gate.mature.lt(f.REHEARSAL_CUT).all()
    gate_calls = score_known_prefix(gate, fitted, continued, simple)
    w = session_weights(gate_calls)
    thresholds = {k: float(quantiles(gate_calls[k], w, [.9])[0]) for k in ("additive", "price_vol", "simple")}
    gate_activity = {k: float(np.average(gate_calls[k].ge(cut).astype(float), weights=w)) for k, cut in thresholds.items()}
    published = pd.read_csv(REVIEW / "ATTRIBUTION_INTERVALS.csv")
    row = published.query("market=='USTech' and scope=='stocked' and clock==5 and solver=='converged' "
                          "and control=='best_single' and metric=='brier_move'").iloc[0]
    minimum = float(row.gain / 3)
    assert abs(minimum - .00374071619844) < 1e-12
    lock = {"design_sha256": sha(HERE/"DESIGN_LOCK.json"), "source_master_sha256": MASTER,
            "review_master_sha256": ADVISERS, "inputs":inputs, "primary_models":{"model_family":"stocked",
            "additive":"NUMERICAL_HEADS.joblib [stocked][additive][1] with original temperature",
            "component":"original frozen price_vol with original temperature"}, "simple_reference":simple,
            "alert_boundaries":thresholds, "threshold_source":{"stage":"2017 select features, outcomes unused",
            "scheduled":len(gate), "issued":len(gate_calls),"represented_sessions":int(gate_calls.date_id.nunique()),
            "actual_earlier_session_weighted_alert_fraction":gate_activity}, "minimum_binary_brier_gain":minimum,
            "software":{"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
    put("FROZEN_SETTINGS.json", lock)

    # Prove the deployment heads match the earlier issued archive without opening development outcome files.
    dev = stage_prefix("forward")
    moved = score_known_prefix(dev, fitted, continued, simple)
    old = pd.read_parquet(SOLVER/"FORECASTS.parquet", filters=[("market","==","USTech"),("frame","==",5),("scope","==","stocked")],
                          columns=[*KEY,"feature_supported","converged_additive_p0","converged_additive_p2",
                                   "best_single_p0","best_single_p2"], use_threads=False)
    pd.testing.assert_frame_equal(dev[[*KEY,"feature_supported"]], old[[*KEY,"feature_supported"]].sort_values("t").reset_index(drop=True),
                                  check_dtype=False)
    paired = moved.merge(old[old.feature_supported],on=KEY,validate="one_to_one")
    assert len(paired)==len(moved)==int(old.feature_supported.sum())
    errors={}
    for name, ref in (("additive","converged_additive"),("price_vol","best_single")):
        observed = paired[f"{ref}_p0"] + paired[f"{ref}_p2"]
        delta = np.abs(observed-paired[name]).max()
        assert delta <= 1e-12, (name,delta)
        errors[name]=float(delta)
    # Transparent planning approximation using only the already reported development standard error.
    se=float(row.se/1.5)
    critical=NormalDist().inv_cdf(1-.05/(2*2))
    planned=ceil(float(row.blocks)*(se*(critical+NormalDist().inv_cdf(.8))/minimum)**2)
    receipt={"frozen_settings_sha256":sha(HERE/"FROZEN_SETTINGS.json"), "development_source_clocks":len(dev),
             "development_issued":len(paired),"development_sessions":int(dev.date_id.nunique()),"unissued":len(dev)-len(paired),
             "maximum_probability_difference_from_archived":errors,"original_binary_brier_gain":float(row.gain/1.5),
             "planning":{"historical_binary_SE":se,"historical_calendar_blocks":int(row.blocks),
                         "approx_blocks_for_80pct_at_half_effect_against_single":planned,
                         "normal_bonferroni_critical_for_two_comparisons":critical,
                         "interpretation":"Stationary precision approximation for rejecting zero at half effect against the price component only. It excludes the point floor, second comparator, future missingness and regime drift."},
             "new_independent_observations":0,"development_outcome_bodies_opened":0,"new_trade_models":0,
             "new_orders":0,"simple_reference_estimated_on":"earlier 2013–16 only"}
    put("VERIFICATION.json",receipt)
    print(json.dumps({"issued_reproduced":len(paired),"scheduled":len(dev),"days":int(dev.date_id.nunique()),
                      "max_discrepancy":errors,"thresholds":thresholds,"reference_n":simple["n"],"reference_days":simple["days"],
                      "plan_blocks":planned,"independent_observations_opened":0}))


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    elif sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        raise SystemExit("Use register or prepare. Both entry points use pre-2022 evidence.")
