"""Stage the matched physical probability forecasts before opening their targets."""

import json
import os
import sys
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WAVE = ROOT.parents[1] / "market_math_wave1_20261129"
PROTOCOL = "9b14a7e185ebbb032beb0829e91e5fcb94ed48a851390590b1df21ae78d647cd"
WAVE_PIN = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
sys.dont_write_bytecode = True
for limit in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[limit] = "1"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(ROOT.parent))

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
import xgboost as xgb

import market as m
import physics

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
LIMITS = threadpool_limits(limits=1)
GEOM = ["side", "t", "left", "progress", "geometry", "deadline", "above", "below", "offset", "all_cost",
        "normalized_position", "z_fav", "z_bad", "recent_variance", "long_variance",
        "flat_variance", "clock_variance", "shrunken_move"]
RICH = GEOM + ["return15", "return60", "eff15", "eff60", "native_body", "location", "range_used",
               "coverage"] + m.OSC
TREE_PARAMS = {
    "objective": "multi:softprob", "num_class": 3, "tree_method": "hist", "max_depth": 3, "max_bin": 64,
    "eta": .08, "min_child_weight": 20, "lambda": 4., "nthread": 1, "seed": 291129,
}
ROUNDS = 40
PAIRED = (("direct_geometry", "diff_flat"), ("direct_rich", "direct_geometry"),
          ("diff_drift", "diff_flat"), ("diff_time", "diff_flat"), ("diff_mixture", "diff_time"),
          ("diff_mixture", "empirical"), ("residual_geometry", "direct_geometry"),
          ("residual_rich", "direct_rich"))
CALL_MODELS = ("diff_flat", "diff_drift", "diff_time", "diff_mixture", "empirical",
               "direct_geometry", "residual_geometry", "direct_rich", "residual_rich")
BASIS = {n: n for n in m.MARKETS} | {"NQ_padded": "USTech", "NQ_trade": "USTech"}
CALL_FIELDS = m.KEY + ["year", "decision", "mid", "stop", "above", "below", "offset", "adr", "primary_adr",
                       "seen", "issued", "scenario", "indicator_match"]


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(name, value):
    with (ROOT / name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def read_table(name, **kwargs):
    return pd.read_parquet(ROOT / name, use_threads=False, **kwargs)


def write_table(name, value):
    if name.endswith(".csv"):
        value.to_csv(ROOT / name, index=False, mode="x")
        return
    with (ROOT / name).open("xb") as f:
        pq.write_table(pa.Table.from_pandas(value, preserve_index=False), f, compression="zstd")


def seal(name, files, **metadata):
    write_json(name, {"files": {n: sha(ROOT / n) for n in files}, **metadata,
                     "utc": datetime.now(timezone.utc).isoformat()})


def verify(name):
    s = read_json(ROOT / name)
    for n, h in s["files"].items():
        assert sha(ROOT / n) == h, (name, n)
    return s


def register():
    assert sha(ROOT / "PROTOCOL.md") == PROTOCOL
    assert sha(WAVE / "DELIVERY.json") == WAVE_PIN
    write_json("SOLVER_AUDIT.json", physics.audit())
    files = ["PROTOCOL.md", "experiment.py", "market.py", "physics.py", "score.py", "daily.py",
             "SOLVER_AUDIT.json", "../project_features.py", "../native_sources.py", "../BRIEF.md",
             "../SOURCE_MAP.md", "../../market_math_wave1_20261129/DELIVERY.json"]
    seal("REGISTRATION.json", files, solver_verified=True, new_forward_targets_joined=0,
         reserve_start="2022-01-01", geometry=GEOM, rich=RICH, rounds=ROUNDS, tree=TREE_PARAMS,
         geometry_labels=m.GEOMETRY, deadlines=m.FORECASTS, comparisons=PAIRED,
         feature_archive_pin=m.project_features.ARCHIVE_PIN, threads=1,
         numpy=np.__version__, xgboost=xgb.__version__)


def clock_profile(base):
    seen = base[base.seen & base.side.eq(1)].copy()
    variance = seen.v60.where(seen.v60.gt(0), seen.v15.where(seen.v15.gt(0))).median()
    assert np.isfinite(variance) and variance > 0
    groups = seen[seen.v15.gt(0)].groupby(seen.t.floordiv(15)).v15.median()
    values = groups.reindex(range(1, 100)).to_numpy(float)
    values = np.where(np.isfinite(values), values, variance)
    return {"profile": values.tolist(), "fallback": float(variance)}


def derived(frame, stats, deadline=None):
    x = frame.copy()
    h = x.deadline.to_numpy(int) if deadline is None else np.full(len(x), deadline)
    n = h-1
    slot = x.t.floordiv(15).to_numpy() - 1
    profile = np.asarray(stats["profile"])
    fallback = profile[slot]
    recent = x.v15.to_numpy(float)
    past = x.v60.to_numpy(float)
    long = np.where(np.isfinite(past), past, np.where(np.isfinite(recent), recent, fallback)).clip(1e-6)
    recent = np.where(np.isfinite(recent), recent, long).clip(1e-6)
    clock = np.zeros(len(x))
    for j in range(1, max(m.FORECASTS)):
        fslot = (x.t.to_numpy() + j - 1) // 15
        seasonal = np.clip(profile[fslot]/fallback, .35, 3.)
        weight = 2**(-j / 20)
        clock += np.where(j <= n, weight*recent + (1-weight)*long*seasonal, 0.)
    move = np.nan_to_num(x.return60.to_numpy(float))*.10/60
    cap = .35*np.sqrt(long/59)
    x["recent_variance"], x["long_variance"] = recent, long
    x["flat_variance"], x["clock_variance"] = n*long, clock
    x["shrunken_move"] = np.clip(move,-cap,cap)*n
    if deadline is None:
        x["normalized_position"] = (x.below+x.offset)/(x.above+x.below)
        x["z_fav"] = (x.above-x.offset)/np.sqrt(clock)
        x["z_bad"] = (x.below+x.offset)/np.sqrt(clock)
    return x


def variance_regimes(base, stats):
    chosen = base[base.seen & base.side.eq(1) & base.mature_var.notna()]
    x = derived(chosen, stats, deadline=60)
    ratio = (x.mature_var/x.clock_variance).clip(.10, 8.).sort_values().to_numpy()
    assert len(ratio) > 10
    split = len(ratio)//2
    return (float(ratio[:split].mean()), float(ratio[split:].mean()), len(ratio))


def physical(frame, regime):
    common = [frame.above, frame.below, frame.offset]
    p = {
        "diff_flat": physics.passage(*common, frame.flat_variance),
        "diff_drift": physics.passage(*common, frame.flat_variance, frame.shrunken_move),
        "diff_time": physics.passage(*common, frame.clock_variance),
    }
    p["diff_mixture"] = .5 * (
        physics.passage(*common, frame.clock_variance*regime[0])
        + physics.passage(*common, frame.clock_variance*regime[1])
    )
    return p


def state_bins(frame):
    g = frame.geometry.to_numpy(int)
    h = np.searchsorted(m.FORECASTS, frame.deadline.to_numpy(int))
    slot = np.digitize(frame.progress, [1/3, 2/3])
    z = np.digitize(np.minimum(frame.z_fav, frame.z_bad), [0., .25, .50, 1., 1.5, 2.5])
    skew = np.digitize(frame.normalized_position, [.20, .40, .50, .60, .80])
    return (((g*3+h)*3+slot)*7+z)*6+skew


def empirical(frame, y, weights):
    bins = state_bins(frame)
    n = 4*3*3*7*6
    weighted = np.bincount(bins*3+y, weights=weights, minlength=3*n).reshape(n,3)
    outer = weighted.reshape(4*3,3*7*6,3).sum(axis=1)
    broad = (outer+1)/(outer.sum(axis=1, keepdims=True)+3)
    broad = np.repeat(broad, 3*7*6, axis=0)
    return (weighted+40*broad)/(weighted.sum(axis=1,keepdims=True)+40)


def offset(anchor):
    base = .5*np.log(np.maximum(anchor, .001))
    return (base - base.mean(axis=1,keepdims=True)).astype("float32")


def dmatrix(frame, columns, **params):
    return xgb.DMatrix(frame[columns].to_numpy("float32"), nthread=1, feature_names=columns, **params)


def classes(masks):
    return np.select([masks == 1, masks == 2, masks == 4], [0, 1, 2], default=-1).astype("int8")


def fit_one(base, label):
    clock = clock_profile(base)
    regime = variance_regimes(base, clock)
    bundle = {"clock": clock, "regime": regime, "trees": {}}
    if label.empty:
        return bundle, {"train_paid_days": 0, "train_resolved": 0}
    sc = m.expand(base, "reference", possible_only=True).merge(label, on=m.KEY, validate="one_to_one")
    classes_all = classes(sc["mask"].to_numpy())
    known = classes_all >= 0
    y = classes_all[known]
    x = derived(sc.loc[known], clock)
    days = x.date_id.nunique()
    counts = {"train_paid_days": int(sc.loc[sc["mask"].gt(0), "date_id"].nunique()),
              "train_resolved_days": int(days), "train_resolved": int(len(x)),
              "class_counts": np.bincount(y, minlength=3).tolist()}
    if (days < 70) or (len(np.unique(y)) < 3):
        return bundle, counts
    weight = m.upstream.weights(x.date_id)
    bundle["empirical"] = empirical(x,y,weight)
    probs = physical(x,regime)
    anchor = offset(probs["diff_mixture"])
    uninformative = np.zeros_like(anchor)
    for name, cols in (("geometry",GEOM), ("rich",RICH)):
        data = dmatrix(x, cols, label=y, weight=weight, base_margin=uninformative)
        model = xgb.train(TREE_PARAMS, data, num_boost_round=ROUNDS)
        bundle["trees"][f"direct_{name}"] = bytes(model.save_raw(raw_format="ubj"))
        data.set_base_margin(anchor)
        model = xgb.train(TREE_PARAMS, data, num_boost_round=ROUNDS)
        bundle["trees"][f"residual_{name}"] = bytes(model.save_raw(raw_format="ubj"))
    return bundle, counts


def call(inst, basis, base, bundle):
    s = m.expand(base, basis)
    on = s.scenario
    x = s[on]
    p = {}
    if len(x):
        a = derived(x,bundle["clock"])
        p = physical(a,bundle["regime"])
        fitted = bool(bundle["trees"])
        if fitted:
            p["empirical"] = bundle["empirical"][state_bins(a)]
            families = (("geometry",GEOM),) if basis.startswith("NQ") else (("geometry",GEOM),("rich",RICH))
            anchor = offset(p["diff_mixture"])
            for name, cols in families:
                data = dmatrix(a, cols, base_margin=np.zeros_like(anchor))
                for model in ("direct", "residual"):
                    key = f"{model}_{name}"
                    if model == "residual":
                        data.set_base_margin(anchor)
                    fit = xgb.Booster(model_file=bytearray(bundle["trees"][key]))
                    p[key] = fit.predict(data)
    columns = {}
    for name in CALL_MODELS:
        pr = p.get(name,np.full((len(x),3), np.nan))
        if name in p:
            assert np.isfinite(pr).all() and np.max(np.abs(pr.sum(axis=1)-1)) < 2e-6
        for c in range(3):
            columns[f"{name}_{c}"] = pr[:,c].astype("float32")
    return s[CALL_FIELDS].join(pd.DataFrame(columns,index=x.index))


def fit():
    verify("REGISTRATION.json")
    paths = []
    details = {}
    for n in m.MARKETS:
        base, y, source, traces = m.build(n,n,["fit"],fit=True)
        bundle, counts = fit_one(base, y)
        path = f"FIT_{n}.joblib"
        with (ROOT/path).open("xb") as dest:
            joblib.dump(bundle,dest,compress=2)
        paths.append(path)
        details[n] = {**counts, "fit_candidate_sides": len(base), "qualified_adr_days": int(
            base.loc[base.adr.gt(0), "date_id"].nunique()),
            "primary_adr_days": int(base.loc[base.primary_adr.gt(0), "date_id"].nunique()),
            "last_candidate_day": str(pd.to_datetime(base.date_id.max(),unit="D").date()),
            "fitted_models": list(bundle["trees"]), "ratio_regimes": bundle["regime"], "source": source,
            "feature_prefix_trace": traces}
        print("trained", n, counts, flush=True)
    write_json("TRAINING.json",details)
    seal("FIT_LOCK.json",["REGISTRATION.json","TRAINING.json",*paths],forward_targets_joined=0,
         latest_source_label_before="2016-12-19")


def issue():
    verify("FIT_LOCK.json")
    files = []
    audit = {}
    for basis, market in BASIS.items():
        phases = ("forward",) if basis.startswith("NQ") else ("gate","forward")
        bundle = joblib.load(ROOT/f"FIT_{market}.joblib")
        base, _, source, traces = m.build(market,basis,phases)
        assert base.year.max()<2022
        q = call(market,basis,base,bundle)
        path = f"CALLS_{basis}.parquet"
        write_table(path,q)
        files.append(path)
        audit[basis] = {"source":source,"feature_prefix_trace":traces,"rows":len(q),"issued":int(q.scenario.sum())}
        print("issued",basis,len(q),int(q.scenario.sum()),flush=True)
    write_json("FORECAST_SOURCE.json",audit)
    seal("FORECAST_LOCK.json",["FIT_LOCK.json","FORECAST_SOURCE.json",*files],forward_targets_joined=0,
         max_decision_date="2021-12-20")


def grade():
    verify("FORECAST_LOCK.json")
    paths, traces = [], {}
    for basis, market in BASIS.items():
        columns = m.KEY+["scenario","mid","stop","above","decision"]
        q = read_table(f"CALLS_{basis}.parquet",columns=columns)
        y, source, replay = m.grade(market,basis,q)
        path = f"LABELS_{basis}.parquet"
        write_table(path,y)
        paths.append(path)
        traces[basis] = {"source":source,"quotes":replay,"paid_count":int(y["mask"].gt(0).sum())}
        print("labeled",basis,traces[basis]["paid_count"],flush=True)
    write_json("QUOTE_REPLAY.json",traces)
    seal("LABEL_LOCK.json",["FORECAST_LOCK.json","QUOTE_REPLAY.json",*paths],reserve_decoded=False)


if __name__ == "__main__":
    {"register":register,"fit":fit,"issue":issue,"grade":grade}[sys.argv[1]]()
