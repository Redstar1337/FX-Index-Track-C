"""Fit static weekly and multi-session range calls using only mature prior labels."""
from io import BytesIO
import warnings

import weekly_data as d
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor

FEATURES = [
    "weekday", "remaining_sessions", "equivalent_left", "elapsed_share",
    "current_span", "span", "current_location", "week_location", "previous_daily",
    "adr5", "adr20", "daily_sd", "range_regime", "previous_week",
]
RULERS = {"awr10": "awr10", "awr14": "awr14", "awr20": "awr20", "p80": "weekly_p80"}
MEMBERS = ["empirical", "core_linear", "ordinary", *RULERS, "hgb_ordinary", "hgb_awr14"]
QUANTILES = (.10, .80, .90)
TAGS = ("q10", "q80", "q90", "p")
MODEL_OPT = dict(max_iter=20, max_leaf_nodes=5, min_samples_leaf=10, learning_rate=.08,
                 early_stopping=False, random_state=291105)
TRAIN_CUT = d.minute("2016-12-19")
GATE_CUT = d.minute("2017-12-18")
NATIVE_CUT = d.minute("2018-01-01")
warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options detected:.*threads")


def fit_empirical(t):
    groups = {-1: t}
    groups.update({int(k): v for k, v in t.groupby("remaining_sessions") if len(v) >= 12})
    return {
        k: [*np.quantile(g.y_lo, QUANTILES), (g.barrier.sum()+.5)/(len(g)+1)]
        for k, g in groups.items()
    }


def frame_x(x, cols):
    matrix = x[cols].to_numpy("float64")
    return np.where(np.isfinite(matrix), matrix, np.nan)


def preprocess(x):
    first = pd.DataFrame(x).median().fillna(0).to_numpy()
    raw = np.where(np.isnan(x), first, x)
    scale = raw.std(axis=0)
    return first, raw.mean(axis=0), np.where(scale > 1e-10, scale, 1.)


def linear_x(data, pre):
    missing = np.isnan(data)
    fill, center, scale = pre
    raw = np.where(missing, fill, data)
    return np.column_stack(((raw-center)/scale, missing))


def direct(t, cols, hgb):
    x = frame_x(t, cols)
    pre = None
    if not hgb:
        pre = preprocess(x)
        x = linear_x(x, pre)
    regressors = []
    for q in QUANTILES:
        if hgb:
            est = HistGradientBoostingRegressor(**MODEL_OPT, loss="quantile", quantile=q)
        else:
            est = QuantileRegressor(quantile=q, alpha=.02, solver="highs", solver_options={"threads": 1})
        regressors.append(est.fit(x, t.y_lo.to_numpy()))
    classifier = None
    if t.barrier.sum() >= 6 and (t.barrier == 0).sum() >= 6:
        classifier = HistGradientBoostingClassifier(**MODEL_OPT) if hgb else LogisticRegression(C=.35, max_iter=250)
        classifier.fit(x, t.barrier.to_numpy())
    return dict(columns=cols, preprocessing=pre, quantiles=regressors, probability=classifier)


def forecast(model, x, arm):
    if arm == "empirical":
        return np.array([model.get(int(row), model[-1]) for row in x.remaining_sessions])
    values = frame_x(x, model["columns"])
    if model["preprocessing"] is not None:
        values = linear_x(values, model["preprocessing"])
    q = np.column_stack([m.predict(values) for m in model["quantiles"]])
    p = np.full(len(x), np.nan)
    if model["probability"] is not None:
        p = model["probability"].predict_proba(values)[:, 1]
    return np.column_stack((np.sort(np.maximum(q, 0), axis=1), p))


def fits():
    d.verify("INPUTS.json")
    early = d.verify("OUTCOMES_prior.json")
    assert early["observed"] > 0
    x = d.read_frame(d.ROOT/"CHECKPOINTS.parquet")
    y = d.read_frame(d.ROOT/"OUTCOMES_prior.parquet")
    z = x.merge(y, on=d.KEY, how="left", validate="one_to_one")
    assert z.loc[z.week.ge("2018-01-01"), "state"].isna().all()
    models, roster, calls = {}, [], []
    status_cols = d.KEY + ["frame", "ordinal", "session", "decision_minute", "mature_minute",
                          "matched", "available", "issue_status", "remaining_sessions", "awr14"]
    for (series, ckpt, period), g in z.groupby(["series", "checkpoint", "horizon"], sort=False):
        readout = g[g.week.ge("2017-01-01")].copy()
        readout["phase"] = np.where(readout.week.ge("2018-01-01"), "forward", "gate")
        cutoff = NATIVE_CUT if series in d.NATIVE else TRAIN_CUT
        tr = g[g.available & g.state.eq("complete") & g.mature_minute.lt(cutoff)]
        eligible = readout.available & ((series not in d.NATIVE) | readout.phase.eq("forward"))
        only_matched = tr[tr.matched]
        metadata = dict(series=series, checkpoint=ckpt, horizon=period,
                        core_weeks=len(tr), awr14_weeks=int(tr.awr14.notna().sum()), matched_weeks=len(only_matched),
                        fit_before_minute=cutoff, last_mature_minute=tr.mature_minute.max())
        out = readout[status_cols+["phase"]].copy()
        for arm in MEMBERS:
            core = arm in ("empirical", "core_linear")
            hgb = arm.startswith("hgb")
            t = tr if core else only_matched
            floor = 12 if arm == "empirical" else 52 if hgb else 35
            sel = eligible if core else eligible & readout.matched
            estimates = np.full((len(out), 4), np.nan)
            cols = list(FEATURES)
            ruler = RULERS.get(arm, "awr14" if arm == "hgb_awr14" else None)
            if ruler:
                cols += [f"consumed_{ruler}", f"scale_{ruler}"]
            if len(t) >= floor:
                assert t.week.is_unique and t.mature_minute.lt(cutoff).all()
                model = fit_empirical(t) if arm == "empirical" else direct(t, cols, hgb)
                if sel.any():
                    estimates[sel.to_numpy()] = forecast(model, readout[sel], arm)
                models[(series, ckpt, period, arm)] = model
            roster.append({
                **metadata, "arm": arm, "training_weeks": len(t), "fit": len(t) >= floor,
                "training_events": int(t.barrier.sum()), "calls": int(np.isfinite(estimates[:, 1]).sum()),
                "probability_calls": int(np.isfinite(estimates[:, 3]).sum()),
            })
            for estimate, tag in zip(estimates.T, TAGS, strict=True):
                out[f"{arm}_{tag}"] = estimate
        calls.append(out)
        if period == "H5":
            print("fit", series, ckpt, "core", len(tr), "matched", len(only_matched), flush=True)
    f = pd.concat(calls, ignore_index=True)
    assert not f.duplicated(d.KEY).any() and sorted(f.phase.unique()) == ["forward", "gate"]
    buf = BytesIO()
    joblib.dump(models, buf, compress=3)
    with (d.ROOT/"MODELS.joblib").open("xb") as fh:
        fh.write(buf.getbuffer())
    d.write("TRAINING.csv", pd.DataFrame(roster))
    d.write("CALLS.parquet", f)
    d.seal("FORECAST_LOCK.json", ["INPUTS.json", "OUTCOMES_prior.json", "weekly_fit.py", "weekly_score.py",
                                  "MODELS.joblib", "TRAINING.csv", "CALLS.parquet"],
           new_forward_labels_joined=0, fitted_models=len(models), supported_call_rows=int(f.empirical_q80.notna().sum()))


if __name__ == "__main__":
    fits()
