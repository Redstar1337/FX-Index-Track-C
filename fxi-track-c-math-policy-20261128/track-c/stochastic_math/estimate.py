"""Matched local fits, distribution forecasts, and discrete event hazards."""
from io import BytesIO
import sys
from datetime import datetime, timezone
import history as h
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erfcx, ndtr, stdtr, stdtrit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

CORE_COLS = h.BASE + ["last_mag", "last_sign", "zero_part", "up_part", "tick_vol", "drift_rel",
    "vol_rel", "span", "absq0", "absq1", "absq2", *[k + str(i) for i in range(4) for k in ("knot", "signedknot")]]
OPT = dict(max_iter=45, max_leaf_nodes=5, min_samples_leaf=70, learning_rate=.055,
           l2_regularization=4., early_stopping=False, random_state=206)
DIG_ARMS = tuple(tag + "_" + ref for tag in h.DIGITS for ref in ("benford", "empirical", "uniform"))
LOCAL_ARMS = ("local", *h.CODES, *h.SPECTRA, *DIG_ARMS, "shuffled")
ARMS = ("gbm0", "gbm_drift", *LOCAL_ARMS)
RAW_ARMS = tuple("raw_" + n for n in h.SPECTRA)
FLAGS = ("down", "tie", "up", "q10", "q50", "q90")


def reference_features(frame, core):
    arrays, refs = {}, {}
    slots = frame.slot.to_numpy()
    for tag in h.DIGITS:
        positives, negatives = [frame[[f"{tag}_{sign}{i}" for i in range(1, 10)]].to_numpy()
                                for sign in ("p", "n")]
        for ref in ("benford", "uniform", "empirical"):
            key = tag + "_" + ref
            priors = []
            for values in (positives + negatives, positives, negatives):
                dist = np.tile(h.BEN if ref == "benford" else np.full(9, 1/9), (4, 1))
                if ref == "empirical":
                    for s in range(4):
                        hist = values[core & (slots == s)].sum(axis=0) + .5
                        dist[s] = hist / hist.sum()
                priors.append(dist)
            distances = []
            for counts, prior in zip((positives + negatives, positives, negatives), priors):
                p = prior[slots]
                observed = (counts + 9 * p) / (counts.sum(axis=1, keepdims=True) + 9)
                distances.append(.5 * abs(observed - p).sum(axis=1))
            arrays[key] = np.column_stack([distances[0], distances[1] - distances[2]])
            refs[key] = priors
    return arrays, refs


def input_matrices(f, core):
    base = f[CORE_COLS].to_numpy()
    groups = {c: f[[c + "_" + k for k in h.COLNAMES]].to_numpy() for c in h.CODES}
    for name in h.SPECTRA:
        groups[name] = np.column_stack([f[name + "_mean"] / f.s0, np.log(f[name + "_scale"] / f.s0)])
    digit, refs = reference_features(f, core)
    groups.update(digit)
    matrices = {name: np.column_stack([base, value]) for name, value in groups.items()}
    matrices.update(local=base, shuffled=base)
    assert all(np.isfinite(x).all() for x in matrices.values())
    return matrices, refs


def fit_heads(x, y):
    loc = HistGradientBoostingRegressor(**OPT).fit(x, np.clip(y, -8., 8.))
    moment = HistGradientBoostingRegressor(**OPT).fit(x, np.minimum(y*y, 36))
    return loc, moment


def normal_parameters(heads, x, budget):
    mu = heads[0].predict(x)
    second = heads[1].predict(x)
    sd = np.sqrt(np.maximum(.04, second - mu*mu))
    return budget * mu, budget * sd


def scale_multiplier(y, mu, scale, cal):
    ratio = np.abs(y[cal] - mu[cal]) / scale[cal]
    return float(np.clip(np.quantile(ratio, .8) / norm.ppf(.9), .2, 3))


def forecast_values(f, mu, sd, dof=None):
    lattice = 1 / (2 * (100000 if f.attrs["market"] in h.FX else 1000) * f.m0.to_numpy())
    low = (1e4 * np.log1p(-.5 * lattice) - mu) / sd
    high = (1e4 * np.log1p(.5 * lattice) - mu) / sd
    if dof is None:
        left, right = ndtr(low), ndtr(high)
        q = mu[:, None] + sd[:, None] * norm.ppf(h.QUANT)
    else:
        left, right = stdtr(dof, low), stdtr(dof, high)
        q = mu[:, None] + sd[:, None] * stdtrit(dof[:, None], h.QUANT)
    return dict(down=left, tie=right-left, up=1-right, q10=q[:, 0], q50=q[:, 1], q90=q[:, 2])


def economics(market, f, mu, sd, martingale):
    expected = np.zeros(len(f)) if martingale else 1e4 * np.expm1(mu / 1e4 + .5 * (sd/1e4)**2)
    values = h.decision_values(market, f, expected)
    side = np.select([(values["long"] > 0) & (values["long"] > values["short"]),
                      (values["short"] > 0) & (values["short"] > values["long"])], [1, -1], default=0)
    return dict(expected=expected, action=side.astype("int8"))


def gue_prob(age, scale):
    z = (2 / np.sqrt(np.pi)) * np.stack((age, age + 1)) / scale
    log_s = -z*z + np.log(erfcx(z) + (2 / np.sqrt(np.pi)) * z)
    return np.clip(-np.expm1(log_s[1] - log_s[0]), 1e-8, 1-1e-8)


def logloss(y, p):
    p = np.clip(p, 1e-8, 1-1e-8)
    return -np.mean(y*np.log(p) + (1-y)*np.log1p(-p))


def timing(f, core, y, base):
    calls, fits = {}, {}
    for q in h.LEVELS:
        tag = h.level_name(q)
        age, intensity, threshold = (f[k + tag].to_numpy() for k in ("age", "excite", "threshold"))
        eligible = (age >= 0) & np.isfinite(threshold)
        train = core & eligible & np.isfinite(y)
        response = (y[train] > threshold[train]).astype(int)
        assert len(response) >= 100 and 0 < response.sum() < len(response)
        rate = float((response.sum() + .5) / (len(response) + 1))
        res = minimize_scalar(lambda w: logloss(response, gue_prob(age[train], w)),
                              bounds=(.5, 256), method="bounded")
        assert res.success
        def pex(param, x):
            return -np.expm1(-param[0] - param[1] * x)
        excited = minimize(lambda p: logloss(response, pex(p, intensity[train])),
                           [-np.log1p(-rate), .02], bounds=[(1e-5, 5.), (0., 3.)], method="L-BFGS-B")
        assert excited.success, excited.message
        x = np.column_stack([base, age, intensity, threshold / f.s0])
        flex = HistGradientBoostingClassifier(**OPT).fit(x[train], response)
        models = dict(wigner=gue_prob(np.maximum(0, age), res.x), exponential=np.full(len(f), rate),
                      excitation=pex(excited.x, intensity), flexible=flex.predict_proba(x)[:, 1])
        for key, val in models.items():
            calls["event_" + tag + "_" + key] = np.where(eligible, np.clip(val, 1e-8, 1-1e-8), np.nan)
        fits[tag] = dict(scale=float(res.x), rate=rate, excitation=excited.x, flexible=flex,
                         core_count=len(response), core_events=int(response.sum()))
    return calls, fits


def dated_seal(filename, files, extra):
    path = h.ROOT / filename
    data = {"files": {n: h.digest(h.ROOT / n) for n in files}, **extra}
    if path.exists():
        old = h.load(path)
        old.pop("utc")
        assert old == data
    else:
        h.save(path, {**data, "utc": datetime.now(timezone.utc).isoformat()})


def fit_cell(market, frame):
    h.verify_seal("IMPLEMENTATION.json")
    all_f = h.read_dataset("INPUT", market)
    all_f = all_f[all_f.frame.eq(frame)].reset_index(drop=True)
    for label, bounds in (("core", (2013, 2015)), ("cal", (2016, 2016)), ("rehearsal", (2017, 2017))):
        all_f[label] = h.good_period(all_f, *bounds)
    f = all_f[all_f.common].reset_index(drop=True)
    prior = h.read_dataset("PRIOR", market)
    prior = prior[prior.frame.eq(frame)].set_index("decision_ms").reindex(f.decision_ms)
    y = prior.endpoint.to_numpy()
    core, cal = f.core.to_numpy() & np.isfinite(y), f.cal.to_numpy() & np.isfinite(y)
    assert not np.isfinite(y[f.year.ge(2018)]).any()
    assert core.sum() > 500 and cal.sum() > 100
    f.attrs["market"] = market
    budget = f.s0.to_numpy()
    matrices, refs = input_matrices(f, f.core.to_numpy())
    fitted = {"digit_references": refs, "fits": {}, "core_rows": int(core.sum()), "cal_rows": int(cal.sum())}
    output = {n: f[n].to_numpy() for n in ("decision_ms", "year", "slot", "rehearsal", "s0", "m0", "tick", "span",
        "n_pos", "n_neg", "n_valid", "zero_part", "n_contig", "last_mag", "drift", "vol")}
    for q in h.LEVELS:
        k = h.level_name(q)
        for pref in ("age", "threshold", "excite"):
            output[pref + k] = f[pref + k].to_numpy()
    order = np.flatnonzero(core)
    randomized = y[core].copy() / budget[core]
    rng = np.random.default_rng(8812)
    for s in range(4):
        pick = f.slot.to_numpy()[order] == s
        randomized[pick] = rng.permutation(randomized[pick])
    for name in ARMS:
        if name in ("gbm0", "gbm_drift"):
            sd = f.vol.to_numpy()
            mu = -.5 * sd*sd / 1e4 if name == "gbm0" else f.drift.to_numpy()
            heads = None
        else:
            x = matrices[name]
            response = randomized if name == "shuffled" else y[core] / budget[core]
            heads = fit_heads(x[core], response)
            mu, sd = normal_parameters(heads, x, budget)
        adjust = scale_multiplier(y, mu, sd, cal)
        sd = sd * adjust
        if name == "gbm0":
            mu = -.5 * sd*sd / 1e4
        vals = forecast_values(f, mu, sd)
        vals.update(economics(market, f, mu, sd, name == "gbm0"))
        for key, values in vals.items():
            output[name + "." + key] = values
        fitted["fits"][name] = (heads, adjust)
    for spec, name in zip(h.SPECTRA, RAW_ARMS):
        vals = forecast_values(f, f[spec + "_mean"].to_numpy(), f[spec + "_scale"].to_numpy(),
                               6. + f.n_contig.to_numpy())
        for k, v in vals.items():
            output[name + "." + k] = v
    calls, timing_fits = timing(f, f.core.to_numpy(), prior.event_magnitude.to_numpy(), matrices["local"])
    output.update(calls)
    fitted["timing"] = timing_fits
    dest = h.ROOT / f"FIT_{market}_{frame}.joblib"
    buf = BytesIO()
    joblib.dump(fitted, buf, compress=3)
    h.put(dest, buf.getvalue())
    keep = f.rehearsal | f.year.ge(2018)
    path = h.ROOT / f"CALL_{market}_{frame}.parquet"
    h.save_frame(path, pd.DataFrame(output).loc[keep].reset_index(drop=True))
    print(market, frame, "fitted", int(core.sum()), "calibrated", int(cal.sum()), "sealed calls", int(keep.sum()), flush=True)


def code_seal():
    h.check_protocol()
    files = ["history.py", "estimate.py", "scoring.py", "REGISTRATION.json"]
    for m in h.MARKETS:
        for kind in ("INPUT", "PRIOR"):
            rec = f"{kind}_{m}.json"
            assert h.digest(h.ROOT / h.load(h.ROOT / rec)["file"]) == h.load(h.ROOT / rec)["sha256"]
            files.append(rec)
    dated_seal("IMPLEMENTATION.json", files, {"forward_labels_joined": 0})


def forecast_seal():
    h.verify_seal("IMPLEMENTATION.json")
    files = ["IMPLEMENTATION.json"]
    for m in h.MARKETS:
        for f in h.FRAMES:
            files += [f"CALL_{m}_{f}.parquet", f"FIT_{m}_{f}.joblib"]
    dated_seal("FORECAST_SEAL.json", files, {"forward_labels_joined": 0})


if __name__ == "__main__":
    if sys.argv[1] == "code":
        code_seal()
    elif sys.argv[1] == "seal":
        forecast_seal()
    else:
        fit_cell(sys.argv[1], int(sys.argv[2]))
