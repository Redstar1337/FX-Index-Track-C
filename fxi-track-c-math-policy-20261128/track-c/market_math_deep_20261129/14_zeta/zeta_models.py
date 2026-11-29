"""Train interval distributions, matched offsets, and the observable activity mixture."""
from argparse import ArgumentParser

import zeta_inputs as d
import period_models as p
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

FAMILIES = ("linear", "boost")
AGE = np.arange(d.NSTEP, dtype=float)
BOOST = {**p.BOOST, "max_iter": 28, "min_samples_leaf": 60, "random_state": 29112914}
ALPHA = .02
EPS = 1e-6


def episode_weights(rows):
    n = rows.groupby("day").day.transform("size").to_numpy()
    return 1. / n


def ages(rows):
    return rows.age0.to_numpy(dtype=float)[:, None] + rows.speed.to_numpy(dtype=float)[:, None]*AGE[None, :]


def x_context(rows):
    x = rows[list(d.BASE)].to_numpy(dtype=float)
    column = d.BASE.index("session_variance_raw")
    x[:, column] = np.log1p(x[:, column])
    return x


def ordinary_matrix(rows):
    t = d.regularized_age(ages(rows).ravel())
    a = np.tile(AGE, len(rows))
    phase = np.repeat(rows.phase.to_numpy(dtype=float), d.NSTEP)
    f = 2. * np.pi * (t/d.GRID[-1])[:, None]*np.arange(1, 4)[None, :]
    sf = 2. * np.pi * phase[:, None]*np.arange(1, 3)[None, :]
    smooth = [np.maximum(t - k, 0.)**3 for k in (1., 2., 3.5, 5.)]
    return np.column_stack((
        np.repeat(x_context(rows), d.NSTEP, axis=0), a, np.log1p(a), a**2,
        t, t**2, t**3, *smooth, np.sin(f), np.cos(f), np.sin(sf), np.cos(sf),
    ))


def gate_matrix(rows):
    t = d.regularized_age(rows.age0.to_numpy(dtype=float))
    f = 2. * np.pi * (t/d.GRID[-1])[:, None]*np.arange(1, 4)[None, :]
    return np.column_stack((x_context(rows), t, t**2, t**3, np.sin(f), np.cos(f)))


def risk(rows):
    b = d.masks_to_categories(rows.possible_mask)
    valid = b.any(1)
    lo = b.argmax(1)
    hi = d.NCLASS - 1 - b[:, ::-1].argmax(1)
    event = (lo[:, None] == AGE[None, :]) & (lo == hi)[:, None] & valid[:, None]
    zero = (lo[:, None] > AGE[None, :]) & valid[:, None]
    keep = (event | zero).ravel()
    weights = np.repeat(episode_weights(rows), d.NSTEP)[keep]
    return keep, event.ravel()[keep].astype("int8"), weights*(len(weights)/weights.sum())


def classifier(x, y, w, family):
    if family == "boost":
        return HistGradientBoostingClassifier(**BOOST).fit(x, y, sample_weight=w)
    f = LogisticRegression(C=.25, max_iter=520, tol=2e-6, solver="lbfgs").fit(x, y, sample_weight=w)
    assert f.n_iter_.max() < f.max_iter
    return f


def fit_base(tr, ca, family, mode="interval", raw=None):
    if mode == "interval":
        matrix = ordinary_matrix
        q, y, w = risk(tr)
        s, ys, ws = risk(ca)
    else:
        matrix = gate_matrix
        q, s = np.ones(len(tr), bool), np.ones(len(ca), bool)
        y, ys = tr.mark.to_numpy(), ca.mark.to_numpy()
        w, ws = episode_weights(tr), episode_weights(ca)
        w, ws = w/w.mean(), ws/ws.mean()
    raw_a, raw_b = (matrix(tr), matrix(ca)) if raw is None else raw
    xa, xb = raw_a[q], raw_b[s]
    a = ages(tr).ravel()[q] if mode == "interval" else tr.age0.to_numpy()
    b = ages(ca).ravel()[s] if mode == "interval" else ca.age0.to_numpy()
    prep = p.standardize(xa, w)
    mdl = classifier(p.prepare_matrix(xa, prep), y, w, family)
    za, zb = (mdl.decision_function(p.prepare_matrix(e, prep)) for e in (xa, xb))
    temp = p.calibration(zb, ys, ws)
    return {"model": mdl, "prep": prep, "calibration": temp}, (za, zb, a, b, y, ys, w, ws)


def standard_pair(x, w):
    center = np.average(x, axis=0, weights=w)
    spread = np.sqrt(np.average((x-center)**2, axis=0, weights=w))
    return center, np.maximum(spread, 1e-8)


def augmentation(fit, region, calibrate):
    za, zb, age, val_age, y, ys, w, ws = fit
    raw = region(d.regularized_age(age))
    center, scale = standard_pair(raw, w)
    xx = (raw - center)/scale
    yy = (region(d.regularized_age(val_age))-center)/scale
    wt = w/w.sum()
    def score(theta):
        lin = za + xx @ theta
        f = p.logloss(lin, y) @ wt + .5*ALPHA*(theta @ theta)
        g = ((expit(lin) - y) * wt) @ xx + ALPHA*theta
        return f, g
    reg = minimize(score, np.zeros(2), jac=True, method="L-BFGS-B", options={"gtol": 1e-8, "ftol": 1e-12})
    assert reg.success, reg.message
    pred = zb + yy @ reg.x
    scaling = p.calibration(pred, ys, ws) if calibrate else None
    return (center, scale, reg.x, scaling), float(np.average(p.logloss(pred, ys), weights=ws))


def chosen_from_early(rows, library):
    tr = d.sample(rows.loc[rows.ready & rows.maturity.lt(d.old.INNER_CUT)])
    ca = d.sample(rows.loc[rows.ready & rows.decision.ge(d.old.INNER_TEST) & rows.maturity.lt(d.old.old.FIT_CUT)])
    xy = ordinary_matrix(tr), ordinary_matrix(ca)
    out, options = [], {}
    for family in FAMILIES:
        _, spec = fit_base(tr, ca, family, raw=xy)
        scores = []
        for key in d.CURVES[4:]:
            _, loss = augmentation(spec, library[key], calibrate=False)
            scores.append(loss)
            out.append({"learner": family, "curve": key, "validation_interval_log_loss": loss})
        options[family] = d.CURVES[4 + int(np.argmin(scores))]
    return {"training_last_maturity": int(tr.maturity.max()), "validation_last_maturity": int(ca.maturity.max()),
            "candidates_per_family": d.NPLACEBO, "choices": options, "earlier_scores": out}


def fit(tr, cal, library):
    xy = ordinary_matrix(tr), ordinary_matrix(cal)
    info = {"fit_days": tr.day.nunique(), "fit_origin_rows": len(tr), "fit_risk_rows": int(risk(tr)[0].sum()),
            "cal_days": cal.day.nunique(), "cal_risk_rows": int(risk(cal)[0].sum()),
            "max_fit_maturity": int(tr.maturity.max()), "max_cal_maturity": int(cal.maturity.max())}
    bundle = {}
    for family in FAMILIES:
        base, data = fit_base(tr, cal, family, raw=xy)
        base["add"] = {key: augmentation(data, library[key], calibrate=True)[0] for key in d.CURVES}
        bundle[family] = base
    return bundle, info


def fit_mix(tr, cal, library):
    a, b = [g.loc[g.mark.ge(0)].copy() for g in (tr, cal)]
    head, notes = {}, {}
    for mark in (0, 1):
        tr0, ca0 = a.loc[a.mark.eq(mark)], b.loc[b.mark.eq(mark)]
        head[f"component_{mark}"], _ = fit_base(tr0, ca0, "linear")
        notes[f"component_{mark}_train"] = len(tr0)
        notes[f"component_{mark}_rehearsal"] = len(ca0)
    gate, data = fit_base(a, b, "linear", mode="gate")
    gate["add"] = {key: augmentation(data, library[key], calibrate=True)[0] for key in d.CURVES}
    head["gate"] = gate
    return head, notes


def complete_distribution(h):
    remain = np.cumprod(1.-h, axis=1)
    open_at = np.column_stack((np.ones(len(remain)), remain[:, :-1]))
    return np.column_stack((open_at*h, remain[:, -1]))


def hazard_probability(logits, cal):
    h = np.clip(expit(cal[0]+cal[1]*logits), EPS, 1.-EPS)
    return complete_distribution(h)


def raw_logits(x, fit):
    return fit["model"].decision_function(p.prepare_matrix(x, fit["prep"]))


def base_calls(rows, local, transfer=None):
    x = ordinary_matrix(rows)
    block = {k: raw_logits(x, local[k]).reshape(-1, d.NSTEP) for k in FAMILIES}
    if "mixture" in local:
        mix = local["mixture"]
        for state in (0, 1):
            key = f"component_{state}"
            block[key] = raw_logits(x, mix[key]).reshape(-1, d.NSTEP)
        block["gate"] = raw_logits(gate_matrix(rows), mix["gate"])
    if transfer is not None:
        block["transfer_linear"] = raw_logits(x, transfer["linear"]).reshape(-1, d.NSTEP)
    return block


def shifted_logits(raw, region, age, fitted):
    center, scale, coefs, cal = fitted
    vals = region(d.regularized_age(age))
    return raw+((vals-center)/scale) @ coefs, cal


def predict(ready, raw, fit, bank, selected, transferred=None):
    age = ages(ready).ravel()
    for family in FAMILIES:
        group = fit[family]
        z = raw[family]
        yield family, "ordinary", hazard_probability(z, group["calibration"]), None
        for name in d.CURVES:
            zz, cal = shifted_logits(z.ravel(), bank[name], age, group["add"][name])
            q = hazard_probability(zz.reshape(z.shape), cal)
            yield family, name, q, None
            if name == selected[family]:
                yield family, "earlier_selected", q, None
    if "mixture" in fit:
        g = fit["mixture"]
        comp0, comp1 = [hazard_probability(raw[key], g[key]["calibration"]) for key in ("component_0", "component_1")]
        z = raw["gate"]
        for key in ("ordinary", *d.CURVES):
            zz, cal = (z, g["gate"]["calibration"]) if key == "ordinary" else shifted_logits(
                z, bank[key], ready.age0.to_numpy(dtype=float), g["gate"]["add"][key])
            w = p.probability(zz, cal)
            marginal = (1.-w[:, None])*comp0+w[:, None]*comp1
            joint = np.stack(((1.-w[:, None])*comp0, w[:, None]*comp1), axis=1)
            yield "mixture", key, marginal, joint
    if transferred is not None:
        g = transferred["linear"]
        z = raw["transfer_linear"]
        yield "transfer", "ordinary", hazard_probability(z, g["calibration"]), None
        for arm, key in (("zeta", "zeta"), ("earlier_selected", selected["linear"])):
            zz, cal = shifted_logits(z.ravel(), bank[key], age, g["add"][key])
            yield "transfer", arm, hazard_probability(zz.reshape(z.shape), cal), None


def parts(rows):
    return tuple(d.sample(rows.loc[rows.phase_id.eq(q) & rows.ready]) for q in ("fit", "cal"))


def issue_one(row_data, market, frame, clock, bank, selected, source):
    tr, cal = parts(row_data)
    future = row_data.loc[row_data.phase_id.eq("out")].reset_index(drop=True)
    out = future[list(d.KEY)].copy()
    selected_rows = future.loc[future.ready].reset_index(drop=True)
    assert tr.day.nunique() >= 100 and cal.day.nunique() >= 40 and len(selected_rows) > 0
    bundle, audit = fit(tr, cal, bank)
    transfer = source if clock == "physical" else None
    if source is None:
        transfer = bundle
    if frame == 5 and clock == "physical":
        bundle["mixture"], audit["mixture"] = fit_mix(tr, cal, bank)
    hazard = base_calls(selected_rows, bundle, transfer)
    provenance, sample = {}, {}
    for family, key, prob, joint in predict(selected_rows, hazard, bundle, bank, selected, transfer):
        np.testing.assert_allclose(prob.sum(1), 1., atol=2e-13, rtol=0.)
        label = f"{family}.{key}"
        provenance[label] = {"marginal": d.hash_values(prob)}
        if joint is not None:
            provenance[label]["joint"] = d.hash_values(joint)
        if key in ("ordinary", "zeta"):
            sample[label] = {"hit15": float(prob[0, :3].sum()), "hit30": float(prob[0, :6].sum()),
                             "hit60": float(1.-prob[0, -1]), "no_hit60": float(prob[0, -1])}
    tag = d.tag(market, frame, clock)
    d.parquet(f"CALLS_{tag}.parquet", out)
    with (d.ROOT / f"BASE_{tag}.npz").open("xb") as stream:
        np.savez_compressed(stream, **hazard)
    path = d.ROOT / f"FIT_{tag}.joblib"
    assert not path.exists()
    joblib.dump(bundle, path, compress=3)
    d.save(d.ROOT / f"HASHES_{tag}.json", {"branches": provenance, "probability_rows": len(selected_rows)})
    audit.update({"market": market, "frame": frame, "clock": clock, "scheduled": len(out), "issued": len(selected_rows),
                  "cap_at_4096_rows": int((ages(selected_rows) > d.NMAX).any(1).sum()),
                  "sample_decision": int(selected_rows.decision.iat[0]), "sample_barrier_bps": float(selected_rows.barrier_bps.iat[0]),
                  "sample_midpoint": float(selected_rows.anchor.iat[0]), "sample_age0": float(selected_rows.age0.iat[0]),
                  "sample_forecasts": sample})
    d.save(d.ROOT / f"TRAIN_{tag}.json", audit)
    print(f"Issued {tag}: {len(provenance)} forecasts × {len(selected_rows):,}/{len(out):,} decisions", flush=True)
    return bundle


def register():
    d.save(d.ROOT / "MODEL_SPEC.json", {
        "boost": BOOST, "logistic_C": .25, "pair_alpha": ALPHA, "quantile_mark_multiplier": 1.25,
        "fit_and_rehearsal_cap_per_day": 8, "features_at_issue": d.BASE,
        "hz": [5, 15, 30, 60], "forecast_bins": d.NSTEP, "hypothesis_bank": d.CURVES,
    })
    d.seal("MODEL_SEAL.json", [d.ROOT / "zeta_models.py", d.ROOT / "MODEL_SPEC.json"], forward_labels=0)


def issue():
    for seal in ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json"):
        d.verify(seal)
    d.sources()
    bank = d.library()
    source = None
    chosen = None
    for market in d.MARKETS:
        for frame, clock in d.tags(market):
            data = d.pq.read_table(d.ROOT / f"EPISODES_{d.tag(market,frame,clock)}.parquet", use_threads=False).to_pandas()
            assert data.loc[data.phase_id.eq("out"), "possible_mask"].eq(0).all()
            if chosen is None:
                spec = chosen_from_early(data, bank)
                d.save(d.ROOT / "EARLIER_SEARCH.json", spec)
                chosen = spec["choices"]
            branch = issue_one(data, market, frame, clock, bank, chosen, source)
            if source is None:
                source = branch


def lock():
    initial = ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json", "SCORER_SEAL.json")
    for key in initial:
        d.verify(key)
    assert len(list(d.ROOT.glob("CALLS_*.parquet"))) == 16
    files = [d.ROOT / key for key in (*initial, "EARLIER_SEARCH.json")]
    for gl in ("CALLS_*.parquet", "FIT_*.joblib", "TRAIN_*.json", "BASE_*.npz", "HASHES_*.json"):
        files.extend(sorted(d.ROOT.glob(gl)))
    d.seal("FORECAST_LOCK.json", files, forward_labels=0, reserve_opened=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "issue", "lock"))
    with threadpool_limits(limits=1):
        {"register": register, "issue": issue, "lock": lock}[parser.parse_args().stage]()
