"""Fixed logistic and boost fits, earlier searches and origin-equivalence checks."""
from argparse import ArgumentParser
import platform

import period_data as d
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

CAP = 12
C = .25
TOL = 2e-7
BOOST = {"max_iter": 32, "max_depth": 3, "max_leaf_nodes": 7, "min_samples_leaf": 26,
         "learning_rate": .08, "max_bins": 63, "l2_regularization": 2., "early_stopping": False,
         "random_state": 29112912}
COMMON_TYPES = ("price", "fourier", "cyclic", "ordinary")
TRANSFER = ("ordinary", "period_named", "period_random_selected", "decay_named")
EPS = 1e-6


def name(market, frame, branch):
    return f"{market}_{frame}_{branch}"


def branches(market, frame):
    groups = ["session"]
    if market in d.EXTRA_MARKETS and frame in (5, 15):
        groups.append("break")
    if market in d.EXTRA_MARKETS and frame == 5:
        groups += ["session_var", "break_var"]
    return groups


def thin(rows):
    day = rows.day.to_numpy()
    breaks = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(rows)]
    loc = np.concatenate([
        np.arange(a, b) if b-a <= CAP else np.rint(np.linspace(a, b-1, CAP)).astype(int)
        for a, b in zip(breaks[:-1], breaks[1:])
    ])
    return rows.iloc[loc].reset_index(drop=True)


def weight(rows):
    n = rows.groupby("day").day.transform("size").to_numpy()
    return (len(rows) / rows.day.nunique()) / n


def coordinate(rows, branch, ref):
    if branch == "session":
        age = rows.elapsed.to_numpy(dtype=float)
    elif branch == "break":
        age = rows.event_elapsed.to_numpy(dtype=float)
    else:
        feature = "session_variance_raw" if branch == "session_var" else "event_variance_raw"
        age = rows[feature].to_numpy(dtype=float) / ref
    return age


def data_subset(raw, branch):
    early = raw.loc[raw.phase_id.eq("fit") & raw.barrier_bps.notna() & raw.variance_rate.gt(0.)]
    ref = float(np.median(thin(early).variance_rate))
    q = raw.copy()
    q["age"] = coordinate(q, branch, ref)
    eligible = np.isfinite(q.age) & np.isfinite(q.barrier_bps)
    parts = []
    for flag in ("fit", "cal", "out"):
        scope = q.phase_id.eq(flag)
        if flag == "out":
            o = q.loc[scope].reset_index(drop=True)
            return parts[0], parts[1], o, eligible.loc[scope].to_numpy(), ref
        parts.append(thin(q.loc[scope & eligible & q.truth.ge(0)]))


def addons(frame):
    x = frame[list(d.BASE)].to_numpy(dtype=float)
    x[:, d.BASE.index("session_variance_raw")] = np.log1p(x[:, d.BASE.index("session_variance_raw")])
    age = frame.age.to_numpy(dtype=float)
    return np.column_stack((x, np.log1p(age), age/(age + 15.), np.exp(-age/15.)))


def standardize(x, weights):
    mid = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    base = np.where(np.isfinite(x), x, mid)
    mu = np.average(base, axis=0, weights=weights)
    sigma = np.sqrt(np.average((base - mu)**2, axis=0, weights=weights))
    return mid, mu, np.where(sigma > 1e-10, sigma, 1.)


def prepare_matrix(x, params):
    mid, mu, sigma = params
    missing = ~np.isfinite(x)
    filled = np.where(missing, mid, x)
    return np.column_stack((((filled - mu) / sigma).clip(-8., 8.), missing))


def pair_features(age, freq, base=d.BASE_T, shift=0.):
    angles = 2. * np.pi * ((age - shift) / base)[:, None] * freq[None, :]
    return np.column_stack((np.sin(angles[:, 0]), np.cos(angles[:, 0]),
                            np.sin(angles[:, 1]), np.cos(angles[:, 1])))


def delay_features(age, freq, base=d.BASE_T):
    return np.exp(-(age / base)[:, None] * freq)


def harmonic(frame):
    phase = frame.phase.to_numpy()
    vals = phase[:, None] * (2. * np.pi * np.arange(1, 4))[None, :]
    return np.column_stack((np.sin(vals), np.cos(vals),
                            pair_features(frame.age.to_numpy(dtype=float), np.array([.25, .5]))))


def spline(frame):
    phase = frame.phase.to_numpy(dtype=float)
    knots = np.arange(6)
    radius = np.abs((6.*phase[:, None] - knots + 3.) % 6. - 3.)
    vals = np.where(radius < 1., (4. - 6.*radius**2 + 3.*radius**3)/6.,
                    np.maximum(2. - radius, 0.)**3/6.)
    np.testing.assert_allclose(vals.sum(1), 1., rtol=0, atol=1e-12)
    return vals


def basis(frame, prep):
    p = prepare_matrix(addons(frame), prep)
    fourier = harmonic(frame)
    cyclic = spline(frame)
    return {"price": p, "fourier": np.column_stack((p, fourier)), "cyclic": np.column_stack((p, cyclic)),
            "ordinary": np.column_stack((p, fourier, cyclic))}


def augment(normal, age, pattern, translation):
    if pattern == "period":
        return np.column_stack((normal, pair_features(age, d.FREQ + translation)))
    return np.column_stack((normal, delay_features(age, d.FREQ + translation)))


def logistic(x, y, w):
    reg = LogisticRegression(C=C, max_iter=580, tol=TOL, solver="lbfgs").fit(x, y, sample_weight=w)
    if reg.n_iter_.max() >= reg.max_iter:
        raise RuntimeError("L-BFGS reached predeclared convergence cap")
    return reg


def logloss(z, y):
    return np.logaddexp(0., z) - y*z


def calibration(logit, y, w):
    w = w / w.sum()
    def loss(params):
        c, g = params
        z = c + g*logit
        r = (expit(z) - y) * w
        drift = params - np.array([0., 1.])
        return (logloss(z, y) @ w + .002*(drift @ drift),
                np.array([r.sum(), r @ logit]) + .004*drift)
    result = minimize(loss, [0., 1.], jac=True, method="L-BFGS-B",
                      bounds=((-2., 2.), (.05, 3.)), options={"ftol": 1e-12})
    assert result.success, result.message
    return result.x


def probability(logits, params):
    return np.clip(expit(params[0] + params[1]*logits), EPS, 1.-EPS)


def search(source):
    train = thin(source.loc[source.maturity.lt(d.INNER_CUT) & source.barrier_bps.notna() & source.truth.ge(0)])
    validation = thin(source.loc[source.decision.ge(d.INNER_TEST) & source.maturity.lt(d.old.FIT_CUT)
                                 & source.barrier_bps.notna() & source.truth.ge(0)])
    a, b = [g.assign(age=g.elapsed.astype(float)) for g in (train, validation)]
    wa, wb = weight(a), weight(b)
    prep = standardize(addons(a), wa)
    xa, xb = basis(a, prep)["ordinary"], basis(b, prep)["ordinary"]
    y, yb = a.truth.to_numpy(), b.truth.to_numpy()
    ta, tb = a.age.to_numpy(), b.age.to_numpy()
    chosen, audit = {}, []
    for group in ("period", "decay"):
        for label, bank in (("random", d.BANK), ("grid", d.UNIFORM)):
            stats = []
            key = f"{group}_{label}_selected"
            for i, tr in enumerate(bank):
                model = logistic(augment(xa, ta, group, tr), y, wa)
                zz = model.decision_function(augment(xb, tb, group, tr))
                score = float(np.average(logloss(zz, yb), weights=wb))
                stats.append(score)
                audit.append({"search": key, "index": i, "translation": float(tr), "2016_log_loss": score})
            best = int(np.argmin(stats))
            chosen[key] = float(bank[best])
    return {"source": "EURUSD_5_session", "fit_last_maturity": int(a.maturity.max()),
            "validation_last_maturity": int(b.maturity.max()), "fit_days": a.day.nunique(),
            "validation_days": b.day.nunique(), "choices": chosen, "all_candidates": audit}


def specs(include_decay, choices):
    tags = {}
    for arm in ("period", "decay") if include_decay else ("period",):
        tags[f"{arm}_named"] = (arm, 0.)
        tags[f"{arm}_near_low"] = (arm, -.015)
        tags[f"{arm}_near_high"] = (arm, .015)
        for i, v in enumerate(d.BANK):
            tags[f"{arm}_random_{i:02d}"] = (arm, float(v))
        tags[f"{arm}_random_selected"] = (arm, choices[f"{arm}_random_selected"])
        tags[f"{arm}_grid_selected"] = (arm, choices[f"{arm}_grid_selected"])
        if arm == "decay":
            tags["decay_ordinary"] = ("decay", .05)
    return tags


def rotation(freq, shift):
    r = np.zeros((4, 4))
    for k, angle in enumerate(2.*np.pi * (shift / d.BASE_T)*freq):
        cs, sn = np.cos(angle), np.sin(angle)
        r[2*k:2*k+2, 2*k:2*k+2] = np.array([[cs, sn], [-sn, cs]])
    return r


def exact_equivalence(normal, age, model, cal, fit, w, refit=False):
    z0, z1 = pair_features(age, d.FREQ), pair_features(age, d.FREQ, shift=7.)
    r = rotation(d.FREQ, 7.)
    diagonal = np.eye(4)
    np.testing.assert_allclose(r.T @ r, diagonal, rtol=0., atol=1e-14)
    beta = model.coef_.ravel()
    b_shift = np.r_[beta[:-4], r.T @ beta[-4:]]
    x = np.column_stack((normal, z1))
    shifted = x @ b_shift + model.intercept_[0]
    baseline = np.column_stack((normal, z0)) @ beta + model.intercept_[0]
    proof = {
        "origin_shift_minutes": 7., "basis_max_abs_difference": float(np.max(np.abs(z0 @ r - z1))),
        "pair_gram_max_abs_difference": float(np.max(np.abs(z0[:128] @ z0[:128].T - z1[:128] @ z1[:128].T))),
        "squared_l2_norm_delta": float(abs(beta @ beta - b_shift @ b_shift)),
        "logit_max_abs_difference": float(np.max(np.abs(baseline - shifted))),
        "minutes_seconds_basis_max_abs_difference": float(np.max(np.abs(
            z0 - pair_features(age * 60., d.FREQ, base=d.BASE_T * 60.)))),
    }
    tau = d.BASE_T / d.FREQ
    half_life = np.log(2.) * tau
    decay, identical = delay_features(age, d.FREQ), np.exp2(-age[:, None] / half_life)
    proof["half_life_basis_max_abs_difference"] = float(np.max(np.abs(decay - identical)))
    assert max(v for k, v in proof.items() if k != "origin_shift_minutes") < 1e-9
    if refit:
        prep, base = fit
        yf = prep.truth.to_numpy()
        obs = pair_features(prep.age.to_numpy(), d.FREQ, shift=7.)
        model_shift = logistic(np.column_stack((base, obs)), yf, w)
        zz_refit = model_shift.decision_function(x)
        # Check the regularized objective on the actual earlier fit data.
        new_x = np.column_stack((base, obs))
        p_old = new_x @ b_shift + model.intercept_[0]
        p_new = model_shift.decision_function(new_x)
        b_new = model_shift.coef_.ravel()
        obj = lambda v, b: (logloss(v, yf) @ w + (b @ b)/(2.*C)) / w.sum()
        proof["independent_shift_refit_objective_abs_difference"] = float(abs(obj(p_old, b_shift) - obj(p_new, b_new)))
        proof["independent_shift_refit_probability_max_difference"] = float(np.max(np.abs(
            probability(zz_refit, cal) - probability(shifted, cal))))
        assert proof["independent_shift_refit_objective_abs_difference"] < 1e-7
    return probability(shifted, cal), proof


def build_one(market, frame, branch, raw, choices, source=None):
    tr, cal, out, keep, ref = data_subset(raw, branch)
    assert tr.day.nunique() >= 100 and cal.day.nunique() >= 30, (market, frame, branch)
    out_known = out.loc[keep]
    w, wc = weight(tr), weight(cal)
    prep = standardize(addons(tr), w)
    xa, xc, xo = [basis(g, prep) for g in (tr, cal, out_known)]
    y, yc = tr.truth.to_numpy(), cal.truth.to_numpy()
    ta, tc, to = [g.age.to_numpy() for g in (tr, cal, out_known)]
    known = out[list(d.KEY)].copy()
    known["coordinate"] = np.where(keep, out.age, np.nan)
    known["branch"] = branch
    candidates = specs(branch == "session" and frame == 5, choices)
    head, records, ready = {}, {}, {}

    def calls(key, values):
        full = np.full(len(known), np.nan, dtype="float32")
        full[keep] = values.astype("float32")
        ready[key] = full

    def train(key, a, b, c, boosted=False, cached=None):
        if cached is None:
            clf = HistGradientBoostingClassifier(**BOOST).fit(a, y, sample_weight=w) if boosted else logistic(a, y, w)
            trained = calibration(clf.decision_function(b), yc, wc)
        else:
            clf, trained = cached
        call = probability(clf.decision_function(c), trained)
        calls(key, call)
        head[key] = (clf, trained)
        if cached is None:
            z = trained[0] + trained[1]*clf.decision_function(b)
            records[key] = {"temperature": float(trained[1]), "cal_log_loss": float(np.average(logloss(z, yc), weights=wc))}
        return clf, trained

    for key in COMMON_TYPES:
        train(key, xa[key], xc[key], xo[key])
    learned = {}
    for key, (kind, freq) in candidates.items():
        triple = [augment(m["ordinary"], age, kind, freq) for m, age in zip((xa, xc, xo), (ta, tc, to), strict=True)]
        learned[(kind, freq)] = train(key, *triple, cached=learned.get((kind, freq)))
    if branch == "session" and frame == 5:
        train("boost_ordinary", xa["ordinary"], xc["ordinary"], xo["ordinary"], boosted=True)
        train("boost_named", *[augment(m["ordinary"], a, "period", 0.) for m, a in zip((xa, xc, xo), (ta, tc, to), strict=True)],
              boosted=True)
    shifted, math = exact_equivalence(xo["ordinary"], to, *head["period_named"], (tr, xa["ordinary"]), w,
                                      refit=(market in d.EXTRA_MARKETS and branch == "session" and frame == 5))
    np.testing.assert_allclose(shifted.astype("float32"), ready["period_named"][keep], rtol=0., atol=6e-8)
    if branch.endswith("_var"):
        source_feature = "session_variance_raw" if branch == "session_var" else "event_variance_raw"
        basis_in_log_returns = (out_known[source_feature].to_numpy(dtype=float) / 1e8) / (ref / 1e8)
        math["variance_log_return_units_max_abs_difference"] = float(np.max(np.abs(basis_in_log_returns - to)))
        np.testing.assert_allclose(basis_in_log_returns, to, rtol=1e-13, atol=1e-10)
    calls("period_shifted_equivalent", shifted)
    instance = {"preprocessing": prep, "heads": head, "candidate_specs": candidates}
    if branch == "session":
        source = instance if source is None else source
        xb = basis(out_known, source["preprocessing"])["ordinary"]
        for key in TRANSFER:
            cl, params = source["heads"][key]
            mat = xb if key == "ordinary" else augment(xb, to, *source["candidate_specs"][key])
            calls("transfer_" + key, probability(cl.decision_function(mat), params))
    known = pd.concat((known, pd.DataFrame(ready)), axis=1)
    assert not {"truth", "full_future"} & set(known)
    tag = name(market, frame, branch)
    d.table(f"CALLS_{tag}.parquet", known)
    path = d.ROOT / f"FIT_{tag}.joblib"
    assert not path.exists()
    joblib.dump(instance, path, compress=3)
    report = {"market": market, "frame": frame, "branch": branch,
              "fit_rows": len(tr), "fit_days": tr.day.nunique(), "last_fit_maturity": int(tr.maturity.max()),
              "cal_rows": len(cal), "cal_days": cal.day.nunique(), "last_cal_maturity": int(cal.maturity.max()),
              "out_scheduled": len(out), "out_issued": int(keep.sum()), "variance_rate": ref,
              "equivalences": math, "rehearsal_calibration": records}
    d.save(d.ROOT / f"TRAIN_{tag}.json", report)
    print(f"Issued {tag}: {keep.sum():,}/{len(out):,} probabilities", flush=True)
    return source


def run():
    d.inputs()
    d.verify("DESIGN_SEAL.json")
    d.verify("FEATURE_LOCK.json")
    d.verify("MODEL_SEAL.json")
    source = None
    for market in d.MARKETS:
        whole = d.pq.read_table(d.ROOT / f"FEATURES_{market}.parquet", use_threads=False).to_pandas()
        assert whole.loc[whole.phase_id.eq("out"), "truth"].eq(-1).all()
        if source is None:
            older = search(whole[whole.frame.eq(5)])
            d.save(d.ROOT / "EARLIER_SEARCH.json", older)
        for frame in d.FRAMES:
            raw = whole.loc[whole.frame.eq(frame)].reset_index(drop=True)
            for branch in branches(market, frame):
                result = build_one(market, frame, branch, raw, older["choices"], source)
                if source is None:
                    source = result
    assert source is not None


def register():
    d.save(d.ROOT / "MODEL_SPEC.json", {
        "fit_day_cap": CAP, "logistic_C": C, "logistic_optimizer_tolerance": TOL,
        "boost": BOOST, "raw_columns": d.BASE, "candidate_pair_isotropic": True,
        "transfer": TRANSFER, "sklearn": sklearn.__version__, "python": platform.python_version(),
    })
    d.seal("MODEL_SEAL.json", [d.ROOT / "period_models.py", d.ROOT / "MODEL_SPEC.json"], forward_outcomes_opened=0)


def lock():
    for artifact in ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json", "SCORER_SEAL.json"):
        d.verify(artifact)
    calls = list(d.ROOT.glob("CALLS_*.parquet"))
    assert len(calls) == 20
    files = [d.ROOT / key for key in ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json",
                                     "SCORER_SEAL.json", "EARLIER_SEARCH.json")]
    d.seal("FORECAST_LOCK.json", [*files, *sorted(calls), *sorted(d.ROOT.glob("TRAIN_*.json")),
                                  *sorted(d.ROOT.glob("FIT_*.joblib"))], forward_outcomes_opened=0,
           reserve_opened=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "issue", "lock"))
    with threadpool_limits(limits=1):
        {"register": register, "issue": run, "lock": lock}[parser.parse_args().stage]()
