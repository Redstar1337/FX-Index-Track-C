"""Train frozen ordinary hazards and equal-capacity sequence offsets."""

from build_primes import (
    FIT_CUT, KEY, MARKETS, MAX_AGE, MOMENTUM, ORIGINS, PRICE, ROOT, c, seal, table, verify, save,
)
from itertools import accumulate, permutations, product
from math import isqrt
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

REGULARIZATION = .15
BANDS = ((0, 29), (30, 63))
HISTORY_EDGES = [0, 4, 8, 16, 24, 32, 48, 64]
PLACEBOS = 49
AGES = np.arange(MAX_AGE + 1)
PRIMES = tuple(n for n in range(2, MAX_AGE + 2) if all(n % x for x in range(2, isqrt(n) + 1)))
FIBONACCI = (0, 1, 2, 3, 5, 8, 13, 21, 34, 55)
ORDINARY_ARMS = (
    "historical", "smooth_clock", "price", "ordinary", "fib", "prime", "prime_given_fib", "prime_without_overlap",
    "prime_shift_one",
)
LOG_POSITIVE = {
    "volatility5", "volatility30", "past_range30", "spread_bps", "breakout_distance", "opening_range_bps",
}
SIGNED = {"return1", "return5", "return15", "return30"}


def sequence_columns(anchors, ages=AGES):
    q = np.asarray(tuple(anchors), dtype=np.int64)
    i = np.searchsorted(q, ages, side="right") - 1
    prev = np.where(i >= 0, q[i.clip(0)], 0)
    return np.column_stack((prev == ages, ages - prev)).astype(float) if q[0] == 0 else np.column_stack(
        ((i >= 0) & (prev == ages), ages - prev)
    ).astype(float)


def band_options(a, b):
    true = tuple(p for p in PRIMES if a <= p <= b)
    true_odd = tuple(p for p in true if p % 2)
    gaps = tuple(np.diff(true_odd))
    result = set()
    for order in set(permutations(gaps)):
        candidate = ((2,) if a == 0 else ()) + tuple(int(p) for p in accumulate(order, initial=true_odd[0]))
        assert candidate[0] == true[0] and candidate[-1] == true[-1]
        if set(candidate) & set(FIBONACCI) != set(true) & set(FIBONACCI):
            continue
        if sum(p % 3 == 0 for p in candidate) != sum(p % 3 == 0 for p in true):
            continue
        result.add(candidate)
    return sorted(result)


def choose_placebos(earlier):
    menu = [a + b for a, b in product(*(band_options(*z) for z in BANDS))]
    menu.remove(PRIMES)
    assert len(menu) == 59
    histories = [
        np.bincount(f.age.to_numpy(int), minlength=len(AGES)) for _, f in earlier.groupby(["market", "origin"], sort=True)
    ]
    band_exposure = []
    for h in histories:
        for a, b in BANDS:
            mass = h[a:b + 1].sum()
            if mass:
                fraction = np.zeros(len(AGES))
                fraction[a:b + 1] = h[a:b + 1] / mass
                band_exposure.append(fraction)
    weights = np.stack(band_exposure)
    truth = weights @ sequence_columns(PRIMES)[:, 0]
    ranked = []
    for candidate in menu:
        incidence = weights @ sequence_columns(candidate)[:, 0]
        d = np.abs(incidence - truth)
        ranked.append((float(np.sqrt(np.mean(d**2))), candidate, float(d.max())))
    selected = sorted(ranked)[:PLACEBOS]
    return {
        f"p{n + 1:02d}": {"anchors": list(k), "earlier_rms_weighted_density_error": d, "earlier_max_density_error": max_d}
        for n, (d, k, max_d) in enumerate(selected)
    }


def weights(f):
    each_day = f.groupby(["market", "date_id"], sort=False).age.transform("size").to_numpy()
    market_days = f.groupby("market", sort=False).date_id.nunique()
    w = 1. / (each_day * f.market.map(market_days).to_numpy())
    return w / w.mean()


def raw_x(f, features):
    x = f[list(features)].to_numpy(float, copy=True)
    for j, name in enumerate(features):
        if name in LOG_POSITIVE:
            x[:, j] = np.log1p(x[:, j].clip(0))
        if name in SIGNED:
            x[:, j] = np.sign(x[:, j]) * np.log1p(np.abs(x[:, j]))
    return x


def raw_standardize(f, fields):
    if not fields:
        return {"fields": fields, "means": np.empty(0), "scales": np.empty(0)}
    x = raw_x(f, fields)
    n = np.isfinite(x).sum(axis=0)
    mu = np.divide(np.nansum(x, axis=0), n, out=np.zeros(len(fields)), where=n > 0)
    var = np.divide(np.nansum((x - mu)**2, axis=0), n, out=np.zeros(len(fields)), where=n > 0)
    return {"fields": fields, "means": mu, "scales": np.sqrt(np.where(var > 1e-10, var, 1))}


def ordinary_x(f, spec):
    age = f.age.to_numpy(dtype=np.int64)
    weekday = f.weekday.to_numpy(dtype=np.int16)
    markets = f.market.to_numpy()
    offset = f.ny_elapsed.to_numpy() * (2 * np.pi / 390)
    phi = spec["spline"].transform(age.reshape(-1, 1))
    small_mods = [(age % mod == r).astype(float) for mod in (2, 3, 5, 7) for r in range(1, mod)]
    market_effects = [(markets == m).astype(float) for m in MARKETS[1:]]
    time = [np.sin(offset), np.cos(offset), *((weekday == i).astype(float) for i in (1, 2, 3, 4))]
    raw = raw_x(f, spec["fields"]) if len(spec["fields"]) else np.empty((len(f), 0))
    support = np.isfinite(raw)
    x = (raw - spec["means"]) / spec["scales"]
    x[~support] = 0.
    x = np.clip(x, -6, 6)
    return np.column_stack((phi, *small_mods, *market_effects, *time, x, support.astype(float)))


def learn_main(f, fields, spline, w):
    spec = {**raw_standardize(f, fields), "spline": spline}
    x = ordinary_x(f, spec)
    fit = LogisticRegression(C=REGULARIZATION, solver="lbfgs", max_iter=180, tol=3e-4)
    fit.fit(x, f.hit.to_numpy(dtype=int), sample_weight=w)
    assert np.array_equal(fit.classes_, [0, 1])
    return {"spec": spec, "fit": fit, "fit_iterations": int(fit.n_iter_[0])}


def logit_base(f, model):
    return model["fit"].decision_function(ordinary_x(f, model["spec"]))


def fit_historical(f):
    probabilities = {}
    for m, z in f.groupby("market"):
        w = 1. / z.groupby("date_id").age.transform("size").to_numpy()
        bucket = np.searchsorted(HISTORY_EDGES[1:], z.age.to_numpy(), side="right")
        p = (np.dot(z.hit, w) + 1) / (w.sum() + 2)
        n = np.bincount(bucket, weights=w, minlength=len(HISTORY_EDGES) - 1)
        yes = np.bincount(bucket, weights=z.hit.to_numpy() * w, minlength=len(n))
        probabilities[m] = (yes + 30 * p) / (n + 30)
    return probabilities


def history_probability(f, model):
    age = np.searchsorted(HISTORY_EDGES[1:], f.age.to_numpy(), side="right")
    return np.select(
        [f.market.eq(m) for m in MARKETS],
        [model[m][age] for m in MARKETS],
        default=np.nan,
    )


def learn_offset(raw, age, label, w, base):
    mass = np.bincount(age, weights=w, minlength=len(AGES))
    mu = mass @ raw / mass.sum()
    var = mass @ (raw - mu) ** 2 / mass.sum()
    std = np.sqrt(np.where(var > 1e-10, var, 1))
    x = ((raw - mu) / std).clip(-6, 6)
    k = 1. / REGULARIZATION
    beta = np.zeros(x.shape[1])
    for count in range(20):
        p = expit(base + (x @ beta)[age])
        residual = np.bincount(age, weights=w * (p - label), minlength=len(AGES))
        precision = np.bincount(age, weights=w * p * (1 - p), minlength=len(AGES))
        derivative = x.T @ residual + k * beta
        curvature = (x.T * precision) @ x + k * np.eye(x.shape[1])
        delta = np.linalg.solve(curvature, derivative)
        beta -= delta
        if np.linalg.norm(delta) < 1e-8:
            break
    else:
        raise ValueError("Offset Newton fit did not converge")
    return {"age_offset": x @ beta, "means": mu, "scales": std, "beta": beta, "iterations": count + 1}


def model_one(f, placebos):
    assert f.part.eq("fit").all() and (f.u < FIT_CUT).all()
    spline = SplineTransformer(n_knots=9, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
    spline.fit(f.age.to_numpy().reshape(-1, 1))
    w = weights(f)
    out = {
        "historical": fit_historical(f),
        "smooth_clock": learn_main(f, (), spline, w),
        "price": learn_main(f, PRICE, spline, w),
        "ordinary": learn_main(f, (*PRICE, *MOMENTUM), spline, w),
    }
    age = f.age.to_numpy(int)
    hit = f.hit.to_numpy(float)
    z = logit_base(f, out["ordinary"])
    p = sequence_columns(PRIMES)
    fib = sequence_columns(FIBONACCI)
    shifted = sequence_columns(PRIMES, AGES + 1)
    disjoint = sequence_columns(tuple(k for k in PRIMES if k not in FIBONACCI))
    out["fib"] = learn_offset(fib, age, hit, w, z)
    z_fib = z + out["fib"]["age_offset"][age]
    out["prime"] = learn_offset(p, age, hit, w, z)
    out["prime_given_fib"] = learn_offset(p, age, hit, w, z_fib)
    out["prime_without_overlap"] = learn_offset(disjoint, age, hit, w, z)
    out["prime_shift_one"] = learn_offset(shifted, age, hit, w, z)
    out["placebos"] = {}
    for name, spec in placebos.items():
        seq = sequence_columns(spec["anchors"])
        out["placebos"][name] = {"ordinary": learn_offset(seq, age, hit, w, z),
                                "fib": learn_offset(seq, age, hit, w, z_fib)}
    return out


def probabilities_for(f, model):
    out = f.copy()
    out["historical_p"] = history_probability(f, model["historical"])
    age = f.age.to_numpy(int)
    for a in ("smooth_clock", "price", "ordinary"):
        logits = logit_base(f, model[a])
        out[a + "_p"] = expit(logits)
        if a == "ordinary":
            out["ordinary_logit"] = logits
    z = out.ordinary_logit.to_numpy()
    for a in ("fib", "prime", "prime_given_fib", "prime_without_overlap", "prime_shift_one"):
        base = out.fib_logit.to_numpy() if a == "prime_given_fib" else z
        logit = base + model[a]["age_offset"][age]
        out[a + "_p"] = expit(logit)
        if a == "fib":
            out["fib_logit"] = logit
    assert np.isfinite(out[[k + "_p" for k in ORDINARY_ARMS]].to_numpy()).all()
    return out


def call_file(market):
    return f"CALLS_{market}.parquet"


def register():
    verify("REGISTRATION.json")
    seal("FIT_REGISTRATION.json", ("REGISTRATION.json", "fit_primes.py", "score_primes.py"),
         base_regularization=REGULARIZATION, fixed_earlier_fit=True, placebo_count=PLACEBOS)


def run():
    verify("FIT_REGISTRATION.json")
    prefixes, labels = [], []
    for market in MARKETS:
        verify(f"SOURCE_{market}.json")
        prefixes.append(pd.read_parquet(ROOT / f"RISK_{market}.parquet", use_threads=False))
        labels.append(pd.read_parquet(ROOT / f"EARLIER_{market}.parquet", use_threads=False))
    history = pd.concat([f[f.part.eq("fit")] for f in prefixes], ignore_index=True)
    assert (history.u < FIT_CUT).all()
    placebo = choose_placebos(history)
    save("SEQUENCES.json", {"prime": PRIMES, "fibonacci": FIBONACCI, "bands": BANDS, "selected": placebo,
                           "earlier_density_count": "observable at-risk rows with quote, independent of next label",
                           "candidate_sequences_excluding_true": 59})
    truth = pd.concat([f.loc[f.part.eq("fit"), [*KEY, "hit"]] for f in labels], ignore_index=True)
    train = history.merge(truth, on=KEY, validate="one_to_one").dropna(subset=["hit"])
    models, rows = {}, []
    for origin in ORIGINS:
        f = train.loc[train.origin.eq(origin)]
        models[origin] = model_one(f, placebo)
        for market, s in f.groupby("market"):
            w = 1. / s.groupby("date_id").age.transform("size").to_numpy()
            rows.append({
                "origin": origin, "market": market, "fit_intervals": len(s), "fit_episodes": s.date_id.nunique(),
                "fit_hits": int(s.hit.sum()), "last_maturity": int(s.u.max()),
                "weighted_hit": np.dot(w, s.hit) / w.sum(),
                **{k + "_iterations": models[origin][k]["fit_iterations"] for k in ("smooth_clock", "price", "ordinary")},
            })
        print("fitted", origin, len(f), flush=True)
    table("FIT_SUPPORT.csv", pd.DataFrame(rows))
    joblib.dump(models, ROOT / "MODELS.joblib", compress=3)
    names = []
    for market, f in zip(MARKETS, prefixes, strict=True):
        chosen = f.loc[f.part.isin(("gate", "forward"))]
        g = pd.concat([probabilities_for(s, models[k]) for k, s in chosen.groupby("origin", sort=False)], ignore_index=True)
        assert "hit" not in g and not g.duplicated(KEY).any()
        name = call_file(market)
        table(name, g)
        names.append(name)
    seal("FORECAST_LOCK.json", ("FIT_REGISTRATION.json", "FIT_SUPPORT.csv", "SEQUENCES.json", "MODELS.joblib",
                                *(f"SOURCE_{m}.json" for m in MARKETS), *names),
         forward_targets_joined=0, placebo_forecasts="sealed ordinary/Fibonacci logits plus fitted exact age offsets")


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "register":
        register()
    else:
        run()
