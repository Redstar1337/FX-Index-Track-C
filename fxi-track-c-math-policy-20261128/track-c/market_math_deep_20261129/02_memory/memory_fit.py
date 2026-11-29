"""Fit only through 2017, issue all later calls, and bind them before scoring."""
import argparse
import platform
from pathlib import Path

import memory_data as data
import joblib
import numpy as np
import pandas as pd
import sklearn
import pyarrow
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

FAMILIES = ("linear", "boost")
MAX_ROWS_PER_FIT_DAY = 18
EPS = 1e-6
SEED = 229112602
TUNING = {
    "linear_direction_C": .25, "linear_max_iter": 700, "linear_convergence_tol": 1e-4,
    "linear_log_size_ridge_alpha": 100.,
    "boost": {"max_iter": 26, "max_leaf_nodes": 9, "max_depth": 3, "min_samples_leaf": 25,
              "max_bins": 63, "learning_rate": .08, "l2_regularization": .75, "early_stopping": False,
              "random_state": SEED},
    "temperature_bounds": [.05, 4.], "calibration_l2": .002,
    "min_matched_fit_and_rehearsal_days": [100, 30], "fit_rows_per_date_max": MAX_ROWS_PER_FIT_DAY,
    "placebo_seed": SEED, "compute_threads": 1,
}


def artifact(market, frame, horizon):
    return f"{market}_{data.FRAME_LABELS[frame]}_{horizon if horizon else '1session'}"


def experiment_horizons(market, frame):
    extra = (59,) if market == "USTech" and frame == 15 else ()
    return tuple(sorted(data.HORIZONS[frame] + extra))


def thin(rows):
    days = rows.day.to_numpy()
    starts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(days)]
    return np.concatenate([
        np.arange(a, b) if b - a <= MAX_ROWS_PER_FIT_DAY else
        a + np.linspace(0, b - a - 1, MAX_ROWS_PER_FIT_DAY).round().astype(int)
        for a, b in zip(starts[:-1], starts[1:])
    ])


def weight(rows):
    _, inv, counts = np.unique(rows.day.to_numpy(), return_inverse=True, return_counts=True)
    return (len(rows) / len(counts)) / counts[inv]


def median(values, weights):
    order = np.argsort(values, kind="stable")
    return float(values[order[np.searchsorted(np.cumsum(weights[order]), .5 * weights.sum())]])


def setup_linear(x, w):
    middle = np.zeros(x.shape[1])
    for j, column in enumerate(x.T):
        good = np.isfinite(column)
        if good.any():
            middle[j] = median(column[good], w[good])
    use = np.where(np.isfinite(x), x, middle)
    mean = np.average(use, axis=0, weights=w)
    std = np.sqrt(np.average((use - mean)**2, axis=0, weights=w))
    return middle, mean, np.where(std > 1e-9, std, 1.)


def encode_linear(x, prep):
    missing = ~np.isfinite(x)
    middle, mean, std = prep
    values = (np.where(missing, middle, x) - mean) / std
    return np.column_stack((values.clip(-8., 8.), missing))


def arm_matrix(factors, arm):
    x = factors[list(data.ARMS[arm])].to_numpy(dtype="float32", copy=True)
    if arm == "bag":
        values = x[:, -len(data.TUPLES):].reshape(len(x), 3, len(data.FIELDS))
        sort = np.lexsort(tuple(values[:, :, j] for j in reversed(range(len(data.FIELDS)))), axis=1)
        values[:] = np.take_along_axis(values, sort[:, :, None], axis=1)
    return x


def sign_shuffle(x, rows, factors):
    signs = np.sign(x[:, -5:])
    scales = np.abs(x[:, -5:])
    rv = factors.rv5.to_numpy()
    edges = np.quantile(rv, [1/3, 2/3])
    stage = np.searchsorted(edges, rv, side="right")
    clock = np.minimum(3, (4 * factors.phase.to_numpy()).astype(int))
    zero_mask = (signs == 0).astype(int) @ np.array([1, 2, 4, 8, 16])
    regime = ((rows.year.to_numpy() - 2013) * 12 + 3 * clock + stage) * 32 + zero_mask
    rng = np.random.default_rng(SEED)
    transformed = signs.copy()
    for group in np.unique(regime):
        loc = np.flatnonzero(regime == group)
        transformed[loc] = signs[rng.permutation(loc)]
    randomized = transformed * scales
    np.testing.assert_array_equal(np.abs(randomized), scales)
    np.testing.assert_array_equal((randomized > 0).sum(0), (signs > 0).sum(0))
    changed = (randomized != x[:, -5:]).any(1).mean()
    x[:, -5:] = randomized
    return {"row_sign_vector_changed": float(changed), "regimes": int(len(np.unique(regime))),
            "zero_pattern_and_signed_marginals_preserved": True, "absolute_lag_values_preserved": True,
            "earlier_fit_volatility_terciles": edges.tolist()}


def order_shuffle(x):
    rng = np.random.default_rng(SEED + 7)
    order = np.argsort(rng.random((len(x), 3)), axis=1)
    values = x[:, -len(data.TUPLES):].reshape(len(x), 3, len(data.FIELDS))
    shuffled = np.take_along_axis(values, order[:, :, None], axis=1)
    restored = np.take_along_axis(shuffled, np.argsort(order, axis=1)[:, :, None], axis=1)
    np.testing.assert_array_equal(values, restored)
    values[:] = shuffled
    return {"rows_permuted": int((order != np.arange(3)).any(1).sum()),
            "whole_tuples_and_aggregate_features_preserved": True}


def pad(probabilities, classes):
    weights = np.full((len(probabilities), 3), EPS)
    weights[:, classes] = np.maximum(probabilities, EPS)
    return weights / weights.sum(1, keepdims=True)


def prob(model, x, prior):
    if model is None:
        return np.broadcast_to(prior, (len(x), 3)).copy()
    return pad(model.predict_proba(x), model.classes_)


def calibration(probabilities, y, weights):
    logits = np.log(probabilities)
    use = (np.arange(len(y)), y)
    weights = weights / weights.sum()

    def objective(params):
        temperature, down, up = params
        v = temperature * logits + np.array([down, 0., up])
        norm = logsumexp(v, axis=1)
        d = np.exp(v - norm[:, None])
        d[use] -= 1
        regularize = params - np.array([1., 0., 0.])
        gradient = np.array([(d * logits).sum(1) @ weights, d[:, 0] @ weights, d[:, 2] @ weights])
        penalty = TUNING["calibration_l2"]
        return (float((norm - v[use]) @ weights + penalty * (regularize @ regularize)),
                gradient + 2. * penalty * regularize)
    choice = minimize(objective, [1., 0., 0.], jac=True, method="L-BFGS-B",
                      bounds=[tuple(TUNING["temperature_bounds"]), (-2., 2.), (-2., 2.)],
                      options={"ftol": 1e-11, "maxiter": 45})
    if not choice.success:
        raise RuntimeError(f"Calibration fit failed {choice.message}")
    return choice.x


def apply_calibration(probabilities, params):
    temperature, down, up = params
    logits = temperature * np.log(probabilities) + np.array([down, 0., up])
    p = np.exp(logits - logsumexp(logits, axis=1)[:, None]).clip(EPS, 1. - EPS)
    return p / p.sum(1, keepdims=True)


def fit_pair(xfit, xcal, xout, yfit, ycal, wfit, wcal, family, quote=False):
    prep = setup_linear(xfit, wfit) if family == "linear" else None
    if prep is not None:
        xfit, xcal, xout = (encode_linear(x, prep) for x in (xfit, xcal, xout))
    yname = "quote_direction" if quote else "direction"
    yf = yfit[yname].to_numpy()
    yc = ycal[yname].to_numpy()
    prior = np.bincount(yf, weights=wfit, minlength=3) + .5
    prior = prior / prior.sum()
    direction = None
    if len(np.unique(yf)) > 1:
        if family == "linear":
            direction = LogisticRegression(C=TUNING["linear_direction_C"], max_iter=TUNING["linear_max_iter"],
                                           tol=TUNING["linear_convergence_tol"])
        else:
            direction = HistGradientBoostingClassifier(**TUNING["boost"])
        direction.fit(xfit, yf, sample_weight=wfit)
        if family == "linear" and direction.n_iter_.max() >= direction.max_iter:
            raise RuntimeError("Direction head reached the predeclared convergence cap")
    params = calibration(prob(direction, xcal, prior), yc, wcal)
    cal_prob = apply_calibration(prob(direction, xcal, prior), params)
    out_prob = apply_calibration(prob(direction, xout, prior), params)
    model = {"prep": prep, "direction": direction, "prior": prior, "calibration": params}
    stats = {"rehearsal_log_loss": float(-np.log(cal_prob[np.arange(len(yc)), yc]) @ wcal / wcal.sum()),
             "rehearsal_temperature": float(params[0])}
    if family == "linear" and direction is not None:
        stats["fit_lbfgs_iterations"] = int(direction.n_iter_.max())
    if quote:
        return model, out_prob, stats
    size_fit = np.log1p(yfit.abs_bps.to_numpy())
    size_cal = np.log1p(ycal.abs_bps.to_numpy())
    if family == "linear":
        size = Ridge(alpha=TUNING["linear_log_size_ridge_alpha"])
    else:
        size = HistGradientBoostingRegressor(loss="quantile", quantile=.5, **TUNING["boost"])
    size.fit(xfit, size_fit, sample_weight=wfit)
    offset = median(size_cal - size.predict(xcal), wcal)
    cal_size = np.expm1(np.maximum(size.predict(xcal) + offset, 0.))
    out_size = np.expm1(np.maximum(size.predict(xout) + offset, 0.))
    if not np.isfinite(out_size).all():
        raise RuntimeError("Nonfinite size forecast")
    stats["rehearsal_mae_bps"] = float(np.abs(cal_size - ycal.abs_bps.to_numpy()) @ wcal / wcal.sum())
    stats["rehearsal_log_size_bias"] = offset
    return {**model, "size": size, "size_offset": offset}, np.column_stack((out_prob, out_size)), stats


def by_phase(tape, rows, factors, frame, phase):
    mask = rows.role.eq(phase).to_numpy()
    keys = rows.loc[mask].reset_index(drop=True)
    values = factors.loc[mask].reset_index(drop=True)
    if phase != data.OUT:
        target = data.target(tape, keys, frame, phase)
        return keys, values, target
    return keys, values


def subset(rows, factors, labels, matched, trim):
    ok = labels.direction.ge(0).to_numpy()
    if matched:
        ok &= rows.core.to_numpy()
    use = np.flatnonzero(ok)
    if trim and len(use):
        use = use[thin(rows.iloc[use])]
    selection = tuple(part.iloc[use].reset_index(drop=True) for part in (rows, factors, labels))
    return selection


def support(rows, target=None):
    return {
        "scheduled": int(len(rows)), "days": int(rows.day.nunique()), "five_returns": int(rows.core.sum()),
        "ohlc": int(rows.ohlc.sum()), "morphology": int(rows.morphology.sum()), "osc": int(rows.osc_ready.sum()),
        "adr": int(rows.adr_ready.sum()), "first_decision": int(rows.decision.min()), "last_decision": int(rows.decision.max()),
        **({"label_known": int(target.direction.ge(0).sum()),
            "core_and_label_days": int(rows.loc[rows.core & target.direction.ge(0), "day"].nunique()),
            "latest_known_maturity": int(rows.loc[target.direction.ge(0), "maturity"].max())
            if target.direction.ge(0).any() else None,
            **{f"year_{int(year)}": {"eligible": int(len(g)), "entry_seen": int(target.entry_seen.loc[g.index].sum()),
                                   "mark_seen": int(target.mark_seen.loc[g.index].sum()),
                                   "known": int(target.direction.loc[g.index].ge(0).sum()),
                                   "core_and_known": int((g.core & target.direction.loc[g.index].ge(0)).sum())}
               for year, g in rows.groupby("year")}}
           if target is not None else {}),
    }


def issue_cell(tape, frame, horizon, rows, factors):
    name = artifact(tape.market, frame, horizon)
    before = by_phase(tape, rows, factors, frame, data.TRAIN)
    rehearsal = by_phase(tape, rows, factors, frame, data.CAL)
    out_rows, out_x = by_phase(tape, rows, factors, frame, data.OUT)
    fit0, cal0 = subset(*before, matched=False, trim=True), subset(*rehearsal, matched=False, trim=False)
    fit, cal = subset(*before, matched=True, trim=True), subset(*rehearsal, matched=True, trim=False)
    have = fit[0].day.nunique() >= 100 and cal[0].day.nunique() >= 30
    if len(fit0[0]) == 0 or len(cal0[0]) == 0:
        raise RuntimeError(f"No fit/rehearsal calibration support for {name}")
    training_stats = {
        "market": tape.market, "frame": data.FRAME_LABELS[frame], "horizon": horizon,
        "train": support(before[0], before[2]), "rehearsal": support(rehearsal[0], rehearsal[2]),
        "out_features": support(out_rows), "fit_clock": support(fit0[0], fit0[2]),
        "rehearsal_clock": support(cal0[0], cal0[2]),
        "fit_matched": support(fit[0], fit[2]) if len(fit[0]) else None,
        "cal_matched": support(cal[0], cal[2]) if len(cal[0]) else None,
        "fit_learned_comparison": bool(have), "families": {}, "surrogates": {},
    }
    outcomes = {}
    models = {}
    core = out_rows.core.to_numpy()
    fit_clock_w, cal_clock_w = weight(fit0[0]), weight(cal0[0])
    fit_w, cal_w = (weight(fit[0]), weight(cal[0])) if have else (None, None)
    fit_x = {arm: arm_matrix(fit[1], arm) for arm in data.ARMS if arm != "clock"} if have else {}
    if have:
        training_stats["surrogates"]["sign_null"] = sign_shuffle(fit_x["sign_null"], fit[0], fit[1])
        training_stats["surrogates"]["order_null"] = order_shuffle(fit_x["order_null"])
    for family in FAMILIES:
        model, fallback, stats = fit_pair(
            arm_matrix(fit0[1], "clock"), arm_matrix(cal0[1], "clock"),
            arm_matrix(out_x, "clock"), fit0[2], cal0[2], fit_clock_w, cal_clock_w, family,
        )
        models[family] = {"clock": model}
        training_stats["families"][family] = {"clock": stats}
        for arm in data.ARMS:
            call = fallback.copy()
            if arm != "clock" and have:
                xpre = fit_x[arm]
                xcal = arm_matrix(cal[1], arm)
                xout = arm_matrix(out_x.loc[core], arm)
                chosen, predicted, stats = fit_pair(xpre, xcal, xout, fit[2], cal[2], fit_w, cal_w, family)
                call[core] = predicted
                models[family][arm] = chosen
                training_stats["families"][family][arm] = stats
            for field, values in zip(("p_down", "p_flat", "p_up", "size"), call.T, strict=True):
                outcomes[f"{family}_{arm}_{field}"] = values.astype("float32")
        if (frame, horizon, family) == (1, 1, "linear"):
            selected, fallback_q, stats = fit_pair(
                arm_matrix(fit0[1], "clock"), arm_matrix(cal0[1], "clock"),
                arm_matrix(out_x, "clock"), fit0[2], cal0[2], fit_clock_w, cal_clock_w, family, quote=True,
            )
            models[family]["quote_clock"] = selected
            training_stats["families"][family]["quote_clock"] = stats
            for arm in ("unsigned", "signed"):
                predicted = fallback_q.copy()
                if have:
                    selected, v, stats = fit_pair(
                        fit_x[arm], arm_matrix(cal[1], arm), arm_matrix(out_x.loc[core], arm),
                        fit[2], cal[2], fit_w, cal_w, family, quote=True,
                    )
                    predicted[core] = v
                    models[family][f"quote_{arm}"] = selected
                    training_stats["families"][family][f"quote_{arm}"] = stats
                for field, values in zip(("p_down", "p_flat", "p_up"), predicted.T, strict=True):
                    outcomes[f"quote_linear_{arm}_{field}"] = values.astype("float32")
    fit_path = data.ROOT / f"FIT_{name}.joblib"
    call_path = data.ROOT / f"CALLS_{name}.parquet"
    info_path = data.ROOT / f"TRAIN_{name}.json"
    for path in (fit_path, call_path, info_path):
        if path.exists():
            raise FileExistsError(path)
    joblib.dump(models, fit_path, compress=3)
    calls = pd.concat((out_rows[list(data.KEYS)], pd.DataFrame(outcomes)), axis=1)
    assert len(calls) == len(out_rows) and not ({"direction", "move_bps"} & set(calls))
    calls.to_parquet(call_path, compression="zstd", index=False)
    data.save_json(info_path, training_stats)
    print(f"Issued {name} {len(calls):,} decisions, {fit[0].day.nunique()} fit days", flush=True)


def run(market):
    data.verify("DESIGN_SEAL.json")
    data.verify_sources()
    tape = data.Tape(market)
    calendar = data.sessions(market)
    native = data.market_bars(tape, calendar)
    tracers = []
    for frame, bars in native.items():
        hs = experiment_horizons(market, frame)
        anchor, loc = data.clocks(bars, calendar, frame, hs[0])
        all_features = data.price_features(bars, calendar, loc, anchor)
        tracers.append(data.audit_prefix(tape, calendar, frame, hs[0], bars, anchor, loc, all_features))
        for horizon in hs:
            if horizon == hs[0]:
                rows, factors = anchor, all_features
            else:
                rows, pos = data.clocks(bars, calendar, frame, horizon)
                take = pd.Index(anchor.decision).get_indexer(rows.decision)
                assert (take >= 0).all() and np.array_equal(loc[take], pos)
                for field in ("core", "morphology", "ohlc", "osc_ready", "adr_ready"):
                    rows[field] = anchor[field].to_numpy()[take]
                factors = all_features.iloc[take].reset_index(drop=True)
                factors["log_horizon"] = np.log1p(rows.elapsed_minutes.to_numpy()).astype("float32")
            issue_cell(tape, frame, horizon, rows, factors)
    data.save_json(data.ROOT / f"SOURCE_{market}.json", tape.receipt)
    data.save_json(data.ROOT / f"PREFIX_{market}.json", tracers)


def lock():
    data.verify("DESIGN_SEAL.json")
    data.verify("SCORER_SEAL.json")
    files = [data.ROOT / n for n in ("DESIGN_SEAL.json", "SCORER_SEAL.json")]
    for market in data.MARKETS:
        files.extend(data.ROOT / f"{prefix}_{market}.json" for prefix in ("PREFIX", "SOURCE"))
        for frame in data.FRAMES:
            for h in experiment_horizons(market, frame):
                name = artifact(market, frame, h)
                files.extend(data.ROOT / f"{prefix}_{name}.{ext}" for prefix, ext in
                             (("CALLS", "parquet"), ("FIT", "joblib"), ("TRAIN", "json")))
    data.seal("FORECAST_LOCK.json", files, forward_labels_opened=0, reserve_opened=False,
              latest_study_session=data.LAST, files_total=len(files))


def register():
    data.bind_sources()
    data.save_json(data.ROOT / "MODEL_SPEC.json", {
        **TUNING, "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
        "fields": data.ARMS,
    })
    files = ["PROTOCOL.md", "FEATURES.md", "INPUTS.json", "MODEL_SPEC.json", "memory_fit.py", "memory_data.py"]
    data.seal("DESIGN_SEAL.json", [data.ROOT / k for k in files], forward_labels_opened=0,
              fit_maturity_exclusive="2016-12-19T00:00Z", calibration_maturity_exclusive="2017-12-18T00:00Z")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "issue", "lock"))
    parser.add_argument("market", nargs="?", choices=data.MARKETS + ("all",))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "register":
            register()
        elif args.stage == "issue":
            for market in data.MARKETS if args.market == "all" else (args.market,):
                run(market)
        else:
            lock()
