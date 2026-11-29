"""Fit earlier-only matched event models and lock the ungraded forecasts."""

from build_events import (
    CUT_FIT, CUT_GATE, EVENT_GEOMETRIES, GAP, GEOMETRIES, KEY, MARKETS, MOMENTUM, PRICE, ROOT, c, seal, verify,
    write_json, write_table,
)
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t
from sklearn.linear_model import LogisticRegression, Ridge

PRESETS = (0.05, 0.2)
HEADS = {"expansion": (0, 1), "terminal_tail": (0, 1), "barrier": (0, 1, 2)}
NONNEGATIVE = {"volatility", "past_range", "distance_up", "distance_down", "spread", "gap_abs", "time_after_open"}
FLAGS = tuple("known_" + k for k in MOMENTUM)
PANEL_KEYS = ["event_date", "event_week", "date", "date_type", "roster"]


def original_and_balanced():
    fixed = pd.read_csv(ROOT / "CALENDAR_MATCHES.csv")
    balanced = pd.read_csv(ROOT / "BALANCED_MATCHES.csv")
    return fixed, balanced


def by_date(matches, roster):
    a = matches[["event_date", "event_week"]].copy()
    return pd.concat(
        (a.assign(date=matches.event_date, date_type="event", roster=roster),
         a.assign(date=matches.control_date, date_type="ordinary", roster=roster)),
        ignore_index=True,
    )


def threshold_rows(earlier):
    take = earlier.query("part == 'fit' and target_state == 'resolved' and scheduled == 0")
    assert (take.label_maturity < CUT_FIT).all()
    out = []
    for (market, geometry), g in take.groupby(["market", "geometry"], sort=True):
        if len(g) < 40:
            continue
        out.append({
            "market": market, "geometry": geometry, "ordinary_fit_rows": len(g),
            "fit_last_target": int(g.label_maturity.max()), "expansion_cutoff_bps": g.range_bps.quantile(.8),
            "tail_cutoff_bps": g.terminal_bps.abs().quantile(.9),
        })
    f = pd.DataFrame(out)
    f["barrier_width_bps"] = f.expansion_cutoff_bps / 2
    assert len(f) == len(MARKETS) * len(GEOMETRIES) and (f.barrier_width_bps > 0).all()
    return f


def first_barrier(path, cut):
    if not isinstance(path, (list, np.ndarray)) or not np.isfinite(cut):
        return np.nan
    values = np.asarray(path)
    touches = np.flatnonzero(np.abs(values) >= cut)
    if len(touches) == 0:
        return 0
    return 1 if values[touches[0]] > 0 else 2


def label_paths(paths, thresholds):
    f = paths.merge(thresholds.drop(columns=["ordinary_fit_rows", "fit_last_target"]), how="left",
                    on=["market", "geometry"], validate="many_to_one")
    known = f.target_state.eq("resolved") & f.expansion_cutoff_bps.notna()
    f["expansion"] = np.where(known, f.range_bps.ge(f.expansion_cutoff_bps), np.nan)
    f["terminal_tail"] = np.where(known, f.terminal_bps.abs().ge(f.tail_cutoff_bps), np.nan)
    f["barrier"] = [
        first_barrier(p, w) if ok else np.nan
        for p, w, ok in zip(f.path_bps, f.barrier_width_bps, known, strict=True)
    ]
    return f


def merge_path(f, paths):
    cols = [k for k in paths if k not in f or k in KEY]
    return f.merge(paths[cols], on=KEY, how="left", validate="one_to_one")


def add_flags(f):
    f = f.copy()
    for name in MOMENTUM:
        f["known_" + name] = np.isfinite(f[name]).astype(float)
    return f


def join_roster(f, matches, roster):
    r = by_date(matches, roster)
    result = r.merge(f, how="left", on="date", validate="one_to_many")
    result["physical_year"] = result.event_date.str[:4].astype(int)
    seen = result.scheduled.notna()
    assert result.scheduled[seen].eq(result.date_type[seen].eq("event").astype(int)).all()
    return result


def predict_population(raw, date_rosters, parts):
    f = raw.loc[raw.part.isin(parts)]
    dates = set().union(*(set(r.event_date) | set(r.control_date.dropna()) for r in date_rosters))
    return f.loc[f.date.isin(dates)].copy()


def raw_numeric(f, cols):
    values = f[list(cols)].to_numpy(float, copy=True)
    for i, name in enumerate(cols):
        if name in NONNEGATIVE:
            values[:, i] = np.log1p(values[:, i].clip(0))
        if name.startswith("return") or name in ("after_release", "gap_signed", "body_from_start"):
            values[:, i] = np.sign(values[:, i]) * np.log1p(np.abs(values[:, i]))
    return values


def fit_spec(f, cols):
    a = raw_numeric(f, cols)
    ok = np.isfinite(a)
    n = ok.sum(axis=0)
    mean = np.divide(np.nansum(a, axis=0), n, out=np.zeros(len(cols)), where=n > 0)
    variance = np.divide(np.nansum((a - mean) ** 2, axis=0), n, out=np.zeros(len(cols)), where=n > 0)
    standard = np.sqrt(np.where(variance > 1e-10, variance, 1))
    return {"features": tuple(cols), "mean": mean, "sd": standard}


def transform(f, spec):
    a = raw_numeric(f, spec["features"])
    present = np.isfinite(a)
    a = (a - spec["mean"]) / spec["sd"]
    a[~present] = 0.0
    a = np.clip(a, -5, 5)
    mask = np.array([name not in ("scheduled", *FLAGS) for name in spec["features"]])
    market_effects = np.column_stack([f.market.eq(m).to_numpy() for m in MARKETS[1:]])
    return np.column_stack((a, present[:, mask], market_effects))


def by_physical_day(f):
    n = f.groupby("date", sort=False).date.transform("size").to_numpy()
    w = 1 / n
    return w / w.mean()


def fit_logistic(f, head, cols, regularization):
    x = f.loc[f.feature_support & f[head].notna()].copy()
    k = list(HEADS[head])
    counts = x[head].value_counts().reindex(k, fill_value=0)
    if x.date.nunique() < 12 or counts.min() < 4:
        return None
    assert x.part.eq("fit").all() and x.label_maturity.lt(CUT_FIT).all()
    spec = fit_spec(x, cols)
    fit = LogisticRegression(C=regularization, max_iter=250, tol=1e-7, solver="lbfgs")
    fit.fit(transform(x, spec), x[head].to_numpy(int), sample_weight=by_physical_day(x))
    assert np.array_equal(fit.classes_, k)
    return {
        "class": "logistic", "fit": fit, "spec": spec, "rows": len(x), "dates": x.date.nunique(),
        "class_counts": counts.to_dict(), "fit_last_maturity": int(x.label_maturity.max()),
    }


def historical(f, head):
    x = f.loc[f.feature_support & f[head].notna()]
    k = list(HEADS[head])
    n = x[head].value_counts().reindex(k, fill_value=0).to_numpy(float)
    overall = (n + 1) / (n.sum() + len(k))
    odds = {}
    for market in MARKETS:
        v = x.loc[x.market.eq(market), head].value_counts().reindex(k, fill_value=0).to_numpy(float)
        odds[market] = (v + 12 * overall) / (v.sum() + 12)
    return {"class": "historical", "probabilities": odds, "rows": len(x), "dates": x.date.nunique(),
            "fit_last_maturity": int(x.label_maturity.max())}


def robust_student(f):
    o = f.loc[f.feature_support & f.range_bps.notna() & f.scheduled.eq(0)].copy()
    assert o.part.eq("fit").all() and o.label_maturity.lt(CUT_FIT).all()
    spec = fit_spec(o, PRICE)
    X = transform(o, spec)
    y = np.log1p(o.range_bps.to_numpy())
    w = by_physical_day(o)
    reg = Ridge(alpha=9)
    reg.fit(X, y, sample_weight=w)
    for _ in range(12):
        e = y - reg.predict(X)
        scale = max(.09, 1.4826 * np.median(np.abs(e - np.median(e))))
        precision = 5 / (4 + (e / scale) ** 2)
        reg.fit(X, y, sample_weight=w * precision)
    scale = max(.09, 1.4826 * np.median(np.abs(e - np.median(e))))
    return {"spec": spec, "fit": reg, "scale": float(scale), "df": 4}


def two_tail_models(f):
    x = f.loc[f.feature_support & f.range_bps.notna()].copy()
    base = robust_student(x)
    expected = base["fit"].predict(transform(x, base["spec"]))
    y = np.log1p(x.range_bps.to_numpy())
    r = (y - expected) / base["scale"]
    w = by_physical_day(x)
    out = {}
    p0 = t.pdf(r, df=base["df"])
    for name in ("heavy", "event_jump"):
        eligible = x.scheduled.to_numpy() if name == "event_jump" else np.ones(len(x))

        def objective(z):
            q, offset = z
            active = q * eligible
            p1 = t.pdf(r - offset, df=base["df"])
            mix = (1 - active) * p0 + active * p1
            return float(-np.dot(w, np.log(mix.clip(1e-20))))

        opts = [
            minimize(objective, init, bounds=((.001, .999), (0., 8.0)), method="L-BFGS-B")
            for init in ((.2, .5), (.5, 1.5), (.8, 3.0))
        ]
        best = min(opts, key=lambda q: q.fun)
        out[name] = {
            **base, "class": "student_tail", "use_calendar": name == "event_jump", "weight": float(best.x[0]),
            "shift_sd": float(best.x[1]), "rows": len(x), "dates": x.date.nunique(),
            "fit_last_maturity": int(x.label_maturity.max()), "optimizer_converged": bool(best.success),
        }
    return out


def forecast(f, model, head, needs_gap=False):
    p = np.full((len(f), len(HEADS[head])), np.nan)
    if model is None:
        return p
    support = f.feature_support.eq(True).to_numpy(dtype=bool)
    if needs_gap:
        support &= f.gap_source.eq("observed").to_numpy()
    if not support.any():
        return p
    g = f.loc[support]
    if model["class"] == "logistic":
        p[support] = model["fit"].predict_proba(transform(g, model["spec"]))
    elif model["class"] == "historical":
        p[support] = np.stack([model["probabilities"][m] for m in g.market])
    else:
        mu = model["fit"].predict(transform(g, model["spec"]))
        cut = np.log1p(g.expansion_cutoff_bps.to_numpy())
        z = (cut - mu) / model["scale"]
        jump_weight = model["weight"] * g.scheduled.to_numpy() if model["use_calendar"] else model["weight"]
        probability = (1 - jump_weight) * t.sf(z, df=model["df"]) + jump_weight * t.sf(z - model["shift_sd"], df=model["df"])
        p[support] = np.column_stack((1 - probability, probability))
    finite = p[support]
    np.testing.assert_allclose(finite.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    return p


def select_C(train, gate):
    results = []
    for C in PRESETS:
        for geometry in ("pre_05", "pre_20"):
            left = train.loc[train.geometry.eq(geometry)]
            x = gate.loc[gate.geometry.eq(geometry)].copy()
            fit = fit_logistic(left, "expansion", (*PRICE, "scheduled"), C)
            p = forecast(x, fit, "expansion")[:, 1]
            x["loss"] = (x.expansion - p) ** 2
            x = x.dropna(subset=["loss"])
            for market, f in x.groupby("market"):
                pair = f.pivot(index="event_date", columns="date_type", values="loss").dropna()
                for day, row in pair.iterrows():
                    results.append({
                        "C": C, "market": market, "geometry": geometry, "event_date": day,
                        "Brier": float(row.mean()), "held_gate_year": 2017,
                    })
    table = pd.DataFrame(results)
    candidates = table.groupby(["C", "event_date"]).Brier.mean().groupby("C").mean()
    assert tuple(candidates.index) == PRESETS
    chosen = min(PRESETS, key=lambda C: (candidates[C], C))
    return chosen, table, {str(key): float(value) for key, value in candidates.items()}


def train_models(train, C):
    fits, metadata = {}, []

    def store(name, arm_models):
        for (head, arm), mdl in arm_models.items():
            fits[(name, head, arm)] = mdl
            if mdl is None:
                metadata.append({"geometry": name, "head": head, "arm": arm, "fit_status": "insufficient_earlier_support"})
            else:
                extras = {k: mdl.get(k) for k in ("rows", "dates", "fit_last_maturity", "optimizer_converged", "weight", "shift_sd")}
                metadata.append({"geometry": name, "head": head, "arm": arm, "fit_status": "fit", **extras})

    for geo in GEOMETRIES:
        g = train.loc[train.geometry.eq(geo)]
        h = g.loc[g.gap_source.eq("observed")]
        fitted = {}
        if geo == "opening_20":
            fitted[("expansion", "historical")] = historical(g, "expansion")
            fitted[("expansion", "price")] = fit_logistic(g, "expansion", PRICE, C)
            fitted[("expansion", "gap_control")] = fit_logistic(h, "expansion", PRICE, C)
            fitted[("expansion", "gap")] = fit_logistic(h, "expansion", (*PRICE, *GAP), C)
        else:
            for head in HEADS:
                fitted[(head, "historical")] = historical(g, head)
                fitted[(head, "price")] = fit_logistic(g, head, PRICE, C)
                fitted[(head, "calendar")] = fit_logistic(g, head, (*PRICE, "scheduled"), C)
            fitted[("expansion", "momentum_control")] = fit_logistic(g, "expansion", (*PRICE, "scheduled", *FLAGS), C)
            fitted[("expansion", "momentum")] = fit_logistic(g, "expansion", (*PRICE, "scheduled", *FLAGS, *MOMENTUM), C)
            fitted[("expansion", "gap_control")] = fit_logistic(h, "expansion", (*PRICE, "scheduled"), C)
            fitted[("expansion", "gap")] = fit_logistic(h, "expansion", (*PRICE, "scheduled", *GAP), C)
            fitted.update({("expansion", name): model for name, model in two_tail_models(g).items()})
        store(geo, fitted)
    return fits, pd.DataFrame(metadata)


def probability_col(head, arm, outcome):
    return f"{head}__{arm}__{outcome}"


def make_calls(data, fits, thresholds):
    f = data.merge(thresholds.drop(columns=["ordinary_fit_rows", "fit_last_target"]), on=["market", "geometry"], validate="many_to_one")
    result = []
    for geo, x in f.groupby("geometry", sort=False):
        g = x.copy()
        for (geometry, head, arm), model in fits.items():
            if geometry != geo:
                continue
            p = forecast(g, model, head, needs_gap=arm in ("gap", "gap_control"))
            for i, outcome in enumerate(HEADS[head]):
                g[probability_col(head, arm, outcome)] = p[:, i]
        result.append(g)
    out = pd.concat(result, ignore_index=True)
    assert not out.duplicated(KEY).any() and all(key not in out for key in HEADS)
    return out


def run():
    verify("PREFIX_LOCK.json")
    prefixes = add_flags(pd.read_parquet(ROOT / "PREFIX.parquet", use_threads=False))
    early = pd.read_parquet(ROOT / "EARLY_PATHS.parquet", use_threads=False)
    fixed, balanced = original_and_balanced()
    thresholds = threshold_rows(early)
    grades = label_paths(early, thresholds)
    known = merge_path(prefixes.loc[prefixes.part.isin(("fit", "gate"))], grades)
    fixed_level = join_roster(known, fixed, "calendar").dropna(subset=["market"])
    train = fixed_level.loc[fixed_level.part.eq("fit")]
    gate = fixed_level.loc[fixed_level.part.eq("gate")]
    C, sel, vals = select_C(train, gate)
    fits, meta = train_models(train, C)
    scope = predict_population(prefixes, (fixed, balanced), ("gate", "forward"))
    calls = make_calls(scope, fits, thresholds)
    write_table("THRESHOLDS.csv", thresholds)
    write_table("SELECTION_PAIRED_2017.csv", sel)
    write_json("SELECTION.json", {"chosen_C": C, "mean_Brier": vals, "method": "equal physical dates, markets and pre-release geometries",
                                  "calibration_rehearsal_physical_dates": int(sel.event_date.nunique())})
    write_table("FIT_SUPPORT.csv", meta)
    joblib.dump(fits, ROOT / "MODELS.joblib", compress=3)
    write_table("CALLS.parquet", calls)
    seal("FORECAST_LOCK.json", ("PREFIX_LOCK.json", "THRESHOLDS.csv", "SELECTION_PAIRED_2017.csv", "SELECTION.json",
                                "FIT_SUPPORT.csv", "MODELS.joblib", "CALLS.parquet"),
         forward_calls=int(calls.part.eq("forward").sum()), forward_target_rows_constructed=0,
         static_maturity_limit=CUT_FIT, tuning_maturity_limit=CUT_GATE)


if __name__ == "__main__":
    run()
