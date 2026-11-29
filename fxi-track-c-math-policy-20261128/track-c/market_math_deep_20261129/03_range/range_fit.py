"""Fit earlier range models and emit pre-outcome forecast files."""
import argparse
from collections import defaultdict

import range_inputs as s
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ARMS = ("clock", "trailing", "ewma", "har", "har_context", "tree", "tree_context", "tree_path")
POOL = ("stock_local_matched", "stock_pooled", "stock_leave_one_out")
TREES = {"max_iter": 38, "max_depth": 3, "max_leaf_nodes": 7, "min_samples_leaf": 12,
         "max_bins": 63, "l2_regularization": 2., "learning_rate": .08, "early_stopping": False,
         "random_state": 29112903}
SPECS = {
    "har": s.LOCAL, "har_context": s.LOCAL + s.CONTEXT, "tree": s.LOCAL,
    "tree_context": s.LOCAL + s.CONTEXT, "tree_path": s.LOCAL + s.CONTEXT + s.PATH,
}


def name(market, frame, endpoint):
    return f"{market}_{frame}_{endpoint}"


def empirical(v, w):
    order = np.argsort(v, kind="stable")
    positions = np.searchsorted(np.cumsum(w[order]), s.Q * w.sum())
    return v[order[positions]]


def weights(g):
    count = g.groupby("day").day.transform("size")
    return count.rdiv(1.).to_numpy() * len(g) / g.day.nunique()


def finite_band(arr):
    return np.sort(np.maximum(0., np.expm1(arr)), axis=1)


def climatology(fit, out):
    if not len(fit):
        return np.full((len(out), len(s.Q)), np.nan)
    global_q = empirical(fit.y.to_numpy(), weights(fit))
    result = np.tile(global_q, (len(out), 1))
    for group, values in fit.groupby("slot"):
        if values.day.nunique() >= 12:
            result[out.slot.to_numpy() == group] = empirical(values.y.to_numpy(), weights(values))
    return result


def feature_value(df, names):
    x = df[list(names)].to_numpy(dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def design(arr, prepared):
    mid, mean, scale = prepared
    missing = ~np.isfinite(arr)
    val = (np.where(missing, mid, arr) - mean) / scale
    return np.column_stack((val.clip(-8., 8.), missing))


def preprocessing(x, w):
    middle = np.array([np.median(xj[np.isfinite(xj)]) if np.isfinite(xj).any() else 0. for xj in x.T])
    xi = np.where(np.isfinite(x), x, middle)
    mu = np.average(xi, weights=w, axis=0)
    sigma = np.sqrt(np.average((xi - mu)**2, weights=w, axis=0))
    return middle, mu, np.where(sigma > 1e-9, sigma, 1.)


def estimate(arm, train, cal, out, normalized=False):
    if arm == "ewma":
        fvars = None
    else:
        fvars = SPECS["tree_context" if arm in POOL else arm]
    div = lambda tab: np.maximum(1., tab.ew_scale.to_numpy()) if normalized else np.ones(len(tab))
    y = np.log1p(train.y.to_numpy() / div(train))
    ycal = np.log1p(cal.y.to_numpy() / div(cal))
    wt, wc = weights(train), weights(cal)
    prep, est, resid = None, None, None
    if arm == "ewma":
        sfit, scal, sout = (np.log1p(v.ew_scale.to_numpy()) for v in (train, cal, out))
        resid = empirical(y - sfit, wt)
        rawcal, rawout = scal[:, None] + resid, sout[:, None] + resid
    else:
        xfit, xcal, xout = (feature_value(v, fvars) for v in (train, cal, out))
        if arm.startswith("har"):
            prep = preprocessing(xfit, wt)
            xfit, xcal, xout = (design(x, prep) for x in (xfit, xcal, xout))
            est = Ridge(alpha=35.).fit(xfit, y, sample_weight=wt)
            resid = empirical(y - est.predict(xfit), wt)
            rawcal, rawout = est.predict(xcal)[:, None] + resid, est.predict(xout)[:, None] + resid
        else:
            models = [
                HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **TREES).fit(xfit, y, sample_weight=wt)
                for quantile in s.Q
            ]
            rawcal = np.column_stack([f.predict(xcal) for f in models])
            rawout = np.column_stack([f.predict(xout) for f in models])
            est = models
    correction = np.array([empirical(ycal - rawcal[:, j], wc)[j] for j in range(len(s.Q))])
    pred = finite_band(rawout + correction) * div(out)[:, None]
    cal_band = finite_band(rawcal + correction) * div(cal)[:, None]
    assert np.isfinite(pred).all() and (np.diff(pred, axis=1) >= 0).all()
    mdl = {"columns": fvars, "estimator": est, "prep": prep, "raw_residual": resid, "correction": correction,
           "normalized": normalized}
    audit = {"cal_actual_coverage": float(np.average((cal.y >= cal_band[:, 0]) & (cal.y <= cal_band[:, -1]), weights=wc)),
             "cal_avg_width": float(np.average(cal_band[:, -1] - cal_band[:, 0], weights=wc))}
    return pred, mdl, audit


def sufficient(train, cal, target):
    a, b = (45, 10) if target == "weekly" else (100, 35)
    return train.day.nunique() >= a and cal.day.nunique() >= b


def phase(rows, source, period):
    part = rows[rows.phase.eq(period)].copy()
    if period != "out":
        part["y"] = s.join_mature(source, part, period)
    return part.reset_index(drop=True)


def record_bounds(out, arm, vals):
    for j, q in enumerate(s.QUANTILES):
        out[f"{arm}_{q}"] = vals[:, j].astype("float32")


def tape_row_label(tr):
    return {
        "eligible": len(tr), "finite": int(tr.y.notna().sum()),
        "eligible_scored_history": int((tr.y.notna() & tr.support).sum()),
        "qualified_dates": tr.loc[tr.y.notna() & tr.support, "day"].nunique(),
        "last_maturity": int(tr.maturity.max()) if len(tr) else None,
    }


def issue(rows, source, pending_stock):
    market, frame, target = (rows[k].iat[0] for k in ("market", "frame", "target"))
    f, c, o = (phase(rows, source, period) for period in ("fit", "cal", "out"))
    core_f = f[f.support & f.y.notna()]
    core_c = c[c.support & c.y.notna()]
    use_o = o.support.to_numpy()
    armed = sufficient(core_f, core_c, target)
    thresh = np.nanquantile(core_f.ew_scale, [1/3, 2/3]) if len(core_f) else np.array([np.nan, np.nan])
    idx = np.searchsorted(thresh, o.ew_scale.fillna(-1.).to_numpy(), side="right")
    o["regime"] = np.where(o.ew_scale.isna(), "missing", np.array(["low", "middle", "high"])[idx])
    keys = [*s.IDENTITY, "strict20"]
    if "label_index" in o:
        keys.append("label_index")
    if "legacy_q80" in o:
        keys += ["legacy_q80", "joint_legacy", "b"]
    call = o[keys].copy()
    fallback = climatology(f.dropna(subset=["y"]), o)
    rolling = o[[f"raw_{k}" for k in s.QUANTILES]].to_numpy()
    record_bounds(call, "clock", fallback)
    record_bounds(call, "trailing", np.where(np.isfinite(rolling), rolling, fallback))
    result = {"fit": tape_row_label(f), "cal": tape_row_label(c), "fitted": bool(armed),
              "regime_terciles": [float(x) if np.isfinite(x) else None for x in thresh],
              "evaluation_eligible": len(o), "evaluation_core": int(use_o.sum()), "cal_calibration": {}}
    bundle = {}
    for arm in ARMS[2:]:
        final = fallback.copy()
        if armed and use_o.any():
            p, fit, audit = estimate(arm, core_f, core_c, o.loc[use_o])
            final[use_o] = p
            bundle[arm] = fit
            result["cal_calibration"][arm] = audit
        record_bounds(call, arm, final)
    if market in s.STOCKS:
        pending_stock[target][market] = (call, o, core_f, core_c, result, bundle)
    else:
        store(call, result, bundle)


def store(call, result, bundle):
    tag = name(*(call[k].iat[0] for k in ("market", "frame", "target")))
    s.parquet(s.ROOT / f"CALL_{tag}.parquet", call)
    s.save(s.ROOT / f"TRAIN_{tag}.json", result)
    dest = s.ROOT / f"FIT_{tag}.joblib"
    assert not dest.exists()
    joblib.dump(bundle, dest, compress=3)
    print(f"Issued {tag} {len(call)} rows. Local train dates {result['fit']['qualified_dates']}", flush=True)


def intersect(tables):
    keys = [pd.MultiIndex.from_frame(t[["decision", "maturity"]]) for t in tables]
    common = keys[0].intersection(keys[1]).intersection(keys[2])
    return [t.loc[key.isin(common)] for t, key in zip(tables, keys, strict=True)], len(common)


def stock_match(stocks):
    for target, lookup in stocks.items():
        names = list(lookup)
        tf, train_days = intersect([lookup[key][2] for key in names])
        cf, cal_days = intersect([lookup[key][3] for key in names])
        of, out_days = intersect([lookup[key][1].query("support") for key in names])
        for j, market in enumerate(names):
            call, _, _, _, result, bundle = lookup[market]
            include = call.decision.isin(of[j].decision).to_numpy()
            result["stock_matched_fit_days"], result["stock_matched_cal_days"] = train_days, cal_days
            result["stock_matched_feature_days"] = out_days
            fit_pop = (tf[j], pd.concat(tf, ignore_index=True), pd.concat([tf[k] for k in range(3) if k != j], ignore_index=True))
            cal_pop = (cf[j], pd.concat(cf, ignore_index=True), pd.concat([cf[k] for k in range(3) if k != j], ignore_index=True))
            for arm, f, c in zip(POOL, fit_pop, cal_pop, strict=True):
                val = np.full((len(call), len(s.Q)), np.nan)
                if sufficient(f, c, target) and len(of[j]):
                    p, m, audit = estimate(arm, f, c, of[j], normalized=True)
                    val[include] = p
                    bundle[arm] = m
                    result["cal_calibration"][arm] = audit
                record_bounds(call, arm, val)
            store(call, result, bundle)


def longer_trace(market, days, panels):
    audit = []
    for task, (a, _) in panels.items():
        passed = a.loc[a.phase.eq("out") & a.support].index
        if not len(passed):
            continue
        f = a.loc[passed[0]]
        prefix_days = days[days.close_minute.le(f.decision)]
        # Rebuild the completed native history with the decision close still present.
        if task == "daily":
            _, span, weeks, context = s.longer_features(prefix_days)
            now = span.iloc[-1]
            np.testing.assert_allclose(now, f.prev1, equal_nan=True)
            np.testing.assert_allclose(context.iloc[-1].lag_daily5, f.lag_daily5, equal_nan=True)
        else:
            _, span, weeks, context = s.longer_features(days)
            k = np.flatnonzero(weeks.close_minute.eq(f.decision).to_numpy())[0]
            assert (days.close_minute[days.date_id.le(f.day)] <= f.decision).all()
            np.testing.assert_allclose(weeks.span.iloc[k], f.prev1)
        audit.append({"market": market, "target": task, "decision": int(f.decision),
                      "latest_close_in_prefix": int(prefix_days.close_minute.max()), "prev1_bps": float(f.prev1)})
    return audit


def issue_all():
    s.verify("DESIGN_SEAL.json")
    s.source_pins()
    traces, pending = [], defaultdict(dict)
    for market in s.MARKETS:
        origin = s.calendar(market)
        t = s.old.Tape(market)
        daily = s.session_prices(t, origin)
        heads, audit = s.intraday_panels(t, daily)
        traces.extend(audit)
        for head in heads.values():
            issue(head, t, pending)
        panels = s.native_longer(daily, market)
        traces.extend(longer_trace(market, daily, panels))
        for head, price in panels.values():
            issue(head, price, pending)
    stocks, proof = s.stock_sources(s.calendar("USA500"))
    for name0, daily in stocks.items():
        panels = s.native_longer(daily, name0)
        traces.extend(longer_trace(name0, daily, panels))
        for head, price in panels.values():
            issue(head, price, pending)
    stock_match(pending)
    s.save(s.ROOT / "PREFIX_TRACERS.json", traces)
    s.save(s.ROOT / "US_SOURCES.json", proof)
    s.save(s.ROOT / "MODEL_GRID.json", {"bands": s.QUANTILES, "trees": TREES, "ridge_alpha": 35.,
                                       "fit_columns": SPECS, "market_cell_baselines": ARMS, "equity_pools": POOL})


def register():
    s.source_pins(register=True)
    s.gcc_audit()
    s.seal("DESIGN_SEAL.json", [s.ROOT / n for n in ("PROTOCOL.md", "FEATURES.md", "range_inputs.py", "range_fit.py",
                                                    "SOURCE_PINS.json", "GCC_METADATA.json")],
           forward_labels_joined=0, numeric_threads=1)


def lock():
    s.verify("DESIGN_SEAL.json")
    s.verify("SCORER_SEAL.json")
    calls = sorted(s.ROOT.glob("CALL_*.parquet"))
    assert len(calls) == 38
    paths = [s.ROOT / k for k in ("DESIGN_SEAL.json", "SCORER_SEAL.json", "PREFIX_TRACERS.json",
                                  "US_SOURCES.json", "MODEL_GRID.json")]
    s.seal("FORECAST_LOCK.json", [*paths, *calls, *sorted(s.ROOT.glob("TRAIN_*.json")),
                                  *sorted(s.ROOT.glob("FIT_*.joblib"))], forward_labels_joined=0, reserve_opened=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "issue", "lock"))
    with threadpool_limits(limits=1):
        {"register": register, "issue": issue_all, "lock": lock}[parser.parse_args().action]()
