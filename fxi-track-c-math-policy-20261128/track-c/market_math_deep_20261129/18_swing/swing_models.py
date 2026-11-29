"""Static earlier-only forecasts and expanding, out-of-fold entry calls."""
from io import BytesIO

import swing_sources as s
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARAMS = dict(max_iter=48, max_leaf_nodes=7, learning_rate=.06, min_samples_leaf=35,
              l2_regularization=6., early_stopping=False, random_state=291129)
TASKS = {**{f"return_{h}": (h, "return") for h in s.HORIZONS}, "gap": (1, "gap"),
         **{f"adverse_{side}_{h}": (h, f"adverse_{side}") for side in ("long", "short") for h in s.HORIZONS}}
KEY = ["market", "clock", "sid"]
MIN_FIT = 60


def horizons(axis, dates, h):
    ends = axis.sid.to_numpy(dtype=int) + h
    valid = ends < len(dates)
    days = dates.date_id.to_numpy(dtype=int)
    return ends, np.where(valid, days[np.minimum(ends, len(dates)-1)], -1)


def label_values(axis, dates, name, before=None):
    h, kind = TASKS[name]
    i = axis.sid.to_numpy(dtype=int)
    j, ends = horizons(axis, dates, h)
    scheduled = ends >= 0
    grade = scheduled & ((ends < before) if before is not None else True)
    values = np.full(len(axis), np.nan)
    reason = np.where(scheduled, "eligible", "past_source_calendar").astype(object)
    reason[scheduled & ~grade] = "past_fold_maturity"
    opened, closed = dates.open_px.to_numpy(), dates.close_px.to_numpy()
    admitted = dates.admitted.to_numpy(dtype=bool)
    high, low = dates.day_high.to_numpy(), dates.day_low.to_numpy()
    current = axis.spot.to_numpy(float)
    is_equity = int(axis.clock.iloc[0]) == 0
    for n in np.flatnonzero(grade):
        first, last = i[n], j[n]
        if not admitted[first:last+1].all():
            reason[n] = "unsupported_calendar_step"
            continue
        if not np.isfinite(current[n]):
            reason[n] = "missing_decision_mark"
            continue
        if kind == "gap":
            if not np.isfinite([closed[first], opened[last]]).all():
                reason[n] = "missing_exact_gap_quote"
                continue
            values[n] = 1e4*np.log(opened[last]/closed[first])
        elif not np.isfinite(closed[first:last+1]).all():
            reason[n] = "missing_scheduled_close"
        elif kind == "return":
            values[n] = 1e4*np.log(closed[last]/current[n])
        else:
            lows = low[first+1:last+1] if is_equity else np.r_[axis.tail_low.iloc[n], low[first+1:last+1]]
            highs = high[first+1:last+1] if is_equity else np.r_[axis.tail_high.iloc[n], high[first+1:last+1]]
            if not np.isfinite(lows).all() or not np.isfinite(highs).all():
                reason[n] = "incomplete_remaining_path"
                continue
            values[n] = 1e4*max(0., np.log(current[n]/lows.min()) if kind == "adverse_long"
                                else np.log(highs.max()/current[n]))
    reason[np.isfinite(values)] = "resolved"
    return values, reason, ends


def lin(kind):
    estimator = Ridge(alpha=40.) if kind == "mean" else LogisticRegression(C=.25, max_iter=300)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                         StandardScaler(), estimator)


def fit_group(axis, target, cols, family, with_prob):
    observed = axis.spot.notna() & axis.vol20.notna() & np.isfinite(target)
    select = axis.loc[observed]
    meta = {"n": len(select), "dates": int(select.date_id.nunique()), "cols": cols, "family": family,
            "last_origin_date_id": int(select.date_id.max()) if len(select) else None,
            "field_counts": {name: int(select[name].notna().sum()) for name in cols}}
    if len(select) < MIN_FIT:
        return (None, None), meta
    x = select[cols].to_numpy(float)
    y = np.asarray(target)[observed]
    weights = s.c.weights(select.date_id)
    scale = select.vol20.clip(lower=1.).to_numpy()
    if family == "linear":
        mean = lin("mean").fit(x, y/scale, ridge__sample_weight=weights)
    else:
        mean = HistGradientBoostingRegressor(**PARAMS).fit(x, y/scale, sample_weight=weights)
    sign = y > 0.
    prob = None
    if with_prob:
        if np.unique(sign).size == 1:
            prob = float(sign[0])
        elif family == "linear":
            prob = lin("prob").fit(x, sign, logisticregression__sample_weight=weights)
        else:
            prob = HistGradientBoostingClassifier(**PARAMS).fit(x, sign, sample_weight=weights)
    return (mean, prob), meta


def issue(axis, cols, fitted, adverse=False):
    x = axis[cols].to_numpy(float)
    ready = axis.spot.notna().to_numpy() & axis.vol20.notna().to_numpy()
    mean, prob = fitted
    prediction = np.full(len(x), np.nan)
    probability = np.full(len(x), np.nan)
    if mean is not None and ready.any():
        prediction[ready] = mean.predict(x[ready])*axis.vol20.clip(lower=1.).to_numpy()[ready]
        if adverse:
            prediction[ready] = np.maximum(prediction[ready],0.)
        if prob is not None:
            probability[ready] = prob if np.isscalar(prob) else prob.predict_proba(x[ready])[:,1]
    return prediction, probability


def serialize(name, obj):
    handle = BytesIO()
    joblib.dump(obj, handle, compress=3)
    s.c.put(s.ROOT/name, handle.getvalue())


def model_pairs(clock):
    if clock == 0:
        return {"simple": (s.BASE,"linear"), "rich": (s.FEATURES_EQ,"hgb"),
                "other_names": (s.FEATURES_EQ,"hgb")}
    return {"simple": (s.FEATURES_PRICE,"linear"), "price_tree": (s.FEATURES_PRICE,"hgb"),
            "rich": (s.FEATURES_MARKET,"hgb")}


def fit_forecasts(equities, refs):
    data = {(name, 0): (x, x) for name, x in equities.items()}
    for name, (x, dates, _) in refs.items():
        for clock in s.CLOCKS:
            data[(name,clock)] = (x[x.clock.eq(clock)].reset_index(drop=True), dates)
    calls, oof, receipt, models = [], [], [], {}
    fit_cut = s.c.cutoff(2016)
    for (market, clock), (x, dates) in data.items():
        gov = (x.year.ge(2017) & ((x.year.ne(2017)) | (x.date_id < s.c.cutoff(2017))))
        test = x.loc[gov]
        for name,(h,kind) in TASKS.items():
            y, _, maturity = label_values(x, dates, name, before=fit_cut)
            true = np.flatnonzero(np.isfinite(y))
            assert (maturity[true]<fit_cut).all() and not np.isfinite(y[x.year>=2017]).any()
            truth = test[["market","clock","sid","date_id","session","year","fomc"]].copy()
            truth["task"], truth["horizon"] = name, h
            truth["maturity_date_id"] = horizons(test,dates,h)[1]
            train_vol = x.vol20[x.date_id.lt(fit_cut)&x.spot.notna()].median()
            truth["volatility_regime"] = np.where(test.vol20.isna(), "unobserved", "normal")
            truth.loc[test.vol20 > train_vol,"volatility_regime"] = "high"
            for arm,(cols,family) in model_pairs(clock).items():
                train, target = x, y
                if arm == "other_names":
                    donor = [part for asset,part in equities.items() if asset != market]
                    train = pd.concat(donor, ignore_index=True)
                    target = np.concatenate([label_values(part,part,name,before=fit_cut)[0] for part in donor])
                    assert market not in set(train.market)
                model, note = fit_group(train,target,cols,family,not kind.startswith("adverse"))
                models[(market,clock,name,arm)] = model
                receipt.append({"market":market,"clock":clock,"task":name,"fit":arm,
                                "donors":sorted(set(train.market)),"origin_before":int(fit_cut),
                                "label_maturity_before":int(fit_cut),**note})
                mean, prob = issue(test,cols,model,kind.startswith("adverse"))
                truth[f"mean_{arm}"], truth[f"prob_{arm}"] = mean,prob
            calls.append(truth)
            if clock != 0 and kind == "return":
                fold = truth[truth.year.eq(2017)][KEY+["year","date_id","maturity_date_id","horizon","mean_rich"]].copy()
                fold["entry_fit_end_year"] = 2016
                oof.append(fold)
                for origin in (2015, 2016):
                    cutoff = s.c.cutoff(origin-1)
                    yy, _, end = label_values(x,dates,name,before=cutoff)
                    assert (end[np.isfinite(yy)] < cutoff).all()
                    model,note = fit_group(x,yy,s.FEATURES_MARKET,"hgb",False)
                    models[(market,clock,name,f"entry_oof_{origin}")] = model
                    receipt.append({"market":market,"clock":clock,"task":name,"fit":f"entry_oof_{origin}",
                                    "donors":[market],"origin_before":int(cutoff),
                                    "label_maturity_before":int(cutoff),**note})
                    complete = x.loc[x.year.eq(origin)]
                    fold = complete[KEY+["year","date_id"]].copy()
                    fold["horizon"], fold["entry_fit_end_year"] = h, origin-1
                    fold["maturity_date_id"] = horizons(complete,dates,h)[1]
                    fold["mean_rich"] = issue(complete,s.FEATURES_MARKET,model)[0]
                    oof.append(fold)
        print("fitted forecasts",market,clock,len(test),flush=True)
    fc = pd.concat(calls,ignore_index=True)
    old = pd.concat(oof,ignore_index=True)
    assert not fc.duplicated(KEY+["task"]).any() and not old.duplicated(KEY+["horizon"]).any()
    assert (old.entry_fit_end_year < old.year).all()
    return fc, old, receipt, models
