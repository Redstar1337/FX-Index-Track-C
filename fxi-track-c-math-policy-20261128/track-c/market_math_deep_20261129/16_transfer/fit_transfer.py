"""Select on 2017, refit on the original earlier sample, and seal all ungraded calls."""

from build_transfer import (
    CONTEXT, CUT_2016, CUT_2017, DAILY, ELAPSED, FRAMES, HEADS, MARKETS, META, NATIVE, PRICE, ROOT, SEED,
    START_2017, START_2018, WIDTHS, native_file, seal, verify, write_json, write_table,
)
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

PRICE_COLS = tuple(PRICE)
NATIVE_COLS = tuple(NATIVE)
CONTEXT_COLS = (*NATIVE, *CONTEXT)
MODELS = (
    "seasonal", "price", "native", "elapsed", "higher", "clock_zero", "clock_native_same_t", "market_zero",
    "pool_full", "pool_size", "hold_market", "hold_clock", "exact24_native",
)
OTHER = {"EURUSD": "GBPUSD", "GBPUSD": "EURUSD", "USA500": "USTech", "USTech": "USA500"}
BATCH = 25_000
CAP = 16
PRESETS = (0.05, 0.5)
HISTORY_FLAGS = tuple(key for key in (*NATIVE, *ELAPSED, *CONTEXT) if key not in {
    "clock_sin", "clock_cos", "span_expected", "source_spread_bps", "minutes_since_open", "minutes_until_close",
})
RAW_MODEL_COLUMNS = tuple(dict.fromkeys((*NATIVE, *ELAPSED, *CONTEXT)))
SCORE_META = (
    *META, "higher_t", "return_1_bps", "bar_range_bps", "source_spread_bps", "tr20_bps",
    "closevol5_bps", "macd", "rads_level", "ema174_distance",
)


def tag(market, frame, arm):
    return f"{market}:{frame}:{arm}"


def call_file(market, frame):
    return f"CALLS_{market}_{frame}.parquet"


def read_prefix(market, frame, columns=None, lower=None, upper=None):
    filters = []
    if lower is not None:
        filters.append(("t", ">=", lower))
    if upper is not None:
        filters.append(("t", "<", upper))
    return pd.read_parquet(ROOT / native_file(market, frame), columns=columns, filters=filters or None, use_threads=False)


def label_position(index, t):
    ix = np.searchsorted(index, t).clip(0, len(index) - 1)
    return ix, index[ix] == t


def stable_rank(values, salt):
    x = np.asarray(values, dtype=np.uint64).copy()
    x += np.uint64(salt + 0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def nth_in_group(keys):
    if len(keys) == 0:
        return np.empty(0, dtype=int)
    indices = np.arange(len(keys))
    return indices - np.maximum.accumulate(np.where(np.r_[True, keys[1:] != keys[:-1]], indices, 0))


def earliest(priors, y, cutoff):
    t = priors.t.to_numpy()
    lookup = y.t.to_numpy()
    ix, seen = label_position(lookup, t)
    g = priors.complete.to_numpy() & seen & (priors.u.to_numpy() < cutoff) & (priors.u.to_numpy() > t)
    g &= np.isfinite(y.up.to_numpy()[ix])
    values = y[["u", *HEADS]].iloc[ix[g]].to_numpy()
    assert np.array_equal(priors.u.to_numpy()[g], values[:, 0])
    known = priors.loc[g].copy()
    known[list(HEADS)] = values[:, 1:].astype(np.uint8)
    return known


def sample_native(priors):
    d = priors.date_id.to_numpy()
    order = np.lexsort((stable_rank(priors.t.to_numpy(), SEED), d))
    return priors.iloc[np.sort(order[nth_in_group(d[order]) < CAP])].reset_index(drop=True)


def attach_identity(g, market, frame):
    g["market"] = np.uint8(MARKETS.index(market))
    g["frame"] = np.int16(frame)
    return g


def earlier_data():
    train, gate = {}, {}
    cols = list(dict.fromkeys((*META, *RAW_MODEL_COLUMNS)))
    for market in MARKETS:
        yy = {frame: pd.read_parquet(ROOT / f"EARLY_LABELS_{market}_{frame}.parquet", use_threads=False)
              for frame in (1, DAILY)}
        for frame in FRAMES:
            horizon = DAILY if frame == DAILY else 1
            g = read_prefix(market, frame, cols, upper=START_2017)
            key = (market, frame)
            train[key] = attach_identity(sample_native(earliest(g, yy[horizon], CUT_2016)), market, frame)
            if frame in (5, DAILY):
                g = read_prefix(market, frame, cols, lower=START_2017, upper=START_2018)
                gate[key] = attach_identity(earliest(g, yy[horizon], CUT_2017), market, frame)
    return train, gate


def weight_frame(a):
    n_t = a.groupby(["market", "frame", "date_id"], sort=False).t.transform("size").to_numpy()
    days = a[["market", "frame", "date_id"]].drop_duplicates().groupby(["market", "frame"]).size()
    offsets = pd.MultiIndex.from_arrays((a.market, a.frame))
    n_days = days.reindex(offsets).to_numpy()
    w = 1.0 / (n_t * n_days)
    return w / w.mean()


def identity(g):
    return g.market.to_numpy(np.int64) * 100_000_000 + g.t.to_numpy(np.int64)


def pooled(train, daily, omit_market=None, omit_frame=None):
    pieces = []
    for market, frame in sorted(train, key=lambda k: -k[1]):
        if (frame == DAILY) != daily or frame == 10 or frame == omit_frame or market == omit_market:
            continue
        g = train[(market, frame)]
        if g.empty:
            continue
        pieces.append(g)
    a = pd.concat(pieces, ignore_index=True)
    keys = identity(a)
    keep = ~pd.Index(keys).duplicated()
    out = a.loc[keep].reset_index(drop=True)
    assert len(out) == len(np.unique(identity(out)))
    return out, (len(a) - len(out))


def sample_equal_pool(a, n, salt):
    if n >= len(a):
        return a
    cell = a.market.to_numpy(np.int32) * 2000 + a.frame.to_numpy(np.int32)
    priority = stable_rank(identity(a), salt)
    order = np.lexsort((priority, cell))
    strata_order = nth_in_group(cell[order])
    return a.iloc[order[np.lexsort((priority[order], strata_order))[:n]]].reset_index(drop=True)


def effects(a):
    codes = a.market.to_numpy()
    width = a.frame.to_numpy()
    return np.column_stack(
        (
            *((codes == k).astype(float) for k in range(1, len(MARKETS))),
            np.log2(width / 5),
            *((width == k).astype(float) for k in WIDTHS if k != 5),
        )
    )


def transformed(a, spec):
    x = a[list(spec["columns"])].to_numpy(dtype=np.float64, copy=True)
    present = np.isfinite(x)
    x -= spec["mean"]
    x /= spec["sd"]
    x[~present] = 0
    np.clip(x, -8, 8, out=x)
    x = np.concatenate((x, present[:, spec["flag_ix"]]), axis=1)
    if spec["effects"]:
        x = np.column_stack((x, effects(a)))
    return x


def learn(a, cols, regularization, heads=HEADS, use_effects=False):
    output = {}
    stats = {
        "rows": len(a), "dates": a.date_id.nunique(), "markets": a.market.nunique(), "clocks": a.frame.nunique(),
        "last_maturity_minute": int(a.u.max()) if len(a) else None,
    }
    if len(a) < 100 or a.date_id.nunique() < 60:
        return output, {**stats, "reason": "fewer than 100 earlier rows or 60 earlier dates"}
    w = weight_frame(a)
    stats["weighted_effective_rows"] = float(w.sum() ** 2 / np.dot(w, w))
    x = a[list(cols)].to_numpy(dtype=np.float64, copy=True)
    present = np.isfinite(x)
    covered = w @ present
    x[~present] = 0
    mean = np.divide(w @ x, covered, out=np.zeros(x.shape[1]), where=covered > 0)
    second = np.divide(w @ (x**2), covered, out=np.zeros(x.shape[1]), where=covered > 0)
    variance = np.maximum(0, second - mean**2)
    spec = {
        "columns": cols, "mean": mean, "sd": np.sqrt(np.where(variance > 1e-12, variance, 1)),
        "flag_ix": np.array([i for i, name in enumerate(cols) if name in HISTORY_FLAGS], dtype=int),
        "effects": use_effects,
    }
    Z = transformed(a, spec)
    stats["reason"] = ""
    stats["finite_feature_count"] = (covered > 0).sum()
    for head in heads:
        y = a[head].to_numpy(dtype=np.uint8)
        counts = np.bincount(y, minlength=2)
        stats[f"{head}_positives"] = int(counts[1])
        stats[f"{head}_weighted_rate"] = float(np.dot(w, y) / w.sum())
        if counts.min() < 12:
            continue
        model = LogisticRegression(C=regularization, max_iter=160, tol=2e-4, solver="lbfgs")
        model.fit(Z, y, sample_weight=w)
        output[head] = {
            **spec, "coef": model.coef_.ravel(), "intercept": float(model.intercept_[0]), "iterations": int(model.n_iter_[0]),
        }
    return output, stats


def predict(a, model):
    p = np.full(len(a), np.nan, dtype=np.float32)
    if model is None:
        return p
    safe = np.flatnonzero(a.complete.to_numpy())
    for step in range(0, len(safe), BATCH):
        pos = safe[step:step + BATCH]
        x = transformed(a.iloc[pos], model)
        p[pos] = expit(x @ model["coef"] + model["intercept"]).clip(1e-5, 1 - 1e-5)
    return p


def season_bin(a):
    return (a.session_elapsed.to_numpy(int) - 1).clip(0) // 120


def fit_season(a):
    if a.empty:
        return {}
    w = weight_frame(a)
    bins = season_bin(a)
    n_dates = a.date_id.nunique()
    w *= n_dates / w.sum()
    total = np.bincount(bins, weights=w, minlength=12)
    predictions = {}
    for head in HEADS:
        y = a[head].to_numpy()
        if len(a) < 100 or n_dates < 60 or np.count_nonzero(y) < 12 or np.count_nonzero(y == 0) < 12:
            continue
        p = (np.dot(y, w) + 1) / (w.sum() + 2)
        predictions[head] = (np.bincount(bins, weights=w * y, minlength=12) + 12 * p) / (total + 12)
    return predictions


def seasonal_predict(a, fit):
    return (np.where(a.complete, fit[season_bin(a)], np.nan).astype(np.float32) if fit is not None
            else np.full(len(a), np.nan, dtype=np.float32))


def select_regularization(train, gate):
    rows = []
    for (market, frame), dev in gate.items():
        for C in PRESETS:
            models, _ = learn(train[(market, frame)], NATIVE_COLS, C)
            for head in HEADS:
                if head not in models or dev.empty:
                    continue
                p = predict(dev, models[head])
                daily = pd.Series((p - dev[head].to_numpy()) ** 2).groupby(dev.date_id.to_numpy()).mean()
                rows.append({"market": market, "frame": frame, "head": head, "C": C, "dates": len(daily),
                             "rows": len(dev), "Brier": daily.mean()})
    table = pd.DataFrame(rows)
    selected = table.groupby("C").Brier.mean().sort_values(kind="stable").index[0]
    return table, float(selected)


def record(archive, stats, name, data, cols, regularization, use_effects=False, duplicates=0):
    model, details = learn(data, cols, regularization, use_effects=use_effects)
    archive[name] = model
    stats.append(
        {"fit": name, **details, "deduplicated_repeated_targets": duplicates, "features": len(cols),
         "up_fit": "up" in model, "abs10_fit": "abs10" in model,
         **{f"{head}_iterations": model[head]["iterations"] for head in model}}
    )


def fit_all(train, chosen):
    models, training = {}, []
    intraday, duplicate_intra = pooled(train, False)
    daily, duplicate_daily = pooled(train, True)
    pools = {False: (intraday, duplicate_intra), True: (daily, duplicate_daily)}
    for daily_flag, (p, duplicates) in pools.items():
        suffix = "daily" if daily_flag else "intraday"
        record(models, training, suffix + ":pool_full", p, NATIVE_COLS, chosen, True, duplicates)
        for market in MARKETS:
            h, d = pooled(train, daily_flag, omit_market=market)
            record(models, training, f"{suffix}:{market}:hold_market", h, NATIVE_COLS, chosen, True, d)
    for frame in WIDTHS:
        h, d = pooled(train, False, omit_frame=frame)
        record(models, training, f"intraday:{frame}:hold_clock", h, NATIVE_COLS, chosen, True, d)
    for (market, frame), g in train.items():
        print("fit", market, frame, len(g), flush=True)
        p, _ = pools[frame == DAILY]
        if len(g):
            limited = sample_equal_pool(p, len(g), SEED + frame)
        else:
            limited = p.iloc[:0]
        for arm, data, cols, eff in (
            ("price", g, PRICE_COLS, False), ("native", g, NATIVE_COLS, False),
            ("elapsed", g, ELAPSED, False), ("higher", g, CONTEXT_COLS, False),
            ("pool_size", limited, NATIVE_COLS, True),
        ):
            record(models, training, tag(market, frame, arm), data, cols, chosen, eff)
        models[tag(market, frame, "seasonal")] = fit_season(g)
        if frame == DAILY:
            exact = g.loc[g.u - g.t == 1440]
            record(models, training, tag(market, frame, "exact24_native"), exact, NATIVE_COLS, chosen)
    return models, pd.DataFrame(training)


def model_key(market, frame, arm):
    pool = "daily" if frame == DAILY else "intraday"
    if arm == "clock_zero" or arm == "clock_native_same_t":
        return tag(market, 15 if frame == 5 else 5, "native")
    if arm == "market_zero":
        return tag(OTHER[market], frame, "native")
    if arm == "pool_full":
        return pool + ":pool_full"
    if arm == "hold_market":
        return f"{pool}:{market}:hold_market"
    if arm == "hold_clock":
        return f"{pool}:{frame}:hold_clock"
    return tag(market, frame, arm)


def matched_donor(target, other):
    p, found = label_position(other.t.to_numpy(), target.t.to_numpy())
    common_scheduled = found & (target.u.to_numpy() == other.u.to_numpy()[p])
    common_observed = common_scheduled & target.complete.to_numpy() & other.complete.to_numpy()[p]
    return p, common_scheduled, common_observed


def issued(g):
    rehearsal = (g.t >= START_2017) & (g.t < START_2018) & (g.u > g.t) & (g.u < CUT_2017)
    development = g.t >= START_2018
    return g.loc[rehearsal | development].reset_index(drop=True)


def write_calls(market, frame, models, donors, peers):
    g = attach_identity(issued(read_prefix(market, frame)), market, frame)
    daily = frame == DAILY
    other = peers[(OTHER[market], frame)]
    _, mf, mo = matched_donor(g, other)
    out = g[list(SCORE_META)].copy()
    out["same_market_pair_tu_scheduled"] = mf
    out["same_market_pair_tu_observed"] = mo
    if not daily:
        donor_frame = 15 if frame == 5 else 5
        donor = donors[(market, donor_frame)]
        ix, common, observed = matched_donor(g, donor)
    else:
        common, observed = np.zeros(len(g), dtype=bool), np.zeros(len(g), dtype=bool)
    out["common_clock_scheduled"] = common
    out["common_clock_observed"] = observed
    for arm in MODELS:
        if daily and arm in ("clock_zero", "clock_native_same_t", "hold_clock", "elapsed"):
            continue
        if not daily and arm == "exact24_native":
            continue
        fit = models[model_key(market, frame, arm)]
        for head in HEADS:
            key = f"{head}__{arm}"
            model = fit.get(head)
            if arm == "seasonal":
                out[key] = seasonal_predict(g, model)
            elif arm == "clock_native_same_t":
                p = np.full(len(g), np.nan, dtype=np.float32)
                if observed.any():
                    source = attach_identity(donor.iloc[ix[observed]].copy(), market, donor_frame)
                    p[observed] = predict(source, model)
                out[key] = p
            else:
                out[key] = predict(g, model)
                if arm == "exact24_native":
                    out.loc[g.u - g.t != 1440, key] = np.nan
    assert out.t.is_unique
    assert ((out.higher_t < 0) | (out.higher_t <= out.t)).all()
    assert not any(k in out for k in (*HEADS, "delta_bps"))
    name = call_file(market, frame)
    write_table(name, out)
    print("calls", market, frame, len(out), flush=True)
    return name


def run():
    verify("FIT_REGISTRATION.json")
    for m in MARKETS:
        verify(f"SOURCE_{m}.json")
    train, gate = earlier_data()
    selection, chosen = select_regularization(train, gate)
    write_table("REHEARSAL_SELECTION.csv", selection)
    write_json("SELECTION.json", {"selected_C": chosen, "candidates": PRESETS,
                                  "phase": "2017 rehearsal only", "tune_metric": "mean of session-equal Brier for each market, clock and target",
                                  "forward_labels_joined": 0})
    models, training = fit_all(train, chosen)
    write_table("TRAINING.csv", training)
    joblib.dump(models, ROOT / "MODELS.joblib", compress=3)
    del train, gate
    peers, donors = {}, {}
    for m in MARKETS:
        for f in FRAMES:
            peers[(m, f)] = read_prefix(m, f, ["t", "u", "complete"], lower=START_2017)
        for f in (5, 15):
            donors[(m, f)] = read_prefix(m, f, list(dict.fromkeys((*META, *NATIVE_COLS))), lower=START_2017)
    calls = [write_calls(m, f, models, donors, peers) for m in MARKETS for f in FRAMES]
    files = (
        "FIT_REGISTRATION.json", "REHEARSAL_SELECTION.csv", "SELECTION.json", "TRAINING.csv", "MODELS.joblib",
        *(f"SOURCE_{m}.json" for m in MARKETS), *calls,
    )
    seal("FORECAST_LOCK.json", files, frozen_static_fits=True, reserved_from="2022-01-01", forward_targets_joined=0)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "register":
        verify("REGISTRATION.json")
        seal("FIT_REGISTRATION.json", ("REGISTRATION.json", "fit_transfer.py"), tuning_year=2017, forecast_score_calls=0)
    else:
        run()
