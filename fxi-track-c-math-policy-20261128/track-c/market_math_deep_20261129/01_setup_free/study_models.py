"""Earlier-only setup-free entry calls and held-action learners."""
from io import BytesIO

import study_data as d
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ENTRY_OPTS = dict(max_iter=64, max_leaf_nodes=9, learning_rate=.055, min_samples_leaf=100,
                  l2_regularization=6., early_stopping=False, random_state=291129)
EXIT_OPTS = dict(max_iter=48, max_leaf_nodes=7, learning_rate=.055, min_samples_leaf=60,
                 l2_regularization=8., early_stopping=False, random_state=291129)
ENTRY_MODELS = {
    "price": (d.PRICE, "hgb"),
    "structure": (d.PRICE + d.STRUCTURE, "hgb"),
    "augmented": (d.FEATURES["augmented"], "hgb"),
    "ridge": (d.PRICE, "ridge"),
}
HELD_BASIC = ["side", "age", "reference_time_left", "marked_net", "max_favorable",
              "max_adverse", "initial_width_bps", "book_observed_spread"]
HELD_MODELS = {
    "state": HELD_BASIC,
    "full": list(dict.fromkeys(HELD_BASIC + d.FEATURES["augmented"] + ["entry_value", "entry_margin"])),
}


def safe_date(day_id):
    return str(pd.to_datetime(int(day_id), unit="D").date())


def safe_stamp(minute):
    return pd.Timestamp(int(minute), unit="m", tz="UTC").isoformat()


def train_before(frame, year, label, maturity):
    last = d.wave.cutoff(year)
    mature_by = last * 1440
    keep = frame.date_id.lt(last) & frame[maturity].lt(mature_by) & frame[label].notna()
    return frame[keep]


def fit_rows(earlier, label, cols, family, params, maturity):
    assert len(earlier) >= 200
    weight = d.wave.weights(earlier.date_id)
    x = earlier[cols].to_numpy(np.float32)
    y = earlier[label].to_numpy(float)
    if family == "ridge":
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=100.))
        model.fit(x, y, ridge__sample_weight=weight)
    else:
        model = HistGradientBoostingRegressor(**params).fit(x, y, sample_weight=weight)
    note = {
        "examples": len(earlier), "sessions": int(earlier.date_id.nunique()),
        "first_session": safe_date(earlier.date_id.min()), "last_session": safe_date(earlier.date_id.max()),
        "last_label_mature_utc": safe_stamp(earlier[maturity].max()),
        "feature_counts": {name: int(count) for name, count in zip(cols, np.isfinite(x).sum(axis=0), strict=True)},
        "model": family, "target": label,
    }
    return model, note


def score_rows(model, table, cols):
    return model.predict(table[cols].to_numpy(np.float32))


def save_models(name, payload):
    stream = BytesIO()
    joblib.dump(payload, stream, compress=3)
    d.wave.put(d.ROOT / name, stream.getvalue())


def stage_entry(market, frame):
    d.verified(f"PREFIX_{market}.json")
    prefix = pd.read_parquet(d.ROOT / f"PREFIX_{market}_{frame}.parquet")
    earlier = prefix[prefix.year <= 2017].reset_index(drop=True)
    labs = d.label_table(market, frame, "PRIOR", earlier)
    earlier = pd.concat([earlier, labs], axis=1)
    earlier["maturity"] = earlier.open_minute + earlier.exit_i + 1
    static = train_before(earlier, 2016, "net", "maturity")
    main_rows = (prefix.year >= 2018) | ((prefix.year == 2017) & (prefix.date_id < d.wave.cutoff(2017)))
    calls = prefix.loc[(prefix.year >= 2015) & ((prefix.year != 2017) | main_rows),
                       [*d.KEY, "year", "utc", "open_minute", "flat", "price_ready"]].copy()
    calls["entry_fit_end_year"] = np.minimum(calls.year - 1, 2016).astype("int16")
    models, notes = {}, {}
    for arm, (cols, family) in ENTRY_MODELS.items():
        model, notes[arm] = fit_rows(static, "net", cols, family, ENTRY_OPTS, "maturity")
        models[arm] = model
        selected = main_rows & prefix.price_ready
        calls[arm] = np.nan
        calls.loc[prefix.index[selected], arm] = score_rows(model, prefix[selected], cols).astype("float32")
    for year in (2015, 2016):
        earlier_fold = train_before(earlier, year-1, "net", "maturity")
        cols = d.FEATURES["augmented"]
        model, notes[f"oof_{year}"] = fit_rows(earlier_fold, "net", cols, "hgb", ENTRY_OPTS, "maturity")
        models[f"oof_{year}"] = model
        assert earlier_fold.year.max() < year
        use = prefix.year.eq(year) & prefix.price_ready
        calls.loc[prefix.index[use], "augmented"] = score_rows(model, prefix[use], cols).astype("float32")
    calls = calls.reset_index(drop=True)
    assert len(calls) % 2 == 0 and (calls.side.to_numpy()[::2] == 1).all()
    assert (calls.side.to_numpy()[1::2] == -1).all()
    assert np.array_equal(calls.utc.to_numpy()[::2], calls.utc.to_numpy()[1::2])
    name = f"{market}_{frame}"
    predictions, fitted = f"ENTRY_CALLS_{name}.parquet", f"ENTRY_FITS_{name}.joblib"
    d.write(predictions, calls)
    save_models(fitted, models)
    d.stage(f"ENTRY_ISSUED_{name}.json", [predictions, fitted], fits=notes,
            hgb_params=ENTRY_OPTS, threshold_bps=0., feature_blocks={k: v[0] for k, v in ENTRY_MODELS.items()},
            prefix_seal=d.wave.digest(d.ROOT / f"PREFIX_{market}.json"),
            forward_payoff_opens=0)
    print("issued entry", market, frame, len(calls), flush=True)


def choices(series, positive):
    values = series.to_numpy().reshape((-1, 2))
    long, short = values.T
    floor = 0. if positive else -np.inf
    return np.where(long > np.maximum(floor, short), 1,
                    np.where(short > np.maximum(floor, long), -1, 0)).astype(np.int8)
