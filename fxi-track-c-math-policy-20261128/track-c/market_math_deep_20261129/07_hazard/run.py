"""Fit and seal experiment 07 in chronological stages."""

from datetime import datetime, timezone
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parent
WAVE = ROOT.parent.parent / "market_math_wave1_20261129"
PROTOCOL_HASH = "520ff0f2af7a012dda6e872e1ece41a2d7daed4f19409b84037ac8449c88aebb"
WAVE_HASH = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
sys.dont_write_bytecode = True
for environment_key in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS",
):
    os.environ[environment_key] = "1"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(ROOT.parent))

import joblib
from numba import njit
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import project_features as project
import common as wave
import forecast as wave_fit
import rulers
from paths import cash, first_mask, monitored

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
LIMITS = threadpool_limits(limits=1)

DEADLINES = (5, 10, 15, 20, 30, 45, 60)
SPAN = tuple(np.diff((0, *DEADLINES)).tolist())
MARKETS = ("USTech", "EURUSD")
FIT_END = np.datetime64("2016-12-19", "D").astype(int)
GATE_END = np.datetime64("2017-12-18", "D").astype(int)
KEY = ["date_id", "t", "side"]
PRICE = list(wave_fit.P)
BASIC = ["side", "time_frac", "left_min", "spread_bps", "sep_bps", "sigma", "offset_ratio", "vol_ratio"]
PATH = ["bar_return", "bar_location", "range_adr", "session_displacement", "coverage", "eff15",
        "eff60", "compression", "location60", "prior_level_dist"]
INDICATORS = [f"native_{name}" for name in project.MOMENTUM]
FEATURES = {
    "time_vol": BASIC, "hazard_price": PRICE, "hazard_path": PRICE + PATH,
    "hazard_indicators": PRICE + PATH + INDICATORS,
    "direct_price": PRICE, "direct_indicators": PRICE + PATH + INDICATORS,
}
MODELS = ("empirical", *FEATURES)
TRANSFER = "ustech_hazard_price"
ABI = ["interval_end", "interval_span"]
LABELS = [f"mask_{d}" for d in DEADLINES]
CASH_FIELDS = ["fill", "upper", "lower", "exit_15", "exit_60", "price_15", "price_60",
               "reason_15", "reason_60", "net_15", "net_60", "stress_15", "stress_60"]


def sha(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(name, value):
    with (ROOT / name).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_parquet(name, frame):
    with (ROOT / name).open("xb") as handle:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), handle, compression="zstd")


def read_parquet(path, **kwargs):
    return pd.read_parquet(path, use_threads=False, **kwargs)


def seal(name, files, **metadata):
    write_json(name, {
        "files": {item: sha(ROOT / item) for item in files},
        **metadata,
        "utc": datetime.now(timezone.utc).isoformat(),
    })


def verify(name):
    bound = read_json(ROOT / name)
    for source, expected in bound["files"].items():
        assert sha(ROOT / source) == expected, (name, source)
    return bound


@lru_cache(maxsize=1)
def wave_manifest():
    manifest = WAVE / "DELIVERY.json"
    assert sha(manifest) == WAVE_HASH
    return read_json(manifest)["files"]


def pinned(name):
    path = WAVE / name
    assert sha(path) == wave_manifest()[name], path
    return path


@lru_cache(maxsize=2)
def sessions(market):
    return rulers.build(market).query("admitted").sort_values("date_id").reset_index(drop=True)


def fit_mask(frame):
    return (frame.year < 2017) & (frame.date_id < FIT_END)


def gate_mask(frame):
    return (frame.year == 2017) & (frame.date_id < GATE_END)


def read_features(market, frame, scope, stats=None):
    name = f"FEATURES_{market}_{frame}.parquet"
    base_cols = list(dict.fromkeys(
        KEY + ["year", "seen", "adr", "time_frac", "left_min", "spread_bps", "cost_bps",
               "vol15", "vol60", "return15", "return60"] + [x for x in PATH if x != "prior_level_dist"]
    ))
    extra_cols = KEY + ["decision_mid", "origin_offset", "sep_bps", "span_bps", "since_open_complete",
                        "prior_level_dist"]
    if scope == "prior":
        query = [("year", "<=", 2017), ("date_id", "<", GATE_END)]
    else:
        query = [("year", ">=", 2018), ("year", "<", 2022)]
    base = read_parquet(wave.bound(wave.EARLY, name), columns=base_cols, filters=query)
    extra = read_parquet(pinned(name), columns=extra_cols, filters=query)
    np.testing.assert_array_equal(base[KEY].to_numpy(), extra[KEY].to_numpy())
    frame_values = pd.concat([base, extra.drop(columns=KEY)], axis=1)
    days = sessions(market).set_index("date_id")
    opened = frame_values.date_id.map(days.open_minute).astype("int64")
    flatten = frame_values.date_id.map(days.flatten_minute).astype("int64")
    frame_values["decision"] = opened + frame_values.t
    frame_values["left_min"] = (flatten - frame_values.decision).astype("int16")
    frame_values = frame_values.loc[frame_values.left_min.ge(60)].reset_index(drop=True)
    assert frame_values.year.max() < 2022 and not frame_values.duplicated(KEY).any()
    frame_values["issued"] = frame_values.seen & frame_values.adr.gt(0)
    frame_values["offset"] = frame_values.t.mod(15).astype("int8")
    arc, matched = project.lookup(
        market, frame, frame_values.decision.to_numpy(), frame_values.side.to_numpy(), project.MOMENTUM
    )
    frame_values[INDICATORS] = arc.to_numpy()
    frame_values["native_match"] = matched
    fit = frame_values[fit_mask(frame_values) & frame_values.offset.eq(0)]
    if stats is None:
        stats = wave_fit.slot_maps(fit)
    frame_values = wave_fit.derived(frame_values, stats)
    assert not (frame_values.issued & ~frame_values.horizon.eq(59)).any()
    return frame_values, stats


@njit
def settle_minutes(quote, decision_t, side, decision_mid, adr, rate, fee, stress, economic, deadlines):
    out = np.zeros((len(decision_t), len(deadlines)), dtype=np.uint8)
    book = np.full((len(decision_t), 13), np.nan)
    for i in range(len(decision_t)):
        t, sd = decision_t[i], side[i]
        liq = quote[0 if sd == 1 else 1]
        start = t + 1
        if not np.isfinite(liq[start, 0]):
            continue
        paid = liq[start, 6]
        width = np.log1p(.20 * adr[i] / decision_mid[i])
        upper = paid * np.exp(sd * width)
        lower = paid * np.exp(-sd * width)
        for j in range(len(deadlines)):
            out[i, j] = first_mask(liq, start, t + deadlines[j], upper, lower)
        if not economic[i]:
            continue
        book[i, 0] = sd * paid
        book[i, 1] = sd * upper
        book[i, 2] = sd * lower
        for j in range(2):
            expiry = 15 if j == 0 else 60
            price, release, reason = monitored(liq, start, t + expiry, upper, lower)
            book[i, 3 + j] = release
            book[i, 5 + j] = sd * price
            book[i, 7 + j] = reason
            book[i, 9 + j] = cash(paid, price, sd, rate, fee)
            book[i, 11 + j] = cash(paid + stress, price - stress, sd, rate, fee)
    return out, book


def economic_mask(frame):
    slots = (frame.t.to_numpy(int) - 30) // 60
    selected = ((frame.date_id.to_numpy(np.uint64) * np.uint64(0x9E3779B185EBCA87))
                ^ (slots.astype(np.uint64) * np.uint64(0xD1B54A32D192ED03)))
    selected ^= selected >> np.uint64(31)
    sign = np.where(selected & np.uint64(1), 1, -1)
    return frame.t.mod(60).eq(30).to_numpy() & (frame.side.to_numpy() == sign)


def quote_targets(market, features, phase):
    assert phase in ("prior", "forward")
    if phase == "forward":
        verify("FORECAST_LOCK.json")
        assert features.year.between(2018, 2021).all()
    else:
        assert features.year.le(2017).all()
    tape = wave.source.Tape(market)
    inc, _, rate, fee = wave.source.numbers(market)
    stress = inc if market in wave.source.FX else .125
    scheduled = sessions(market).set_index("date_id")
    masks = np.zeros((len(features), len(DEADLINES)), dtype=np.uint8)
    cash_rows = []
    econ = economic_mask(features)
    traces = []
    for day, group in features.groupby("date_id", sort=False):
        date = scheduled.loc[day]
        bars, executable = wave.source.market_day(tape, date.open_minute, date.close_minute)
        idx = group.index.to_numpy()
        live = group.issued.to_numpy().copy()
        chosen = group.iloc[np.flatnonzero(live)]
        positions = idx[live]
        if len(chosen):
            np.testing.assert_allclose(chosen.adr, date.adr, atol=1e-10, rtol=0)
            t = chosen.t.to_numpy(int)
            audited_mid = .5 * (bars[t - 1, 3] + bars[t - 1, 7])
            np.testing.assert_allclose(audited_mid, chosen.decision_mid, atol=1e-10)
            mask, payoff = settle_minutes(
                executable, t, chosen.side.to_numpy(int), audited_mid, chosen.adr.to_numpy(),
                rate, fee, stress, econ[positions], np.asarray(DEADLINES, dtype=np.int64),
            )
            masks[positions] = mask
            selected = positions[econ[positions]]
            if len(selected):
                payout = pd.DataFrame(payoff[econ[positions]], columns=CASH_FIELDS, index=selected)
                cash_rows.append(payout)
            if phase == "forward" and len(traces) < 2:
                tracing = np.flatnonzero(econ[positions] & np.isfinite(payoff[:, 0]))
                if len(tracing):
                    j = int(tracing[0])
                    row = chosen.iloc[j]
                    d = int(t[j])
                    native = project.tape(market, 5)
                    ai = int(np.searchsorted(native[0], row.decision))
                    if row.native_match:
                        assert native[0][ai] == row.decision
                    sd = int(row.side)
                    exp = executable[0 if sd == 1 else 1]
                    offset = sd * 1e4 * np.log(
                        (sd * exp[d - 1, 1]) / (sd * -executable[1 if sd == 1 else 0, d - 1, 1])
                    )
                    np.testing.assert_allclose(offset, row.origin_offset, atol=1e-10)
                    traces.append({
                        "session": date.session, "side": sd, "decision_utc_minute": int(row.decision),
                        "last_completed_minute": int(row.decision - 1), "fill_utc_minute": int(row.decision + 1),
                        "last_completed_bid_ask_close": bars[d - 1, [3, 7]].tolist(),
                        "raw_fill_bid_ask_open": bars[d + 1, [0, 4]].tolist(),
                        "decision_mid": float(row.decision_mid), "lagged_adr14": float(row.adr),
                        "upper_lower_price_levels_favorable_then_adverse": payoff[j, 1:3].tolist(),
                        "ex_ante_liquidation_offset_bps": float(offset),
                        "indicator_archive_row": ai if row.native_match else None,
                        "native_indicator_values": {
                            name: float(row[name]) if np.isfinite(row[name]) else None for name in INDICATORS
                        },
                        "deadline_masks": mask[j].tolist(),
                        "numeric_replay": {
                            name: float(x) if np.isfinite(x) else None
                            for name, x in zip(CASH_FIELDS, payoff[j], strict=True)
                        },
                    })
    labels = features[KEY].copy()
    labels[LABELS] = masks
    book = features.loc[econ, KEY + ["year", "decision", "issued", "sigma", "vol15", "vol60"]].copy()
    if cash_rows:
        book = book.join(pd.concat(cash_rows, verify_integrity=True))
    else:
        book[CASH_FIELDS] = np.nan
    return labels, book, tape.receipt, traces


def classes(mask):
    enc = np.full(np.shape(mask), -1, dtype="int8")
    for bit, code in ((1, 0), (2, 1), (4, 2)):
        enc[mask == bit] = code
    return enc


def as_risk_set(features, mask):
    issued = features.issued.to_numpy().copy()
    chunks = []
    for j, age in enumerate(DEADLINES):
        label = classes(mask[:, j])
        known = issued & (label >= 0)
        chunk = features.loc[known].assign(interval_end=age, interval_span=SPAN[j], target=label[known])
        chunks.append(chunk)
        issued &= label == 2
    return pd.concat(chunks, ignore_index=True)


def hgb(frame, label, columns, counts, name):
    label = np.asarray(label)
    known = label >= 0
    x, y = frame.loc[known], label[known]
    assert np.array_equal(np.unique(y), [0, 1, 2]), name
    opt = dict(wave.OPT)
    estimator = HistGradientBoostingClassifier(**opt).fit(x[columns], y, sample_weight=wave.weights(x.date_id))
    counts[name] = {"known": int(len(x)), "class_counts": np.bincount(y, minlength=3).tolist(),
                    "sessions": int(x.date_id.nunique()), "iterations": int(estimator.n_iter_)}
    return estimator


def logistic(risk, counts):
    x = risk[BASIC + ABI].to_numpy(float)
    med = np.nan_to_num(np.nanmedian(x, axis=0))
    x = np.where(np.isfinite(x), x, med)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression(C=.25, max_iter=350, solver="lbfgs").fit(
            (x - mu) / sd, risk.target, sample_weight=wave.weights(risk.date_id),
        )
    counts["time_vol"] = {
        "known": int(len(x)), "class_counts": np.bincount(risk.target, minlength=3).tolist(),
        "sessions": int(risk.date_id.nunique()), "iterations": int(model.n_iter_[0]),
        "convergence_warning": any(issubclass(n.category, ConvergenceWarning) for n in notices),
    }
    return model, med, mu, sd


def cells(frame, quantiles):
    tercile = (frame.time_frac.to_numpy() * 3).astype(int).clip(0, 2)
    return 4 * tercile + np.searchsorted(quantiles, frame.vol_ratio.to_numpy())


def empirical(risk, features):
    training = features[features.issued]
    quantiles = np.quantile(training.vol_ratio, [.25, .50, .75])
    group = cells(risk, quantiles)
    probabilities = []
    for end in DEADLINES:
        rows = risk.interval_end.eq(end).to_numpy()
        target = risk.target.to_numpy()[rows]
        total = np.bincount(target, minlength=3)
        prior = (total + 1) / (total.sum() + 3)
        n = np.bincount(group[rows] * 3 + target, minlength=36).reshape((12, 3))
        probabilities.append((n + 40 * prior) / (n.sum(axis=1, keepdims=True) + 40))
    return quantiles, np.stack(probabilities, axis=0)


def fit_models(features, labels, stats):
    index = fit_mask(features) & features.offset.eq(0) & features.issued
    tr = features.loc[index]
    masks = labels.loc[index, LABELS].to_numpy()
    risk = as_risk_set(tr, masks)
    counts = {}
    models = {name: hgb(risk, risk.target, FEATURES[name] + ABI, counts, name)
              for name in ("hazard_price", "hazard_path", "hazard_indicators")}
    models["time_vol"] = logistic(risk, counts)
    models["empirical"] = empirical(risk, tr)
    for name in ("direct_price", "direct_indicators"):
        models[name] = [
            hgb(tr, classes(masks[:, j]), FEATURES[name], counts, f"{name}_{d}")
            for j, d in enumerate(DEADLINES)
        ]
    quiet = tr.vol60.fillna(tr.vol15).dropna().quantile(1 / 3)
    assert np.isfinite(quiet)
    return {"models": models, "stats": stats, "quiet_vol": float(quiet)}, counts


def predict(name, model, frame):
    n = len(frame)
    if name.startswith("direct"):
        return np.stack([head.predict_proba(frame[FEATURES[name]]) for head in model], axis=1)
    survival = np.ones(n)
    cumulative = np.zeros((n, 2))
    predictions = []
    if name == "empirical":
        quantiles, table = model
        group = cells(frame, quantiles)
    for j, d in enumerate(DEADLINES):
        if name == "empirical":
            interval = table[j, group]
        else:
            x = frame[FEATURES[name]].assign(interval_end=d, interval_span=SPAN[j])
            if name == "time_vol":
                head, med, mu, sd = model
                values = x.to_numpy()
                interval = head.predict_proba((np.where(np.isfinite(values), values, med) - mu) / sd)
            else:
                interval = model.predict_proba(x)
        cumulative += survival[:, None] * interval[:, :2]
        survival *= interval[:, 2]
        predictions.append(np.column_stack((cumulative, survival)))
    return np.stack(predictions, axis=1)


def probability_columns(name):
    return [f"{name}_{d}_{cause}" for d in DEADLINES for cause in range(3)]


def scores_for(frame, bundle, extra=None):
    issued = frame[frame.issued]
    model_cols = {}
    for name, model in bundle["models"].items():
        p = predict(name, model, issued).astype("float32")
        assert np.all(np.isfinite(p)) and np.max(np.abs(p.sum(axis=2) - 1)) <= 2e-7
        for col, vals in zip(probability_columns(name), p.reshape(len(issued), -1).T, strict=True):
            model_cols[col] = vals
    if extra is not None:
        aligned = wave_fit.derived(issued, extra["stats"])
        p = predict("hazard_price", extra["models"]["hazard_price"], aligned).astype("float32")
        for col, vals in zip(probability_columns(TRANSFER), p.reshape(len(issued), -1).T, strict=True):
            model_cols[col] = vals
    meta = frame[KEY + ["year", "decision", "offset", "seen", "issued", "native_match"]].copy()
    meta["scale_available"] = frame.adr.gt(0)
    return meta.join(pd.DataFrame(model_cols, index=issued.index))


def wait_score(probabilities, model):
    end_fav, end_adv = probabilities[f"{model}_60_0"], probabilities[f"{model}_60_1"]
    early_fav, early_adv = probabilities[f"{model}_15_0"], probabilities[f"{model}_15_1"]
    return ((end_fav - early_fav) - (end_adv - early_adv)) / probabilities[f"{model}_15_2"].clip(lower=1e-8)


def cut_choices(calls, book, day_count):
    rehearsal = book.merge(calls, on=KEY, validate="one_to_one", suffixes=("", "_call"))
    rows = []
    names = ("hazard_indicators", "time_vol")
    for name in names:
        scores = wait_score(rehearsal, name)
        assert scores.notna().equals(rehearsal.issued)
        for q in (.25, .50, .75):
            threshold = float(scores.quantile(q))
            short = scores.lt(threshold) & rehearsal.issued
            known = short & rehearsal.net_15.notna() & rehearsal.net_60.notna()
            same = rehearsal.reason_60.eq(1) & rehearsal.exit_60.le(rehearsal.t + 15)
            unknown = short & ~known & ~same
            delta = (rehearsal.loc[known, "net_15"] - rehearsal.loc[known, "net_60"]).sum()
            rows.append({"model": name, "quantile": q, "cutoff": threshold, "short_issued": int(short.sum()),
                         "known_settled_pairs": int(known.sum()), "unknown_differences": int(unknown.sum()),
                         "known_gain_per_session": float(delta / day_count)})
    choices = {}
    for name in names:
        options = [row for row in rows if row["model"] == name]
        choices[name] = max(options, key=lambda row: (row["known_gain_per_session"], -row["quantile"]))
    return {"rehearsal_sessions": day_count, "candidates": rows, "selected": choices}


def duplicate_audit(five, fifteen, day, bundle):
    cols = PRICE + PATH + INDICATORS
    f5 = five[five.offset.eq(0)]
    all_clocks = f5[KEY + ["year", "issued", "seen", "decision"]].merge(
        fifteen[KEY + ["issued", "seen", "decision"]], on=KEY, validate="one_to_one",
        suffixes=("_five", "_fifteen"),
    )
    assert len(all_clocks) == len(f5) == len(fifteen)
    assert all_clocks.decision_five.equals(all_clocks.decision_fifteen)
    shared = f5.loc[f5.issued, KEY + ["year"] + cols].merge(
        fifteen.loc[fifteen.issued, KEY + cols], on=KEY, validate="one_to_one", suffixes=("_five", "_fifteen")
    )
    views = {"_"+label: shared[[x + "_" + label for x in cols]].set_axis(cols, axis=1)
             for label in ("five", "fifteen")}
    changes = {}
    for name in ("hazard_price", "hazard_indicators"):
        p = predict(name, bundle["models"][name], views["_five"])
        q = predict(name, bundle["models"][name], views["_fifteen"])
        changes[name] = np.max(np.abs(p - q), axis=(1, 2))
    out = []
    for year, pair in all_clocks.groupby("year"):
        paired = shared.year.eq(year).to_numpy()
        on = pair.issued_five & pair.issued_fifteen
        out.append({
            "market": day, "year": int(year), "shared_side_views": len(pair),
            "both_issued": int(on.sum()), "five_only": int((pair.issued_five & ~pair.issued_fifteen).sum()),
            "fifteen_only": int((~pair.issued_five & pair.issued_fifteen).sum()),
            "native_bar_return_differs": int((paired & ~np.isclose(
                shared.bar_return_five, shared.bar_return_fifteen, rtol=0, atol=1e-12, equal_nan=True)).sum()),
            **{f"{m}_differ": int((paired & (v > 1e-8)).sum()) for m, v in changes.items()},
            **{f"{m}_max_abs_delta": float(v[paired].max()) if paired.any() else None for m, v in changes.items()},
        })
    return out


def register():
    assert sha(ROOT / "PROTOCOL.md") == PROTOCOL_HASH
    bound_files = ["PROTOCOL.md", "run.py", "score.py", "../BRIEF.md", "../SOURCE_MAP.md",
                   "../project_features.py", "../../market_math_wave1_20261129/DELIVERY.json"]
    indicator_card = WAVE.parents[2] / "fxi-track-c-feature-handoff-20261129" / "INDICATOR_SOURCES.md"
    assert sha(indicator_card) == "3175508680b8b5d6ffad0dbf4d8069152198b4ace1db403e1d3f9f7be6ec941b"
    seal("REGISTRATION.json", bound_files, reserve_start="2022-01-01", new_forward_labels_joined=0,
         models=FEATURES, interval_features=ABI, indicator_card_sha256=sha(indicator_card), deadlines=DEADLINES,
         wave_manifest= WAVE_HASH, market_threads=1, archive_feature_manifest=project.ARCHIVE_PIN)


def fit():
    verify("REGISTRATION.json")
    files = []
    training = {}
    for market in MARKETS:
        features, stats = read_features(market, 5, "prior")
        labels, book, receipt, _ = quote_targets(market, features, "prior")
        count = sessions(market).pipe(lambda d: d[gate_mask(d)]).shape[0]
        bundle, counts = fit_models(features, labels, stats)
        gate_features = features[gate_mask(features)]
        calls = scores_for(gate_features, bundle)
        gate_book = book[gate_mask(book)]
        choices = cut_choices(calls, gate_book, count)
        model_file = f"MODELS_{market}.joblib"
        with (ROOT / model_file).open("xb") as handle:
            joblib.dump(bundle, handle, compress=2)
        for name, frame in (
            (f"GATE_CALLS_{market}.parquet", calls),
            (f"GATE_LABELS_{market}.parquet", labels.loc[gate_features.index]),
            (f"GATE_BOOK_{market}.parquet", gate_book),
        ):
            write_parquet(name, frame)
            files.append(name)
        files.append(model_file)
        training[market] = {"heads": counts, "choices": choices, "safe_source": receipt,
                            "fit_days": int(features.loc[fit_mask(features), "date_id"].nunique()),
                            "fit_last_day": str(pd.to_datetime(features.loc[fit_mask(features), "date_id"].max(), unit="D").date()),
                            "indicator_archive_seal": project.tape(market, 5)[3]}
        print("fitted", market, int(fit_mask(features).sum()), "candidate side views", flush=True)
    write_json("TRAINING.json", training)
    seal("FIT_LOCK.json", ["REGISTRATION.json", "TRAINING.json", *files],
         earlier_cutoffs_sealed=True, forward_labels_joined=0)


def issue():
    verify("FIT_LOCK.json")
    donor = joblib.load(ROOT / "MODELS_USTech.joblib")
    files = []
    duplicates = []
    for market in MARKETS:
        bundle = joblib.load(ROOT / f"MODELS_{market}.joblib")
        f5, _ = read_features(market, 5, "forward", bundle["stats"])
        f15, _ = read_features(market, 15, "forward", bundle["stats"])
        duplicates.extend(duplicate_audit(f5, f15, market, bundle))
        calls = scores_for(f5, bundle, donor if market == "EURUSD" else None)
        name = f"CALLS_{market}.parquet"
        write_parquet(name, calls)
        files.append(name)
        print("issued", market, len(calls), int(calls.issued.sum()), flush=True)
    pd.DataFrame(duplicates).to_csv(ROOT / "DUPLICATE_CLOCKS.csv", index=False, mode="x")
    seal("FORECAST_LOCK.json", ["FIT_LOCK.json", "DUPLICATE_CLOCKS.csv", *files],
         forward_labels_joined=0, maturity_year_max=2021)


def forward():
    verify("FORECAST_LOCK.json")
    coverage, files = {}, []
    for market in MARKETS:
        bundle = joblib.load(ROOT / f"MODELS_{market}.joblib")
        features, _ = read_features(market, 5, "forward", bundle["stats"])
        labels, book, receipt, traces = quote_targets(market, features, "forward")
        prior_labels = read_parquet(
            pinned(f"FORWARD_{market}_5.parquet"), columns=KEY + ["eq15", "eq30", "eqmask"],
        )
        merged = labels[labels.mask_60.gt(0)].merge(prior_labels, on=KEY, validate="one_to_one")
        assert len(merged) == int(labels.mask_60.gt(0).sum())
        for d, old in ((15, "eq15"), (30, "eq30"), (60, "eqmask")):
            np.testing.assert_array_equal(merged[f"mask_{d}"].to_numpy(), merged[old].to_numpy())
        coverage[market] = {"safe_source": receipt, "tracers": traces,
                            "matched_archive_label_rows_per_deadline": len(merged),
                            "indicator_archive_seal": project.tape(market, 5)[3],
                            "indicator_archive_15m_seal": project.tape(market, 15)[3]}
        for name, frame in (
            (f"LABELS_{market}.parquet", labels),
            (f"BOOK_{market}.parquet", book),
        ):
            write_parquet(name, frame)
            files.append(name)
        print("replayed", market, len(labels), "side views and", len(book), "economic opportunities", flush=True)
    write_json("SOURCE_TRACE.json", coverage)
    seal("LABEL_LOCK.json", ["FORECAST_LOCK.json", "SOURCE_TRACE.json", *files],
         reserve_decoded=False, evaluation_through="2021-12-20")


if __name__ == "__main__":
    stages = {"register": register, "fit": fit, "issue": issue, "forward": forward}
    stages[sys.argv[1]]()
