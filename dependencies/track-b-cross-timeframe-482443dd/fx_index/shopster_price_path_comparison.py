"""Matched development-only comparison of the close-only Shopster additions."""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .entry_clock import stable_keys
from .hma_order_control import paired_weeks
from .shopster_absolute_alpha import ESTIMATORS, NUMERIC_WIDTH, SCORED_YEARS, _load_frame, _ms, fold_masks
from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _digest
from .shopster_entry_compare import _code_head
from .shopster_pooling_data import training_weights
from .shopster_pooling_study import threshold
from .shopster_price_path_intake import BASELINE, POOL
from .shopster_tick_pilot import _json


FAMILIES = ("EN_A", "HGB_A")
MENUS = {"control": (), "vr": (0,), "effective": (1,), "both": (0, 1)}
NEW = ("vr_63_k5", "effective_bars_20")


def _additions(root, rows, inputs, frame):
    combined, hashes = {}, {}
    for pair in SYMBOLS:
        folder = root / pair
        receipt = folder / "RUN.json"
        result = json.loads(receipt.read_bytes())
        source = result["frames"][str(frame)]
        if result["pair"] != pair or source["source"]["baseline_features_sha256"] != inputs[pair]["feature_sha256"]:
            raise ValueError("Local close features differ from the registered input menu")
        file = folder / f"{frame}m.parquet"
        digest = _digest(file)
        if digest != source["feature_sha256"]:
            raise ValueError("An added feature sidecar changed")
        t = pq.read_table(file, columns=["parent", "decision", "available", *NEW], use_threads=False)
        for row in t.to_pylist():
            key = pair, row["parent"]
            if key in combined:
                raise ValueError("Duplicate added feature row")
            combined[key] = row
        hashes[pair] = {"sha256": digest, "receipt_sha256": _digest(receipt)}
    extended = []
    for item in rows:
        add = combined.pop((item["market"], item["parent"]))
        if any(add[k] != item[k] for k in ("decision", "available")):
            raise ValueError("The feature rows differ in availability")
        extended.append([add[name] for name in NEW])
    if combined:
        raise ValueError("New feature table has unmatched rows")
    return np.array(extended, dtype=float), hashes


def _rank_half(values, ties):
    selected = np.zeros(len(values), bool)
    chosen = np.lexsort((ties, -values))[:len(values) // 2]
    selected[chosen] = True
    return selected


def _metrics(clock, targets, baseline, decision):
    known = np.isfinite(targets)
    choose, stay = known & decision, known & baseline
    difference = decision != baseline
    unknown_swaps = int((difference & ~known).sum())
    known_effect = ~difference | known
    left = np.where(known, targets * decision, 0.)
    right = np.where(known, targets * baseline, 0.)
    interval = paired_weeks(clock[known_effect], left[known_effect], right[known_effect])
    return {"eligible": len(clock), "selected": int(decision.sum()), "priced_selected": int(choose.sum()),
            "baseline_priced_selected": int(stay.sum()), "unknown_swaps": unknown_swaps,
            "net_r_per_priced_selection": float(targets[choose].mean()) if choose.any() else None,
            "control_net_r_per_priced_selection": float(targets[stay].mean()) if stay.any() else None,
            "paired_net_r_per_known_opportunity": interval.get("mean_difference_bps"),
            "weekly_interval_net_r": interval.get("clustered_week_interval_95_bps")}


def _prepare(rows, extra):
    existing = np.array([row["features"] for row in rows], dtype=float)
    numeric = existing[:, :NUMERIC_WIDTH]
    one_hot = np.column_stack((existing[:, NUMERIC_WIDTH:], np.isfinite(extra)))
    market = np.asarray([row["market_index"] for row in rows], dtype=int)
    decision = np.asarray([_ms(row["decision"]) for row in rows], dtype=np.int64)
    mature = np.asarray([_ms(row["mature_at"]) if row["mature_at"] else -1 for row in rows], dtype=np.int64)
    targets = np.asarray([row["native_net_r"] for row in rows], dtype=float)
    # One key per parent even when long and short decisions share a minute.
    keys = stable_keys(np.arange(len(rows), dtype=np.int64))
    return numeric, one_hot, market, decision, mature, targets, keys


def _fit_frame(rows, extra, *, menus=MENUS):
    numeric, one_hot, market, decision, mature, targets, keys = _prepare(rows, extra)
    common = np.isfinite(extra).all(axis=1)
    complete = {k: {name: np.full(len(rows), np.nan) for name in menus} for k in FAMILIES}
    selected = {k: {name: {kind: np.zeros(len(rows), bool) for kind in ("causal", "equal_all", "equal_common")}
                    for name in menus} for k in FAMILIES}
    consumed, mean_score = np.zeros(len(rows), bool), np.full(len(rows), np.nan)
    meta = {}
    for row in rows:
        row["_decision_dt"] = datetime.fromisoformat(row["decision"])
        row["_activation_dt"] = datetime.fromisoformat(row["activation"])
        row["_mature_dt"] = datetime.fromisoformat(row["mature_at"]) if row["mature_at"] else None
    for year in SCORED_YEARS:
        train, calibration, matured_calibration, score = fold_masks(rows, year)
        idx = np.flatnonzero(train)
        weights = training_weights(idx, market, decision, mature)
        consume = np.flatnonzero(calibration | score)
        local = np.flatnonzero(train | calibration | score)
        local_positions = np.searchsorted(local, consume)
        active_train = train[local]
        medians = np.nanmedian(extra[train], axis=0)
        if not np.isfinite(medians).all():
            raise ValueError("A study feature has no observed values in the fitted fold")
        substituted = np.where(np.isfinite(extra), extra, medians)
        meta[str(year)] = {"train": len(idx), "calibrate": int(calibration.sum()),
                           "matured_calibration": int(matured_calibration.sum()),
                           "score": int(score.sum()), "train_medians": medians.tolist(), "arms": {}}
        consumed |= score
        mean_score[score] = np.average(targets[train], weights=weights)
        for family in FAMILIES:
            for arm, columns in menus.items():
                x = np.column_stack((numeric, substituted[:, columns]))
                values, fit = ESTIMATORS[family](x[local], one_hot[local], active_train, targets[local], weights)
                if values is None or not np.isfinite(values).all():
                    raise ValueError(f"The original local estimator failed to fit {family}/{arm}/{year}")
                forecast = np.full(len(rows), np.nan)
                forecast[consume] = values[local_positions]
                complete[family][arm][score] = forecast[score]
                meta[str(year)]["arms"][f"{family}/{arm}"] = fit
                flags = selected[family][arm]
                for market_id in np.unique(market):
                    cal = (market == market_id) & calibration
                    test = (market == market_id) & score
                    same = test & common
                    flags["causal"][test], _ = threshold(forecast[cal], keys[cal], forecast[test], keys[test])
                    flags["equal_all"][test] = _rank_half(forecast[test], keys[test])
                    flags["equal_common"][same] = _rank_half(forecast[same], keys[same])
        print(year, int(score.sum()), "matched forward rows", flush=True)
    records = {}
    for family in FAMILIES:
        records[family] = {}
        for arm in menus:
            record = {}
            for kind in ("causal", "equal_all", "equal_common"):
                common_support = common if kind == "equal_common" else np.ones(len(rows), bool)
                group = consumed & common_support
                record[kind] = {}
                for member, inside in {"ALL": group, **{name: group & (market == i) for i, name in enumerate(SYMBOLS)}}.items():
                    all_flags = selected[family]
                    record[kind][member] = _metrics(decision[inside] // 60_000, targets[inside],
                                                    all_flags["control"][kind][inside], all_flags[arm][kind][inside])
            records[family][arm] = record
    forecasts = {key: [row[key] for row, take in zip(rows, consumed, strict=True) if take]
                 for key in ("market", "parent", "decision", "mature_at", "native_net_r")}
    forecasts["train_mean"] = mean_score[consumed]
    forecasts["common_feature_support"] = common[consumed]
    for family in FAMILIES:
        for arm in menus:
            base = f"{family}_{arm}"
            forecasts[base] = complete[family][arm][consumed]
            for kind, flags in selected[family][arm].items():
                forecasts[f"{base}_{kind}"] = flags[consumed]
    return records, forecasts, meta


def run(data, inputs, frame, out):
    engine = _code_head()
    rows, source, bindings = _load_frame(data / BASELINE, data / POOL / "features", frame)
    extra, hashes = _additions(inputs, rows, source, frame)
    with threadpool_limits(2):
        report, forecasts, folds = _fit_frame(rows, extra)
    for entry in bindings:
        for name, check in (("development_receipt", "development_sha256"), ("signals", "signals_sha256"),
                            ("feature_receipt", "feature_receipt_sha256"), ("features", "feature_sha256")):
            if _digest(entry[name]) != entry[check]:
                raise ValueError("A frozen source changed during fitting")
    if _code_head() != engine:
        raise ValueError("The fit code changed")
    out.mkdir(parents=True, exist_ok=False)
    file = out / "forecasts.parquet"
    with file.open("xb") as stream:
        pq.write_table(pa.table(forecasts), stream, compression="zstd")
    _json(out / "RUN.json", {"head": engine, "frame": frame, "engine": "shopster_close_path_entry_ablation_v1",
                            "target": "native base net R on the sealed independent opportunity",
                            "scope": "development entry ranking; no cash book, NAV, held policy or model adoption",
                            "years": SCORED_YEARS, "inputs": source, "additions": hashes,
                            "folds": folds, "forecast_sha256": _digest(file), "models": report})


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--data", type=Path, required=True)
    args.add_argument("--inputs", type=Path, required=True)
    args.add_argument("--frame", type=int, choices=SIGNAL_FRAMES, required=True)
    args.add_argument("--out", type=Path, required=True)
    options = args.parse_args()
    run(options.data, options.inputs, options.frame, options.out)
