"""Evaluate the three previously unported stock path measures on local Shopster entries."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from threadpoolctl import threadpool_limits

from . import cfd_quotes
from .entry_clock import year_minute
from .hma_feature_math import paths
from .hma_native_feature_study import _daily_asof, _daily_inputs
from .shopster_absolute_alpha import _load_frame
from .shopster_development import BEGIN, MINUTE_MS, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _binding, _digest
from .shopster_drive_minutes import _archive
from .shopster_entry_compare import _code_head
from .shopster_geometry import candles, minute
from .shopster_market_tapes import load_market_quotes
from .shopster_nq_development import tape_boundaries
from .shopster_pooling_features import COLUMNS
from .shopster_price_path_comparison import _fit_frame
from .shopster_price_path_intake import BASELINE, POOL, _inputs
from .shopster_tick_pilot import _json


NAMES = ("log_sd_20_control", "d2_ema174_local", "opening_gap_energy_20", "path_location_20_20")
MENUS = {"control": (0,), "d2": (0, 1), "gap_energy": (0, 2), "path_location": (0, 3), "all_three": (0, 1, 2, 3)}


@njit
def _ema174(close, adjacent):
    values = np.full(len(close), np.nan)
    alpha = 2. / 175
    ordinal, level = 0, 0.
    for i in range(len(close)):
        if adjacent[i]:
            ordinal += 1
            level = alpha * close[i] + (1. - alpha) * level
        else:
            ordinal, level = 1, close[i]
        if ordinal >= 174:
            values[i] = level
    return values


def _span_values(grid):
    close = grid.close
    adjacent = np.r_[False, (np.diff(grid.block) == 0) & (np.diff(grid.starts) == grid.frame)]
    vol = paths(close, adjacent)
    ema = _ema174(close, adjacent)
    unit = vol[:, 0] * np.sqrt(20.)
    d2 = np.divide(np.log(close / ema), unit, out=np.full(len(close), np.nan), where=unit > 0.) - unit / 2.
    before = np.r_[close[0], close[:-1]]
    tr = np.where(adjacent, np.maximum(grid.high - grid.low,
                                    np.maximum(abs(grid.high - before), abs(grid.low - before))), grid.high - grid.low)
    return vol, ema, d2, tr


def extract(data, pair, out):
    code = _code_head()
    path = data / POOL / "INTEGRATION.json"
    pool, pool_sha = json.loads(path.read_bytes()), _digest(path)
    archive = _archive(data, pair)
    bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
    binding = bind(pair, archive)
    quotes, _ = load_market_quotes(pair, archive, BEGIN, VALIDATION)
    block = tape_boundaries(quotes)
    source = SimpleNamespace(pair=pair, clock=quotes["minute_ms"] // MINUTE_MS, prices=quotes, boundaries=block[1:])
    daily = _daily_inputs(SimpleNamespace(minutes=source))
    out.mkdir(parents=True, exist_ok=False)
    cells = {}
    offset = COLUMNS.index("ema174_distance")
    for frame in SIGNAL_FRAMES:
        grid = candles(source, frame)
        vol, ema, d2, tr = _span_values(grid)
        groups, expected, custody = _inputs(data, pair, frame, pool, binding)
        rows, ema_checks = [], 0
        for stamp, batch in groups.items():
            for parent, signal in batch:
                saved = expected.pop(parent["parent"])
                clock = minute(signal["decision"])
                slot = grid.index(clock - frame)
                if (saved["available"] != signal["decision"] or saved["decision"] != signal["decision"]
                        or grid.close[slot] != signal["decision_bid"] or quotes["minute_ms"][block[grid.block[slot]]] != stamp
                        or clock >= year_minute(2022)):
                    raise ValueError("The extra inputs must match the original decision and Bid segment")
                recorded = saved["features"][offset]
                if recorded is not None:
                    scale = tr[slot - 19:slot + 1].mean()
                    rebuilt = signal["side"] * (grid.close[slot] - ema[slot]) / scale
                    if not np.isclose(recorded, rebuilt, rtol=1e-8, atol=1e-10):
                        raise ValueError("The same-segment EMA174 does not reproduce the saved original feature")
                    ema_checks += 1
                rows.append((parent["parent"], saved["decision"], clock, vol[slot, 0], d2[slot], vol[slot, 3]))
        if expected:
            raise ValueError("A sealed Shopster decision did not match")
        keys, decisions, clock, sigma, distance, location = zip(*rows, strict=True)
        gap, _ = _daily_asof(np.asarray(clock), daily)
        new = np.column_stack((sigma, distance, gap, location))
        name = out / f"{frame}m.parquet"
        with name.open("xb") as file:
            pq.write_table(pa.table({"parent": keys, "decision": decisions,
                                     **{k: pa.array(new[:, i], mask=~np.isfinite(new[:, i]))
                                        for i, k in enumerate(NAMES)}}), file, compression="zstd")
        cells[str(frame)] = {"sha256": _digest(name), "source": custody, "rows": len(rows), "ema_checks": ema_checks,
                             "available": dict(zip(NAMES, map(int, np.isfinite(new).sum(axis=0)), strict=True))}
        print(pair, frame, cells[str(frame)]["available"], flush=True)
    if _digest(path) != pool_sha or _code_head() != code or bind(pair, archive) != binding:
        raise ValueError("The approved development source changed")
    _json(out / "RUN.json", {"head": code, "pair": pair, "pool_receipt_sha256": pool_sha,
                            "quote_basis": "completed Bid in the original segment", "cells": cells})


def compare(data, sources, frame, out):
    code = _code_head()
    rows, inputs, bindings = _load_frame(data / BASELINE, data / POOL / "features", frame)
    records = {}
    for pair in SYMBOLS:
        root = sources / pair
        source = json.loads((root / "RUN.json").read_bytes())["cells"][str(frame)]
        file = root / f"{frame}m.parquet"
        if _digest(file) != source["sha256"] or source["source"]["baseline_features_sha256"] != inputs[pair]["feature_sha256"]:
            raise ValueError("A completion sidecar differs from its original opportunity receipt")
        for row in pq.read_table(file).to_pylist():
            key = pair, row["parent"]
            if key in records:
                raise ValueError("A parent appeared twice")
            records[key] = row
    additional = []
    for row in rows:
        merged = records.pop((row["market"], row["parent"]))
        if row["decision"] != merged["decision"]:
            raise ValueError("The feature and label decision clocks differ")
        additional.append([merged[k] for k in NAMES])
    if records:
        raise ValueError("A feature row has no original target")
    with threadpool_limits(2):
        results, flags, folds = _fit_frame(rows, np.asarray(additional, dtype=float), menus=MENUS)
    for binding in bindings:
        for name, digest in (("signals", "signals_sha256"), ("features", "feature_sha256"),
                             ("development_receipt", "development_sha256"),
                             ("feature_receipt", "feature_receipt_sha256")):
            if _digest(binding[name]) != binding[digest]:
                raise ValueError("An original label or feature source changed")
    if _code_head() != code:
        raise ValueError("Comparison code changed")
    out.mkdir(parents=True, exist_ok=False)
    trace = out / "forecasts.parquet"
    with trace.open("xb") as file:
        pq.write_table(pa.table(flags), file, compression="zstd")
    _json(out / "RUN.json", {"head": code, "frame": frame, "names": NAMES, "menus": MENUS, "folds": folds,
                            "forecast_sha256": _digest(trace), "source": inputs, "results": results,
                            "scope": "local EMA174 hypothesis for d2; price-only support; 2018–2021 matched entries"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("extract", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    commands.choices["extract"].add_argument("--pair", choices=SYMBOLS, required=True)
    commands.choices["compare"].add_argument("--frame", type=int, choices=SIGNAL_FRAMES, required=True)
    commands.choices["compare"].add_argument("--sources", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.data, args.pair, args.out)
    else:
        compare(args.data, args.sources, args.frame, args.out)
