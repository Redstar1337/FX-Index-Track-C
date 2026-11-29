"""Measure Shopster drive and correction legs at the original decision clock."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
import json
from math import isclose
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import cfd_quotes
from .dynamic_sleeves import Minutes, read_minutes
from .shopster_entry_compare import _code_head
from .shopster_development import BEGIN, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _binding, _digest


POLICY = "shopster_quote_geometry_v1"
KEY = ("frame", "episode", "decision")
MEASURES = ("prior_tr20", "drive_prior_tr20", "reaction_prior_tr20", "correction_prior_tr20",
            "approach_efficiency", "reaction_efficiency", "correction_efficiency", "efficiency_advantage",
            "reaction_vs_correction_speed", "response_prior_tr20", "second_macd_weakening", "macd_shelf_recovery")
OUTPUT_SCHEMA = pa.schema([
    ("frame", pa.int16()), ("episode", pa.string()), ("decision", pa.string()), ("p_bar", pa.string()),
    ("p_known_at", pa.string()), ("drive_bars", pa.int16()), ("reaction_bars", pa.int16()),
    ("correction_bars", pa.int16()), ("prior_range_available", pa.bool_()), *[(name, pa.float64()) for name in MEASURES],
])


@dataclass(frozen=True, slots=True)
class Grid:
    """Complete Bid signal candles, with their original minute evidence blocks."""

    frame: int
    starts: np.ndarray
    opening: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    block: np.ndarray

    def index(self, minute: int) -> int:
        index = int(np.searchsorted(self.starts, minute))
        if index == len(self.starts) or self.starts[index] != minute:
            raise ValueError(f"required signal candle is absent on {self.frame}m at {from_minute(minute)}")
        return index


def minute(value: str) -> int:
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != BEGIN.utcoffset() or stamp.second or stamp.microsecond:
        raise ValueError(f"expected a UTC minute clock, got {value}")
    return int(stamp.timestamp() // 60)


def from_minute(value: int) -> str:
    return datetime.fromtimestamp(int(value) * 60, tz=timezone.utc).isoformat()


def candles(minutes: Minutes, width: int) -> Grid:
    if width not in SIGNAL_FRAMES:
        raise ValueError("unsupported Shopster signal period")
    clock = minutes.clock
    first = np.flatnonzero(clock % width == 0)
    first = first[first + width <= len(clock)]
    last = first + width - 1
    complete = clock[last] - clock[first] == width - 1
    first, last = first[complete], last[complete]
    trade_block = np.searchsorted(minutes.boundaries, first, side="right")
    same_block = trade_block == np.searchsorted(minutes.boundaries, last, side="right")
    first, last, trade_block = first[same_block], last[same_block], trade_block[same_block]
    price = minutes.prices
    high = np.lib.stride_tricks.sliding_window_view(price["bid_high"], width)[first].max(axis=1) if len(first) else np.empty(0)
    low = np.lib.stride_tricks.sliding_window_view(price["bid_low"], width)[first].min(axis=1) if len(first) else np.empty(0)
    return Grid(width, clock[first], price["bid_open"][first], high, low, price["bid_close"][last], trade_block)


def pivots(grid: Grid) -> np.ndarray:
    """Apply the native rightmost seven-bar extreme and discard dual turns."""
    side = np.zeros(len(grid.starts), dtype=np.int8)
    if len(side) < 7:
        return side
    lo = np.lib.stride_tricks.sliding_window_view(grid.low, 7)
    hi = np.lib.stride_tricks.sliding_window_view(grid.high, 7)
    bottom = (lo[:, 3] <= lo[:, :3].min(axis=1)) & (lo[:, 3] < lo[:, 4:].min(axis=1))
    top = (hi[:, 3] >= hi[:, :3].max(axis=1)) & (hi[:, 3] > hi[:, 4:].max(axis=1))
    contiguous = (grid.starts[6:] - grid.starts[:-6] == 6 * grid.frame) & (grid.block[6:] == grid.block[:-6])
    side[3:-3] = (bottom.astype(np.int8) - top) * contiguous
    return side


def efficiency(close: np.ndarray) -> float | None:
    travel = float(np.abs(np.diff(close)).sum())
    return abs(float(close[-1] - close[0])) / travel if travel > 0 else None


def prior_range(grid: Grid, p: int) -> float | None:
    """Use the last twenty true ranges that completed before the approach began."""
    start = p - 21
    if start < 0 or grid.starts[p] - grid.starts[start] != 21 * grid.frame or grid.block[start] != grid.block[p]:
        return None
    high, low, previous = grid.high[start + 1:p], grid.low[start + 1:p], grid.close[start:p - 1]
    true_range = np.maximum(high - low, np.maximum(np.abs(high - previous), np.abs(low - previous)))
    result = float(true_range.mean())
    return result if result > 0 else None


def previous_pivot(positions: np.ndarray, before: int) -> int:
    index = int(np.searchsorted(positions, before)) - 1
    return int(positions[index]) if index >= 0 else -1


def measure(grid: Grid, turns: dict[int, np.ndarray], row: dict) -> dict:
    frame, side = grid.frame, row["side"]
    if row["frame"] != frame or side not in (-1, 1):
        raise ValueError("unexpected signal period or side")
    a, b, c = (grid.index(minute(row[field])) for field in ("a_bar", "b_bar", "c_bar"))
    d = grid.index(minute(row["decision"]) - frame)
    p = previous_pivot(turns[-side], a)
    b_is_turn = previous_pivot(turns[-side], b + 1) == b
    if not (0 <= p < a < b < c < d and b_is_turn and previous_pivot(turns[side], b) == a):
        raise ValueError(f"the quoted pivots differ from the saved watch {row['episode']}")
    if grid.starts[d] - grid.starts[p] != (d - p) * frame or grid.block[d] != grid.block[p]:
        raise ValueError("the selected drive and retest span unavailable candles")
    if (grid.starts[a] + 4 * frame != minute(row["a_known_at"])
            or grid.starts[b] + 4 * frame != minute(row["b_known_at"])
            or grid.starts[b] + 4 * frame > grid.starts[d] + frame):
        raise ValueError("the saved pivot publication clocks disagree with the seven-bar rule")
    inward, outward = (grid.low, grid.high) if side == 1 else (grid.high, grid.low)
    drive = float(side * (outward[p] - inward[a]))
    reaction = float(side * (outward[b] - inward[a]))
    correction = float(side * (outward[b] - inward[c]))
    if not (drive > 0 and reaction > 0 and correction > 0 and
            isclose(correction / reaction, row["retest_depth"], rel_tol=1e-10, abs_tol=1e-12)
            and isclose((side * (outward[b] - grid.close[d])) / reaction, row["decision_depth"],
                        rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError("the quoted candle geometry differs from the saved depth")
    if c - b != row["bars_b_to_c"]:
        raise ValueError("the retest duration differs from the original watch")
    initial = efficiency(grid.close[p:a + 1])
    saved = row["approach_efficiency"]
    if (initial is None) != (saved is None) or (initial is not None and
                                              not isclose(initial, saved, rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError("the recovered approach differs from the original watch")
    retest = efficiency(grid.close[b:c + 1])
    scale = prior_range(grid, p)
    push, pull = reaction / (b - a), correction / (c - b)
    l1, l2, recovery = (row[name] for name in ("incoming_macd_tr20", "second_macd_tr20", "macd_recovery_tr20"))
    valid_momentum = l1 is not None and l1 < 0 and l2 is not None
    return {**{name: row[name] for name in KEY}, "p_bar": from_minute(grid.starts[p]),
            "p_known_at": from_minute(grid.starts[p] + 4 * frame), "drive_bars": a - p, "reaction_bars": b - a,
            "correction_bars": c - b, "prior_range_available": scale is not None,
            "prior_tr20": scale, "drive_prior_tr20": drive / scale if scale else None,
            "reaction_prior_tr20": reaction / scale if scale else None,
            "correction_prior_tr20": correction / scale if scale else None,
            "approach_efficiency": initial, "reaction_efficiency": efficiency(grid.close[a:b + 1]),
            "correction_efficiency": retest,
            "efficiency_advantage": initial - retest if initial is not None and retest is not None else None,
            "reaction_vs_correction_speed": (push - pull) / (push + pull),
            "response_prior_tr20": row["wick_gap"] / scale if scale else None,
            "second_macd_weakening": (l2 - l1) / abs(l1) if valid_momentum else None,
            "macd_shelf_recovery": (recovery - min(l2, 0.0)) / abs(l1) if valid_momentum and recovery is not None else None}


def _features(pair, folders):
    rows, receipts, seen = [], [], set()
    for folder in folders:
        receipt = folder / "RUN.json"
        run = json.loads(receipt.read_bytes())
        source = folder / "decision-features.parquet"
        if (run["pair"] != pair or run["start"] != BEGIN.isoformat() or run["end_exclusive"] != VALIDATION.isoformat()
                or _digest(source) != run["files"][source.name]):
            raise ValueError("feature receipt does not bind the requested development input")
        table = pq.read_table(source, columns=[*KEY, "pair", "side", "a_bar", "a_known_at", "b_bar", "b_known_at", "c_bar",
                                               "retest_depth", "decision_depth", "approach_efficiency", "bars_b_to_c", "wick_gap",
                                               "incoming_macd_tr20", "second_macd_tr20", "macd_recovery_tr20"])
        if table.num_rows != run["decision_rows"]:
            raise ValueError("the feature table count disagrees with its receipt")
        for row in table.to_pylist():
            key = tuple(row[name] for name in KEY)
            if key in seen or row["pair"] != pair or row["frame"] not in run["frames"] or not run["start"] <= row["decision"] < run["end_exclusive"]:
                raise ValueError("ambiguous or out-of-window first-trigger feature row")
            rows.append(row)
            seen.add(key)
        receipts.append({"receipt": str(receipt.resolve()), "sha256": _digest(receipt), "archive_sha256": run["archive_sha256"]})
    return rows, receipts


def run(pair, archive, folders, out):
    out.mkdir()
    code = _code_head()
    bound = (cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding)(pair, archive)
    inputs, receipts = _features(pair, folders)
    if any(receipt["archive_sha256"] != bound["archive_sha256"] for receipt in receipts):
        raise ValueError("features and quotes do not share an archive")
    cutoff = VALIDATION
    minutes = read_minutes(pair, archive, cutoff)
    results = []
    counts = {}
    for frame, events in groupby(sorted(inputs, key=lambda row: row["frame"]), key=lambda row: row["frame"]):
        grid = candles(minutes, frame)
        all_pivots = pivots(grid)
        turns = {side: np.flatnonzero(all_pivots == side) for side in (1, -1)}
        rows = [measure(grid, turns, row) for row in events]
        complete = Counter(name for row in rows for name in MEASURES if row[name] is not None)
        counts[str(frame)] = {"episode_rows": len(rows), "available_by_field": dict(complete)}
        results.extend(rows)
        print(pair, frame, len(rows), "quote-backed anchors verified", flush=True)
    dataset = out / "geometry.parquet"
    pq.write_table(pa.Table.from_pylist(results, schema=OUTPUT_SCHEMA), dataset, compression="zstd")
    if _code_head() != code or _digest(archive) != bound["archive_sha256"]:
        raise ValueError("code or quote archive changed during measurement")
    receipt = {**bound, "policy": POLICY, "head": code, "pair": pair, "start": BEGIN.isoformat(),
               "end_exclusive": cutoff.isoformat(), "geometry_sha256": _digest(dataset),
               "feature_receipts": receipts, "frames": counts}
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=SYMBOLS)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--features", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.pair, args.archive, args.features, args.out)


if __name__ == "__main__":
    main()
