"""Run the pinned HMA18 and CROSS15 reference sleeves on local minute archives."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import cfd_quotes, sleeve_replay as replay
from .bars import FRAME_MINUTES
from .futures_costs import CONTRACTS, SCENARIOS, FuturesExecution
from .sessions import LONDON_NEW_YORK
from .shopster_development import BEGIN, END, MINUTE_MS, PRICES, SYMBOLS, VALIDATION, _binding, _date, _digest, _schedule


SOURCE = Path(__file__).resolve().parents[1] / "framework/gcc-pm"
FIB79 = "source/GCC Project/scripts/gcc_fib79_v1.py"
FIB61 = "source/GCC Project/scripts/gcc_fib61_daily_causal_v2.py"
POLICIES = {"long": "fx_index_fib61_long_reference_v1", "short": "fx_index_fib61_short_mirror_v1",
            "both": "fx_index_fib61_long_short_v1"}
FX_FEE = .00005
PHASES = (("development", BEGIN, VALIDATION), ("validation", VALIDATION, END))


def source_reference():
    manifest = json.loads((SOURCE / "MANIFEST.json").read_bytes())
    entries = {row["path"]: row for row in manifest["files"]}
    pins = {name: entries[name]["sha256"] for name in (FIB79, FIB61)}
    for name, digest in pins.items():
        if _digest(SOURCE / name) != digest:
            raise ValueError(f"reference byte mismatch for {name}")
    name = "_fx_index_fib79_reference"
    spec = importlib.util.spec_from_file_location(name, SOURCE / FIB79)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    roster = tuple(("HMA", f"H{index:03d}", *params) for index, params in enumerate(module.HMA_GEOMETRIES, 1))
    roster += tuple(("CROSS", f"C{index:03d}", *params) for index, params in enumerate(module.CROSS_PAIRS, 1))
    if (len(module.HMA_GEOMETRIES) != 18 or len(module.CROSS_PAIRS) != 15
            or len({(family, a, b) for family, _, a, b in roster}) != 33):
        raise ValueError("the reference roster must contain 18 distinct HMA and 15 distinct CROSS sleeves")
    return module, roster, {"source_commit": manifest["pinned_commit"], "source_files": pins}


def _epoch_minute(stamp):
    return int(stamp.timestamp()) // 60


def _days(start: date, end: date):
    return (start + timedelta(days=offset) for offset in range((end - start).days + 1))


def _session_flags(clock, start, end):
    flags = np.zeros(len(clock), dtype=np.uint8)
    for index, window in enumerate(LONDON_NEW_YORK):
        zone = ZoneInfo(window.zone)
        for day in _days(start.date() - timedelta(days=1), end.date()):
            first = _epoch_minute(datetime.combine(day, window.opens, zone))
            last = _epoch_minute(datetime.combine(day, window.closes, zone))
            left, right = np.searchsorted(clock, (first, last))
            flags[left:right] |= 1 << index
    return flags


@dataclass(frozen=True)
class Minutes:
    pair: str
    clock: np.ndarray
    prices: dict[str, np.ndarray]
    boundaries: np.ndarray
    session: np.ndarray


def read_minutes(pair, source, end):
    cfd = pair in cfd_quotes.PROXIES
    physical_start = cfd_quotes.BEGIN if cfd else BEGIN
    names = ["minute_ms", *PRICES]
    if not cfd:
        names.append("same_ms_price_conflict")
    table = pq.read_table(source, columns=names, use_threads=False, filters=[
        ("minute_ms", ">=", _epoch_minute(physical_start) * MINUTE_MS),
        ("minute_ms", "<", _epoch_minute(end) * MINUTE_MS),
    ])
    if any(table[name].null_count for name in names):
        raise ValueError("the minute archive contains null operands")
    clock_ms = table["minute_ms"].to_numpy()
    if not len(clock_ms) or np.any(clock_ms % MINUTE_MS) or np.any(np.diff(clock_ms) <= 0):
        raise ValueError("expected ascending minute-grid observations")
    clock = clock_ms // MINUTE_MS
    if cfd:
        key = clock
        prices = {name: table[name].to_numpy() for name in PRICES}
    else:
        schedule = _schedule(end, np)
        index = np.minimum(np.searchsorted(schedule, clock_ms), len(schedule) - 1)
        use = (schedule[index] == clock_ms) & ~table["same_ms_price_conflict"].to_numpy()
        key, clock = index[use], clock[use]
        prices = {name: table[name].to_numpy()[use] for name in PRICES}
    if not len(clock) or any(np.any(~np.isfinite(col) | (col <= 0)) for col in prices.values()):
        raise ValueError("the selected clock requires finite positive quotes")
    if np.any(prices["ask_open"] < prices["bid_open"]):
        raise ValueError("crossed opening quotes")
    boundaries = np.r_[np.flatnonzero(np.diff(key) != 1) + 1, len(clock)]
    return Minutes(pair, clock, prices, boundaries, _session_flags(clock, physical_start, end))


@dataclass(frozen=True)
class SignalBars:
    decision: np.ndarray
    close: np.ndarray
    true_range: np.ndarray
    adjacent: np.ndarray
    first_trade: np.ndarray
    last_available: np.ndarray
    session: np.ndarray


def signal_bars(minutes, frame, end):
    clock, values = minutes.clock, minutes.prices
    width = FRAME_MINUTES[frame]
    if width is None:
        if minutes.pair in cfd_quotes.PROXIES:
            return None  # Daily CFD bars need a separately declared historical session calendar.
        width = 1440
        ny = ZoneInfo("America/New_York")
        anchors = np.array([_epoch_minute(datetime.combine(day, time(17), ny))
                            for day in _days(BEGIN.date() - timedelta(days=1), end.date())
                            if day.weekday() in (6, 0, 1, 2, 3)], dtype=np.int64)
        first = np.searchsorted(clock, anchors)
        inside = first < len(clock)
        first = first[inside]
        first = first[clock[first] == anchors[inside]]
    else:
        first = np.flatnonzero(clock % width == 0)
    first = first[first + width <= len(clock)]
    last = first + width - 1
    complete = clock[last] == clock[first] + width - 1
    first, last = first[complete], last[complete]
    if not len(first):
        return None

    # Disjoint, fully observed periods keep each materialized window bounded by the minute count.
    high = np.lib.stride_tricks.sliding_window_view(values["bid_high"], width)[first].max(axis=1)
    low = np.lib.stride_tricks.sliding_window_view(values["bid_low"], width)[first].min(axis=1)
    close = values["bid_close"][last]
    decision = clock[last] + 1
    previous = np.r_[close[0], close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - previous), np.abs(low - previous)))
    tr[0] = high[0] - low[0]
    adjacent = np.r_[False, clock[first[1:]] == decision[:-1]]
    lookup = np.searchsorted(clock, decision)
    found = np.minimum(lookup, len(clock) - 1)
    on_clock = (lookup < len(clock)) & (clock[found] == decision)
    session = _session_flags(decision, cfd_quotes.BEGIN if minutes.pair in cfd_quotes.PROXIES else BEGIN, end)
    return SignalBars(decision, close, tr, adjacent, lookup + on_clock,
                      minutes.boundaries[np.searchsorted(minutes.boundaries, last, side="right")], session)


def price_sides(minutes, execution):
    p = minutes.prices
    bid, ask = p["bid_open"], p["ask_open"]
    if execution is None:
        touches = (p["ask_low"], p["bid_high"])
        return replay.QuoteSides((ask, bid), touches, touches, (ask, bid), ask - bid)
    mid = (bid + ask) / 2
    half = execution.spread_points / 2
    possible = ((p["bid_low"] + p["ask_low"]) / 2 + half, (p["bid_high"] + p["ask_high"]) / 2 - half)
    extremes = (p["bid_low"] + p["ask_high"], p["bid_high"] + p["ask_low"])
    assured = (np.minimum(*extremes) / 2 + half, np.maximum(*extremes) / 2 - half)
    buy = execution.aggressive_price(mid, buy=True)
    sell = execution.aggressive_price(mid, buy=False)
    return replay.QuoteSides((mid + half, mid - half), possible, assured, (buy, sell),
                             np.full(len(mid), execution.spread_points))


def _pnl(events, execution, stress_revalue=False):
    entry, leave = events["entry"], events["exit"]
    move = events["side"] * (leave - entry)
    if execution is None:
        gross = move / entry
        fees = FX_FEE * (1 + leave / entry)
        cost = fees + .5 * (events["entry_spread"] + events["exit_spread"]) / entry if stress_revalue else 0
        net = gross - fees - cost
        return gross, net, net * 10_000
    multiplier = execution.contract.point_value_usd
    gross = move * multiplier
    net = gross - 2 * execution.fee_usd_per_side
    return gross, net, 10_000 * net / (entry * multiplier)


def _statistics(events, execution, stress_revalue=False):
    codes = np.bincount(events["status"], minlength=len(replay.Status))
    gross, net, bps = _pnl(events, execution, stress_revalue)
    supported = np.isfinite(bps)
    closed = int(codes[replay.Status.CLOSED])
    if np.count_nonzero(supported) != closed:
        raise ValueError("closed rows and cash outcomes disagree")
    result = {
        "attempts": len(events), "opened": int(np.count_nonzero(events["entry_minute"] >= 0)),
        "closed": closed, "positive": int(np.count_nonzero(bps[supported] > 0)),
        **{status.name.lower(): int(codes[status]) for status in replay.Status if status is not replay.Status.CLOSED},
        "mean_net_bps": float(bps[supported].mean()) if closed else None,
        "sum_gross_usd": float(gross[supported].sum()), "sum_net_usd": float(net[supported].sum()),
    }
    for name, side in (("long", 1), ("short", -1)):
        side_events = events["side"] == side
        side_closed = side_events & supported
        result.update({f"{name}_attempts": int(np.count_nonzero(side_events)),
                       f"{name}_opened": int(np.count_nonzero(side_events & (events["entry_minute"] >= 0))),
                       f"{name}_closed": int(np.count_nonzero(side_closed)),
                       f"{name}_positive": int(np.count_nonzero(bps[side_closed] > 0)),
                       f"{name}_mean_net_bps": float(bps[side_closed].mean()) if np.any(side_closed) else None,
                       f"{name}_sum_net_usd": float(net[side_closed].sum())})
    return result


def _position_table(events, case, phase, frame, sleeve, hours):
    nullable = (*EVENT_CLOCKS, "availability_evidence_index")
    columns = {
        name: pa.array(events[name], mask=(events[name] < 0) if name in nullable else None,
                       from_pandas=events[name].dtype.kind == "f")
        for name in replay.EVENT_DTYPE.names
    }
    for key, value in (("case", case), ("phase", phase), ("frame", frame), ("sleeve", sleeve), ("hours", hours)):
        columns[key] = pa.repeat(pa.scalar(value, type=pa.string()), len(events))
    return pa.table(columns)


EVENT_CLOCKS = ("decision", "working_start", "working_expiry", "known_at", "entry_minute",
                "exit_decision", "exit_minute")


def _git_head():
    git = ["git", "-C", str(SOURCE.parents[1])]
    changes = subprocess.check_output([*git, "status", "--porcelain=v1", "--untracked-files=normal", "--",
                                       "fx_index", "framework/gcc-pm", "framework/fx-baselines"], text=True)
    if changes:
        raise ValueError("commit the local replay code and pinned reference files before running")
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def _signed(positive, negative, direction):
    if direction == "long":
        return positive.astype(np.int8)
    if direction == "short":
        return -negative.astype(np.int8)
    return positive.astype(np.int8) - negative


def run(pair, source, out, frames, phases=PHASES, *, direction="both"):
    if pair not in SYMBOLS or not frames or len(set(frames)) != len(frames) or not set(frames) <= FRAME_MINUTES.keys():
        raise ValueError("select a symbol and distinct supported frames")
    if any(not BEGIN <= start < end <= END for _, start, end in phases):
        raise ValueError("stay within the bound development and validation windows")
    policy = POLICIES[direction]
    binding = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
    provenance = binding(pair, source)
    _, roster, reference = source_reference()
    code = _git_head()
    out.mkdir()
    end = max(stop for _, _, stop in phases)
    minutes = read_minutes(pair, source, end)
    contract = next((item for item in CONTRACTS.values() if item.proxy == pair), None)
    settings = {case: FuturesExecution(contract, SCENARIOS[case]) for case in ("base", "stress")} if contract else {"base": None}
    execution_inputs = {case: price_sides(minutes, cost) for case, cost in settings.items()}
    rows = []
    writer = None
    try:
        for frame in frames:
            bars = signal_bars(minutes, frame, end)
            size = FRAME_MINUTES[frame] or 1440
            curves, trends = {}, {}
            active_fib = None
            if bars is not None:
                lengths = sorted({a for family, _, a, _ in roster if family == "CROSS"} |
                                 {b for family, _, _, b in roster if family == "CROSS"})
                curves = {length: replay.ema(bars.close, length) for length in lengths}
                hist, floating = replay.floating_macd(curves[61], curves[89])
                dummy = (np.zeros(0), np.zeros(0))
            for family, sleeve, a, b in roster:
                hma = family == "HMA"
                if bars is not None:
                    if hma:
                        if a not in trends:
                            trends[a] = replay.hma(bars.close, a)
                        if b != active_fib:
                            tema, atr = replay.fib_basis(bars.close, bars.true_range, b)
                            limits, guards = tuple(zip(*(replay.fib_bands(tema, atr, side) for side in (1, -1)), strict=True))
                            active_fib = b
                        long = replay.hma_signals(trends[a], hist, floating, limits[0], guards[0], bars.adjacent)
                        short = replay.hma_signals(trends[a], hist, floating, limits[1], guards[1], bars.adjacent, -1)
                    else:
                        limits, guards = dummy, dummy
                        long = replay.cross_signals(curves[a], curves[b], bars.close, bars.adjacent)
                        short = replay.cross_signals(curves[a], curves[b], bars.close, bars.adjacent, -1)
                    enter, leave = (_signed(positive, negative, direction) for positive, negative in zip(long, short, strict=True))
                for phase, first, stop in phases:
                    first, stop = _epoch_minute(first), _epoch_minute(stop)
                    bar_count = 0 if bars is None else int(np.searchsorted(bars.decision, stop) - np.searchsorted(bars.decision, first))
                    for case, execution in settings.items():
                        for hours in ("all", "london_new_york"):
                            events = np.empty(0, dtype=replay.EVENT_DTYPE)
                            if bar_count:
                                events = replay.book(minutes.clock, minutes.session, bars.first_trade, bars.decision,
                                                     bars.last_available, bars.session, execution_inputs[case],
                                                     enter, leave, limits, guards, size, first, stop,
                                                     hours != "all", hma)
                            if len(events):
                                ledger = _position_table(events, case, phase, frame, sleeve, hours)
                                if writer is None:
                                    writer = pq.ParquetWriter(out / "positions.parquet", ledger.schema, compression="zstd")
                                writer.write_table(ledger)
                            identity = dict(market=contract.symbol if contract else pair, family=family, sleeve=sleeve,
                                            length_a=a, length_b=b, frame=frame, phase=phase, hours=hours,
                                            signal_bars=bar_count, case=case)
                            rows.append({**identity, **_statistics(events, execution)})
                            if contract is None:
                                rows.append({**identity, "case": "stress", **_statistics(events, None, True)})
            print(f"{pair} {frame} complete, {len(rows)} comparison rows", flush=True)
    finally:
        if writer is not None:
            writer.close()

    with (out / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        summary = csv.DictWriter(stream, fieldnames=list(rows[0]))
        summary.writeheader()
        summary.writerows(rows)
    if binding(pair, source) != provenance or _git_head() != code:
        raise ValueError("input or Git generation changed while replay was running")
    receipt = {**provenance, **reference, "head": code, "policy": policy, "direction": direction, "pair": pair,
               "frames": list(frames), "roster": roster,
               "windows": {name: [start.isoformat(), stop.isoformat()] for name, start, stop in phases},
               "status_codes": {int(value): value.name for value in replay.Status},
               "entry_kinds": {int(value): value.name for value in replay.EntryKind},
               "available_minutes": len(minutes.clock), "observed_blocks": len(minutes.boundaries),
               "comparison_rows": len(rows), "clock_units": "UTC epoch minutes",
               "execution": {name: item.assumptions() if item else "paired FX quotes, one USD intended notional"
                             for name, item in settings.items()},
               "fx_stress": "same realized paths, extra fee and half-opening-spread per side" if not contract else None,
               "files": {path.name: _digest(path) for path in out.iterdir()}}
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=SYMBOLS)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", nargs="+", choices=FRAME_MINUTES, default=tuple(FRAME_MINUTES))
    parser.add_argument("--direction", choices=POLICIES, default="both")
    parser.add_argument("--start", type=_date)
    parser.add_argument("--end", type=_date)
    args = parser.parse_args()
    if (args.start is None) != (args.end is None):
        parser.error("a bounded check requires both --start and --end")
    phases = PHASES if args.start is None else (("check", args.start, args.end),)
    result = run(args.pair, args.archive, args.out, args.frames, phases, direction=args.direction)
    print(json.dumps({"pair": result["pair"], "comparison_rows": result["comparison_rows"]}), flush=True)


if __name__ == "__main__":
    main()
