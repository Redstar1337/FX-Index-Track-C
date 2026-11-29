"""Run the receipt-bound Shopster entry pilot through the shared ledger."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from . import cfd_quotes, shopster_cfd
from .adx import ADX_BAND_MULTIPLIERS, MIN_ADX_BAND_BARS
from .futures_costs import CONTRACTS, SCENARIOS, FuturesExecution
from .shopster import (
    RULE_POLICIES, WatchEnd, WatchState, attempts, market, opening_quote, replay,
    watch_events,
)
from .shopster_replay import PositionReplay, action_labels


PAIRS = ("EURUSD", "GBPUSD")
SYMBOLS = (*PAIRS, *cfd_quotes.PROXIES)
BEGIN = datetime(2013, 1, 1, tzinfo=timezone.utc)
VALIDATION = datetime(2022, 1, 1, tzinfo=timezone.utc)
END = datetime(2023, 1, 1, tzinfo=timezone.utc)
SIGNAL_FRAMES = (1, 3, 5, 15)
DEFAULT_FRAME = 5
MINUTE_MS = 60_000
MINUTE = timedelta(minutes=1)
CLOCKS = ("minute_ms", "open_ms", "bid_low_ms", "bid_high_ms")
PRICES = tuple(f"{side}_{role}" for side in ("bid", "ask") for role in ("open", "high", "low", "close"))
COLUMNS = (*CLOCKS, *PRICES, "same_ms_price_conflict")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _binding(pair: str, path: Path) -> dict:
    receipt = path.with_name(f"manifest-{pair}.json")
    raw = json.loads(receipt.read_text(encoding="utf-8"))
    archive = raw["archive"]
    if (raw["pair"] != pair or raw["scope"] != "development"
            or raw["source"]["utc_cutoff_exclusive"] != END.isoformat()
            or archive["file"] != path.name or archive["size_bytes"] != path.stat().st_size
            or archive["sha256"] != _digest(path)):
        raise ValueError("input does not match its paired-minute development receipt")
    return {
        "archive_sha256": archive["sha256"],
        "source_receipt_sha256": _digest(receipt),
        "source_prefix_sha256": raw["source"]["prefix_sha256"],
    }


def _ms(value: datetime) -> int:
    return round(value.timestamp() * 1_000)


def _clock(value: int) -> datetime:
    return datetime.fromtimestamp(int(value) / 1_000, tz=timezone.utc)


def _schedule(end: datetime, np):
    """Use the archived diagnostic's NY 17:00 weekday grid."""
    ny = ZoneInfo("America/New_York")
    sunday = date(2012, 12, 30)
    blocks = []
    while sunday <= end.date():
        for day in range(5):
            local = sunday + timedelta(days=day)
            start = datetime(local.year, local.month, local.day, 17, tzinfo=ny)
            close = start + timedelta(days=1)
            if close > BEGIN and start < end:
                blocks.append(np.arange(_ms(max(BEGIN, start)), _ms(min(end, close)),
                                        MINUTE_MS, dtype=np.int64))
        sunday += timedelta(days=7)
    return np.concatenate(blocks)


def _segments(pair: str, source: Path, start: datetime, end: datetime, coverage: dict) -> Iterator[market.Tape]:
    import numpy as np
    import pyarrow.parquet as pq

    clock = _schedule(end, np)
    table = pq.read_table(
        source, columns=list(COLUMNS), use_threads=False,
        filters=[("minute_ms", ">=", _ms(BEGIN)), ("minute_ms", "<", _ms(end))],
    ).combine_chunks()
    if any(table[name].null_count for name in COLUMNS):
        raise ValueError("paired minute archive contains unsupported null operands")
    columns = {name: table[name].to_numpy() for name in COLUMNS}
    del table
    minutes = columns["minute_ms"]
    if not len(minutes) or np.any(minutes % MINUTE_MS) or np.any(minutes[1:] <= minutes[:-1]):
        raise ValueError("archive minutes must be nonempty and strictly increasing on the UTC grid")
    locate = minutes.searchsorted(clock)
    np.minimum(locate, len(minutes) - 1, out=locate)
    observed = minutes[locate] == clock
    conflicts = observed & columns["same_ms_price_conflict"][locate]
    scope = clock >= _ms(start)
    present = int(np.count_nonzero(scope & observed))
    coverage.update(
        scheduled_minutes=int(np.count_nonzero(scope)),
        observed_scheduled_minutes=present,
        off_schedule_minutes=len(minutes) - int(minutes.searchsorted(_ms(start))) - present,
        conflicting_minutes=int(np.count_nonzero(scope & conflicts)),
        missing_minutes=int(np.count_nonzero(scope & ~observed)),
        longest_usable_span_minutes=0,
    )
    indices = np.flatnonzero(observed & ~conflicts)
    for span in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if len(span) < 21 or clock[span[-1]] < _ms(start):
            continue
        first, last = span[0], span[-1]
        coverage["longest_usable_span_minutes"] = max(coverage["longest_usable_span_minutes"], len(span))
        slots = []
        for index in locate[first:last + 1]:
            stamp, opening, low, high = (_clock(columns[key][index]) for key in CLOCKS)
            prices = [float(columns[key][index]) for key in PRICES]
            close = stamp + MINUTE
            bar = market.Bar(
                stamp, close, close, market.OHLC(*prices[:4]), market.OHLC(*prices[4:]),
                bid_low_from=low, bid_high_from=high, open_event_at=opening,
            )
            slots.append(market.Slot(stamp, bar))
        if last + 1 < len(clock):
            slots.append(market.Slot(_clock(clock[last + 1]), None))
        yield market.Tape(pair, 1, slots[0].start, slots[-1].start + MINUTE, tuple(slots))


def _watch_record(row: WatchState) -> dict:
    signal = row.signal
    return {
        "event": "WATCH", "episode": row.episode, "pair": signal.pair, "frame": signal.frame,
        "side": signal.side, "decision": row.decision,
        "a_bar": signal.first.bar.start, "a_known_at": row.a_available,
        "b_bar": signal.bounce.bar.start, "b_known_at": row.b_available,
        "c_bar": signal.retest.bar.start, "depth": signal.depth,
        "decision_depth": signal.depth_at(signal.decision.bar.bid.close),
        "gate": row.gate, "strict_route": row.strict_route, "strict_reason": row.strict_reason,
        "early_route": row.early_route, "early_reason": row.early_reason, "features": row.features,
    }


def _write(stream, row: dict) -> None:
    stream.write(json.dumps(row, default=_datetime_json, allow_nan=False, separators=(",", ":")) + "\n")


def _datetime_json(value: datetime) -> str:
    if not isinstance(value, datetime):
        raise TypeError(f"no date serializer for {type(value).__name__}")
    return value.isoformat()


def run(pair: str, source: Path, out: Path, start: datetime, end: datetime,
        *, frame: int = DEFAULT_FRAME, context_exit: replay.ContextExit | None = None,
        execution: FuturesExecution | None = None) -> dict:
    cfd = pair in cfd_quotes.PROXIES
    earliest = cfd_quotes.BEGIN if cfd else BEGIN
    if (pair not in SYMBOLS or start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0)
            or not earliest <= start < end <= END):
        raise ValueError("choose a supported symbol and a UTC window within paired development custody")
    if frame not in SIGNAL_FRAMES:
        raise ValueError(f"choose a signal frame from {SIGNAL_FRAMES} minutes")
    if execution is not None and execution.contract.proxy != pair:
        raise ValueError("execution contract must match its project CFD proxy")
    if cfd and context_exit is not None:
        raise ValueError("CFD position replay needs a close path with contract P&L")
    bind = cfd_quotes.binding if cfd else _binding
    segments = shopster_cfd.segments if cfd else _segments
    derive = shopster_cfd.derive if cfd else market.derive
    price_settings = dict(pip=cfd_quotes.POINT, tick=cfd_quotes.TICK) if cfd else {}
    binding = bind(pair, source)
    coverage: dict = {}
    watches: Counter = Counter()
    results = {name: Counter() for name, _ in RULE_POLICIES}
    books = {name: Counter() for name, _ in RULE_POLICIES}
    labels_count: Counter = Counter()
    out.mkdir()
    with ExitStack() as stack:
        compression = 3 if cfd else 9
        watch_file = stack.enter_context(gzip.open(out / "watches.jsonl.gz", "xt", encoding="utf-8",
                                                   compresslevel=compression))
        orders = stack.enter_context((out / "entry-attempts.jsonl").open("x", encoding="utf-8"))
        if context_exit is not None:
            ledger = stack.enter_context((out / "position-ledger.jsonl").open("x", encoding="utf-8"))
            labels = stack.enter_context(gzip.open(out / "action-labels.jsonl.gz", "xt", encoding="utf-8"))
        for index, minute_tape in enumerate(segments(pair, source, start, end, coverage), 1):
            bars = derive(minute_tape, frame)
            rows, events = [], []
            included: set[str] = set()
            for event in watch_events(bars, **price_settings):
                if isinstance(event, WatchEnd):
                    if event.episode in included:
                        _write(watch_file, {"event": "END", **asdict(event)})
                        events.append(event)
                    continue
                if event.signal.first.bar.start < start or not start <= event.decision < end:
                    continue
                bar = event.signal.decision.bar
                if cfd and bar.ask.close == bar.bid.close:
                    event.features["spread_tr20"] = None
                included.add(event.episode)
                rows.append(event)
                events.append(event)
                watches["states"] += 1
                watches["eligible"] += int(event.eligible)
                watches["eligible_both_wait"] += int(event.eligible and not (event.strict_route or event.early_route))
                watches["adx14_observed"] += int(event.features["adx14"] is not None)
                watches["adx_band_position_observed"] += int(event.features["adx_position"] is not None)
                watches["eligible_adx14_observed"] += int(event.eligible and event.features["adx14"] is not None)
                watches["eligible_adx_band_position_observed"] += int(
                    event.eligible and event.features["adx_position"] is not None
                )
                _write(watch_file, _watch_record(event))
            for name, policy in RULE_POLICIES:
                for row, conflict in attempts(rows, policy):
                    fill = opening_quote(minute_tape, row, execution=execution)
                    route = row.strict_route if name == "strict" else row.early_route
                    results[name][fill.status] += 1
                    if fill.fill is not None:
                        results[name]["sweep_reclaim_filled" if row.signal.depth > 1 else "ordinary_filled"] += 1
                    entry = {
                        "policy": name, "episode": row.episode, "decision": row.decision,
                        "side": row.signal.side, "route": route, "conflict": conflict,
                        "status": fill.status, "fill_slot": fill.fill.start if fill.fill else None,
                        "fill_event": fill.fill.event_at if fill.fill and not cfd else None,
                        "fill_price": fill.fill.price if fill.fill else None, "fill_depth": fill.depth,
                    }
                    if execution is not None:
                        entry.update(execution_contract=execution.contract.symbol, reference_midpoint=fill.reference_midpoint,
                                     entry_fee_usd_per_contract=execution.fee_usd_per_side if fill.fill else None)
                    _write(orders, entry)
            if context_exit is not None and rows:
                engine = PositionReplay(minute_tape, bars, context_exit)
                for name, policy in RULE_POLICIES:
                    for row, outcome in engine.book(rows, policy):
                        books[name][outcome.status] += 1
                        _write(ledger, {"policy": name, "episode": row.episode,
                                        "decision": row.decision, **asdict(outcome)})
                for label in action_labels(events, engine.outcome, mature_before=end):
                    labels_count["rows"] += 1
                    labels_count["supported"] += int(label.enter_minus_wait is not None)
                    _write(labels, asdict(label))
            if index % 100 == 0:
                print(f"{pair} {frame}m segments={index} watch_states={watches['states']}", flush=True)
    if bind(pair, source) != binding:
        raise RuntimeError("source binding changed during replay")
    result = {
        **binding, "pair": pair, "frame": frame, "execution_minutes": 1,
        "start": start, "end_exclusive": end,
        "calendar": shopster_cfd.CALENDAR if cfd else "archived NY 17:00 weekday diagnostic",
        "coverage": coverage, "watch_states": dict(watches),
        "adx_band_multipliers": ADX_BAND_MULTIPLIERS, "minimum_adx_band_bars": MIN_ADX_BAND_BARS,
        "opening_attempts": {name: dict(counts) for name, counts in results.items()},
        "books": {name: dict(counts) for name, counts in books.items()} if context_exit is not None else None,
        "labels": dict(labels_count) if context_exit is not None else None,
        "scope": "entry and modeled next-minute fills" if context_exit is None else "caller-supplied context replay",
        "files": {path.name: {"bytes": path.stat().st_size, "sha256": _digest(path)}
                  for path in sorted(out.iterdir())},
    }
    if execution is not None:
        result["execution_assumptions"] = execution.assumptions()
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        _write(stream, result)
    return result


def _date(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), datetime.min.time(), tzinfo=timezone.utc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=SYMBOLS)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame", type=int, choices=SIGNAL_FRAMES, default=DEFAULT_FRAME,
                        help="signal bar length in minutes, with 1m modeled execution")
    parser.add_argument("--start", type=_date, default=VALIDATION)
    parser.add_argument("--end", type=_date, default=END)
    parser.add_argument("--contract", choices=CONTRACTS, help="projected futures execution for the matching proxy")
    parser.add_argument("--cost-scenario", choices=SCENARIOS, help="futures spread and slippage assumptions")
    args = parser.parse_args()
    if args.contract is None and args.cost_scenario is not None:
        parser.error("--cost-scenario requires --contract")
    execution = None if args.contract is None else FuturesExecution(
        CONTRACTS[args.contract], SCENARIOS[args.cost_scenario or "base"],
    )
    result = run(args.pair, args.archive, args.out, args.start, args.end, frame=args.frame, execution=execution)
    print(json.dumps(result, default=_datetime_json, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
