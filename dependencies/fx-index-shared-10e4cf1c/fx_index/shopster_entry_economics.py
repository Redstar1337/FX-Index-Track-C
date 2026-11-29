"""Compare fixed entry hypotheses on paired development weeks and raw FX quotes."""

from argparse import ArgumentParser
from datetime import date, timedelta
import gzip
from pathlib import Path

import numpy as np

from .book_comparison import BookCash, BookScope, compare_books
from .dynamic_sleeves import _git_head
from .shopster import indicators, market, replay
from .shopster_c_prearm_pilot import PAIRS, _fresh_window, _mask_case, _source_bound, _verify_anchor
from .shopster_chart_preview import _ChartBar, _ChartTape
from .shopster_development import _digest, _ms, _write
from .shopster_pilot_ticks import PIP, UNIT, utc
from .shopster_prearm_rebook import _book, _clock, _intent
from .shopster_tick_entry import (
    GAP_MS, ORDINAL_ORIGIN, ORDINAL_STEP, WARMUP, Candle, Intent, RangeTape,
    _allowed, _projection, build_tape, episodes, in_band,
)


def _monday(year, month, occurrence):
    first = date(year, month, 1)
    return (first + timedelta(days=(-first.weekday()) % 7 + 7 * (occurrence - 1))).isoformat()


WEEKS = tuple(_monday(year, month, occurrence)
              for year in range(2014, 2020) for month, occurrence in ((3, 1), (10, 3)))
LATENCY_MS = 250
BASELINE = "hard_macd_3"
THREE_PIP_ARMS = (BASELINE, "prearm_3", "cost_cleared_response_3", "room_to_b_3")
ARMS = (*THREE_PIP_ARMS, "hard_macd_6", "hard_macd_12")


def _net_units(side, entry, exit_price):
    """Net quote-price movement before scaling by entry notional."""
    return side * (exit_price - entry) - replay.FEE_RATE * (entry + exit_price)


def _room_at_decision(tape, episode, intent):
    if intent is None:
        return None
    _, bid, ask = map(int, tape.ticks[intent.quote])
    side = episode.side
    entry = ask if side == 1 else bid
    b_liquidation = episode.b if side == 1 else episode.b + ask - bid
    stop_loss = -_net_units(side, entry, episode.stop)
    reward = _net_units(side, entry, b_liquidation)
    if (ask > bid and in_band(side, entry, episode.a, episode.b)
            and _stop_room(side, bid, ask, episode.stop) > 0 and stop_loss > 0 and reward >= stop_loss):
        return intent
    return None


def _stop_room(side, bid, ask, stop):
    return side * ((bid if side == 1 else ask) - stop)


def _cost_cleared(tape, episode, hard, first_ms):
    """Wait for the response from the hard signal's observed C to cover its costs."""
    if hard is None:
        return None
    if not (hard.quote > 0 and 0 <= hard.c_quote <= hard.quote < episode.end <= len(tape.ticks)):
        raise ValueError("hard MACD must have an observed C at its decision")
    side = episode.side
    c_entry = int(tape.ticks[hard.c_quote, 2 if side == 1 else 1])
    previous = side * int(tape.ticks[hard.quote - 1, 1])
    for index in range(hard.quote, episode.end):
        _, bid, ask = map(int, tape.ticks[index])
        current = side * bid
        if current < side * hard.c_price or _stop_room(side, bid, ask, episode.stop) <= 0:
            return None
        entry, liquidation = (ask, bid) if side == 1 else (bid, ask)
        if (current > previous and ask > bid and _net_units(side, c_entry, liquidation) >= 0
                and _allowed(tape, index, first_ms) is not None):
            if in_band(side, entry, episode.a, episode.b):
                return Intent(index, entry, hard.c_quote, hard.c_price, hard.c_macd)
            return None
        previous = current
    return None


def _wide_candles(bids, width):
    # Keep the archived three-pip kernel intact. A wider candle uses its same
    # observed first-crossing construction and quote index.
    if not len(bids):
        return
    opener = low = high = int(bids[0])
    for index, value in enumerate(bids):
        bid = int(value)
        while max(high, bid) - min(low, bid) >= width:
            edge = low + width if bid > high else high - width
            yield Candle(index, opener, max(high, edge), min(low, edge), edge)
            opener = low = high = edge
        low, high = min(low, bid), max(high, bid)


def _wide_tape(pair, ticks, offset, pips):
    candles = tuple(_wide_candles(ticks[:, 1], pips * PIP))
    engine = indicators._Indicators()
    slots, main, signal, projections = [], [], [], [(0., 0.)]
    for index, candle in enumerate(candles):
        start = ORDINAL_ORIGIN + index * ORDINAL_STEP
        bid = market.OHLC(*(value / UNIT for value in (candle.open, candle.high, candle.low, candle.close)))
        bar = _ChartBar(start, start + ORDINAL_STEP, bid)
        slots.append(market.Slot(start, bar))
        point = engine.update(bar)
        main.append(point.macd)
        signal.append(point.signal)
        projections.append(_projection(engine))
    closes = np.fromiter((candle.quote for candle in candles), dtype=np.int64, count=len(candles))
    return RangeTape(ticks, candles, closes, tuple(main), tuple(signal), tuple(projections),
                     _ChartTape(pair, 1, tuple(slots)), offset)


def _opportunities(pair, week, ticks, first_ms, pips):
    rows = []
    bounds = np.r_[0, np.flatnonzero(np.diff(ticks[:, 0]) > GAP_MS) + 1, len(ticks)]
    for left, right in zip(bounds, bounds[1:]):
        if right - left < WARMUP:
            continue
        slice_ticks = ticks[left:right]
        tape = (build_tape(pair, slice_ticks, int(left)) if pips == 3
                else _wide_tape(pair, slice_ticks, int(left), pips))
        if len(tape.bars) < WARMUP:
            continue
        seen = set()
        for episode in episodes(tape, first_ms):
            parent = episode.side, episode.a_bar
            if parent in seen:
                continue
            case = _mask_case(tape, episode, week, first_ms, int(left))
            if case is None:
                continue
            seen.add(parent)
            old = _intent(case, first_ms)
            hard = old["earlier_macd"]
            choices = {f"hard_macd_{pips}": hard} if pips != 3 else {
                BASELINE: hard,
                "prearm_3": old["c_prearm"],
                "room_to_b_3": _room_at_decision(tape, episode, hard),
                "cost_cleared_response_3": _cost_cleared(tape, episode, hard, first_ms),
            }
            rows.append((case, choices, max(first_ms, _clock(tape, episode.b_known))))
    return rows


def _window(pair, week, ticks, source, sink, *, widths=(3, 6, 12)):
    monday = utc(week)
    first, end = monday + timedelta(days=1), monday + timedelta(days=5)
    first_ms, cutoff_ms = _ms(first), _ms(end)
    results = {}
    for pips in widths:
        cases = _opportunities(pair, week, ticks, first_ms, pips)
        arms = THREE_PIP_ARMS if pips == 3 else (f"hard_macd_{pips}",)
        scope = BookScope("Shopster", pair, f"{pips}-pip range", "C-retest",
                          "london_or_new_york", "usd_per_one_usd_intended_notional",
                          "one_usd_intended_notional_one_slot", first.date(), end.date(),
                          cutoff_ms, source["sha256"])
        prepared = {}
        for arm in arms:
            rows, orders = _book(cases, arm, LATENCY_MS, prepared, first_ms, cutoff_ms)
            for row in rows:
                _write(sink, {"market": pair, "week": week, "arm": arm, "parent": row.parent,
                              "roster_ms": row.roster_ms, "status": row.disposition,
                              "known_cash": row.known_cash, "evidence_ms": row.evidence_ms,
                              "order": orders.get(row.parent)})
            zero = [BookCash(row.parent, row.roster_ms, "no_order", 0., row.roster_ms) for row in rows]
            compared = compare_books(scope, zero, scope, rows)
            results[arm] = {**compared["challenger"], "roster_sha256": compared["roster_sha256"],
                            "parents": len(cases), "entry_intents": sum(choice[arm] is not None for _, choice, _ in cases)}
    return results


def _summary(rows, arms=ARMS):
    result = {}
    for pair in PAIRS:
        result[pair] = {}
        for arm in arms:
            cells = [r["arms"][arm] for r in rows if r["pair"] == pair]
            lower, upper = [c["payoff_lower"] for c in cells], [c["payoff_upper"] for c in cells]
            result[pair][arm] = {
                "weeks": len(cells),
                "closed": sum(c["counts"]["closed"] for c in cells),
                "unresolved": sum(c["counts"]["unresolved"] for c in cells),
                "known_cash_bps": sum(c["known_cash"] for c in cells) * 10000,
                "payoff_lower_bps": None if None in lower else sum(lower) * 10000,
                "payoff_upper_bps": None if None in upper else sum(upper) * 10000,
                "positive_bounded_weeks": sum(v is not None and v > 0 for v in lower),
            }
    return result


def run(data, out):
    head = _git_head()
    out.mkdir(parents=True, exist_ok=False)
    windows = []
    ledger = out / "ORDERS.jsonl.gz"
    with gzip.open(ledger, "xt", encoding="utf-8") as sink:
        for pair in PAIRS:
            bound = _source_bound(data, pair)
            _, anchor = _verify_anchor(bound)
            for week in WEEKS:
                ticks, source = _fresh_window(bound, week)
                arms = _window(pair, week, ticks, source, sink)
                windows.append({"pair": pair, "week": week, "input": source, "source_anchor": anchor,
                                "arms": arms})
                print(pair, week, {arm: (a["counts"]["closed"], a["counts"]["unresolved"])
                                   for arm, a in arms.items()}, flush=True)
    if _git_head() != head:
        raise ValueError("study code changed during replay")
    receipt = {"code": head, "latency_ms": LATENCY_MS, "weeks": WEEKS, "windows": windows,
               "summary": _summary(windows), "orders_sha256": _digest(ledger)}
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        _write(stream, receipt)
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    run(options.data, options.out)
