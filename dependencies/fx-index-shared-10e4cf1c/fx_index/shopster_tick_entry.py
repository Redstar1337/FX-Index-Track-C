"""Observed quote clocks and matched Shopster decisions for the range pilot."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby
from math import isfinite

import numpy as np

from .sessions import LONDON_NEW_YORK, entry_sessions
from .shopster import WatchEnd, indicators, market, strict_policy, watch_events
from .shopster_chart_preview import _ChartBar, _ChartTape
from .shopster_pilot_ticks import PIP, UNIT, timestamp


RANGE = 3 * PIP
WARMUP = 120
STALE_MS = 60_000
GAP_MS = 120_000
LATENCIES = (0, 250, 1000)
POLICIES = ("strict", "earlier_price", "earlier_macd")
ORDINAL_ORIGIN = datetime(2000, 1, 1, tzinfo=timezone.utc)
ORDINAL_STEP = timedelta(minutes=1)


@dataclass(frozen=True, slots=True)
class Candle:
    quote: int
    open: int
    high: int
    low: int
    close: int


def range_candles(bids):
    if not len(bids):
        return
    opener = low = high = int(bids[0])
    for index, value in enumerate(bids):
        bid = int(value)
        while max(high, bid) - min(low, bid) >= RANGE:
            edge = low + RANGE if bid > high else high - RANGE
            yield Candle(index, opener, max(high, edge), min(low, edge), edge)
            opener = low = high = edge
        low, high = min(low, bid), max(high, bid)


def in_band(side: int, value: int, first: int, reaction: int) -> bool:
    span = side * (reaction - first)
    depth = side * (reaction - value)
    return span > 0 and 61 * span <= 100 * depth <= 100 * span


def _project(ema, close: float) -> float:
    """One corrected EMA update evaluated without committing any states."""
    a1, a2 = ema.first.alpha, ema.second.alpha
    first = a1 * close + (1 - a1) * ema.first.value
    second = a2 * first + (1 - a2) * ema.second.value
    return first + ema.correction * (first - second)


def _projection(engine) -> tuple[float, float]:
    zero = _project(engine.fast, 0) - _project(engine.slow, 0)
    one = _project(engine.fast, 1) - _project(engine.slow, 1)
    return zero, (one - zero) / UNIT


@dataclass(frozen=True)
class RangeTape:
    ticks: np.ndarray
    bars: tuple[Candle, ...]
    closes: np.ndarray
    macd: tuple[float, ...]
    signal: tuple[float, ...]
    projections: tuple[tuple[float, float], ...]
    detector: _ChartTape
    source_offset: int

    def preview(self, committed: int, bid: int) -> float:
        constant, coefficient = self.projections[committed]
        return constant + coefficient * bid


def build_tape(pair: str, ticks: np.ndarray, source_offset: int = 0) -> RangeTape:
    candles = tuple(range_candles(ticks[:, 1]))
    engine = indicators._Indicators()
    points, projections, slots = [], [(0.0, 0.0)], []
    for index, candle in enumerate(candles):
        start = ORDINAL_ORIGIN + index * ORDINAL_STEP
        bid = market.OHLC(*(price / UNIT for price in (candle.open, candle.high, candle.low, candle.close)))
        bar = _ChartBar(start, start + ORDINAL_STEP, bid)
        slots.append(market.Slot(start, bar))
        points.append(engine.update(bar))
        projections.append(_projection(engine))
    closes = np.array([row.quote for row in candles], dtype=np.int64)
    return RangeTape(ticks, candles, closes, tuple(point.macd for point in points),
                     tuple(point.signal for point in points), tuple(projections),
                     _ChartTape(pair, 1, tuple(slots)), source_offset)


@dataclass(frozen=True, slots=True)
class Intent:
    quote: int
    price: int
    c_quote: int
    c_price: int
    c_macd: float | None = None
    main: float | None = None


@dataclass
class Episode:
    side: int
    a: int
    b: int
    a_bar: int
    b_bar: int
    a_known: int
    b_known: int
    end: int
    stop: int
    incoming: float | None
    recovered: float
    strict: Intent | None = None


def _closed_index(stamp: datetime) -> int:
    return (stamp - ORDINAL_ORIGIN) // ORDINAL_STEP - 1


def _allowed(tape: RangeTape, quote: int, first_ms: int) -> str | None:
    value = int(tape.ticks[quote, 0])
    if value < first_ms or np.searchsorted(tape.closes, quote, side="right") < WARMUP:
        return None
    day = timestamp(value)
    # Assign overlapping cases to New York before sampling.
    return next((window.name for window in reversed(LONDON_NEW_YORK) if window.contains(day)), None)


def episodes(tape: RangeTape, first_ms: int) -> list[Episode]:
    """Take watch births and retirements from the unchanged closed-bar detector."""
    result, live = [], {}
    def event_quote(event):
        return int(tape.closes[_closed_index(event.decision)])
    for quote, batch in groupby(watch_events(tape.detector, record_features=False), key=event_quote):
        last_bar = int(np.searchsorted(tape.closes, quote, side="right")) - 1
        for event in batch:
            if isinstance(event, WatchEnd):
                ended = live.pop(event.episode, None)
                if ended is not None:
                    ended.end = quote
                continue
            signal = event.signal
            if event.episode not in live:
                i, j = signal.first.ordinal - 1, signal.bounce.ordinal - 1
                a, b = tape.bars[i], tape.bars[j]
                first, reaction = (a.low, b.high) if signal.side == 1 else (a.high, b.low)
                recovered = max(signal.side * value for value in tape.macd[i + 1:j + 1])
                live[event.episode] = Episode(signal.side, first, reaction, i, j,
                                              int(tape.closes[_closed_index(event.a_available)]),
                                              int(tape.closes[_closed_index(event.b_available)]),
                                              len(tape.ticks), round(signal.stop * UNIT), signal.incoming_main, recovered)
                result.append(live[event.episode])
            row = live[event.episode]
            if (_closed_index(event.decision) != last_bar or row.strict is not None or not strict_policy(event)
                    or not _allowed(tape, quote, first_ms)):
                continue
            c = tape.bars[signal.retest.ordinal - 1]
            price = tape.bars[last_bar].close
            if in_band(row.side, price, row.a, row.b):
                extreme = c.low if row.side == 1 else c.high
                row.strict = Intent(quote, price, c.quote, extreme, signal.retest_main,
                                    tape.macd[last_bar] * row.side)
    return result


@dataclass(frozen=True, slots=True)
class Response:
    quote: int
    c: int
    in_entry_band: bool


def responses(bids, side: int, first: int, reaction: int,
              after_b: int, known: int, end: int):
    """Emit observed favorable steps with the C version then available."""
    c = after_b + int(np.argmin(side * bids[after_b:known+1]))
    low, previous = side * int(bids[c]), side * int(bids[known])
    span = side * (reaction - first)
    for i in range(known + 1, end):
        current = side * int(bids[i])
        if current < low or (current == low and previous > low):
            c, low = i, current
        if current > previous and 5 * (side * reaction - low) >= 2 * span:
            eligible = in_band(side, int(bids[i]), first, reaction)
            if low < side * first and current <= side * first:
                eligible = False
            yield Response(i, c, eligible)
        previous = current


@dataclass(frozen=True)
class Case:
    week: str
    session: str
    tape: RangeTape
    episode: Episode
    snapshot: Response
    price_intent: Intent | None
    macd_intent: Intent | None
    macd_reason: str


def case_for(tape: RangeTape, episode: Episode, week: str, first_ms: int) -> Case | None:
    if episode.end <= episode.b_known + 1:
        return None
    bids = tape.ticks[:, 1]
    snapshot = None
    price_intent = macd_intent = None
    reason = "NO_PRICE_OPPORTUNITY"
    first_c = min(episode.b_known, tape.bars[episode.b_bar].quote + 1)
    for step in responses(bids, episode.side, episode.a, episode.b,
                          first_c, episode.b_known, episode.end):
        session = _allowed(tape, step.quote, first_ms)
        if session is None:
            continue
        if snapshot is None:
            snapshot, mask_session = step, session
        if not step.in_entry_band:
            continue
        price_intent, macd_intent, reason = _first_intents(tape, episode, step)
        break
    if snapshot is None:
        return None
    return Case(week, mask_session, tape, episode, snapshot, price_intent, macd_intent, reason)


def _first_intents(tape: RangeTape, episode: Episode, step: Response):
    bids = tape.ticks[:, 1]
    close_count = int(np.searchsorted(tape.closes, step.quote, side="right"))
    c_count = int(np.searchsorted(tape.closes, step.c, side="right"))
    side = episode.side
    decision, c_bid = int(bids[step.quote]), int(bids[step.c])
    main = side * tape.preview(close_count, decision)
    before = side * tape.preview(close_count, int(bids[step.quote - 1]))
    retest = side * tape.preview(c_count, c_bid)
    attempt = Intent(step.quote, decision, step.c, c_bid, retest, main)
    incoming = episode.incoming
    if incoming is None or not isfinite(incoming):
        return attempt, None, "MISSING_DRIVE"
    if incoming >= 0 or episode.recovered <= incoming or retest <= incoming:
        return attempt, None, "NO_WEAKER_MACD"
    if main <= before:
        return attempt, None, "NO_PROVISIONAL_TURN"
    return attempt, attempt, "CONFIRMED"


@dataclass(frozen=True, slots=True)
class QuoteResult:
    status: str
    quote: int | None = None
    price: int | None = None
    bid: int | None = None
    ask: int | None = None


def execute(ticks: np.ndarray, episode: Episode, intent: Intent | None, latency_ms: int) -> QuoteResult:
    if latency_ms < 0:
        raise ValueError("Latency cannot be negative")
    if intent is None:
        return QuoteResult("NO_INTENT")
    at = int(ticks[intent.quote, 0])
    arrival = at + latency_ms
    i = max(intent.quote + 1, int(np.searchsorted(ticks[:, 0], arrival, side="left")))
    if i >= len(ticks):
        return QuoteResult("MISSING_LATER_QUOTE")
    stamp, bid, ask = (int(value) for value in ticks[i])
    entry, protection = (ask, bid) if episode.side == 1 else (bid, ask)
    if stamp - arrival > STALE_MS:
        status = "STALE_QUOTE"
    elif i > episode.end:
        status = "WATCH_ENDED_BEFORE_QUOTE"
    elif ask <= bid:
        status = "NONPOSITIVE_SPREAD"
    elif not entry_sessions(timestamp(at), timestamp(stamp)):
        status = "SESSION_CLOSED"
    elif episode.side * (protection - episode.stop) <= 0:
        status = "PROTECTION_ALREADY_TOUCHED"
    elif not in_band(episode.side, entry, episode.a, episode.b):
        status = "OUTSIDE_QUOTE_BAND"
    else:
        status = "ELIGIBLE_QUOTE"
    return QuoteResult(status, i, entry, bid, ask)
