"""Build causal bars directly from observed UTC minute records."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from math import isfinite


MINUTE = timedelta(minutes=1)
FRAME_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "3h": 180, "4h": 240, "6h": 360,
    "8h": 480, "12h": 720, "1D": None,
}


class PriceRole(StrEnum):
    BID = "bid"
    ASK = "ask"
    TRADE = "trade"
    EVENT_MID = "event_mid"


def _require_utc(stamp: datetime) -> None:
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("expected an explicit UTC timestamp")


def _require_minute(stamp: datetime) -> None:
    _require_utc(stamp)
    if stamp.second or stamp.microsecond:
        raise ValueError("expected a whole-minute boundary")


@dataclass(frozen=True, slots=True)
class OHLC:
    open: float
    high: float
    low: float
    close: float

    def __post_init__(self) -> None:
        values = (self.open, self.high, self.low, self.close)
        if not all(map(isfinite, values)) or self.low != min(values) or self.high != max(values):
            raise ValueError("invalid OHLC")


@dataclass(frozen=True, slots=True)
class Minute:
    start: datetime
    known_at: datetime
    price: OHLC

    def __post_init__(self) -> None:
        _require_minute(self.start)
        _require_utc(self.known_at)
        if self.known_at < self.start + MINUTE:
            raise ValueError("minute cannot be known before it closes")


@dataclass(frozen=True, slots=True)
class Segment:
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _require_minute(self.start)
        _require_minute(self.end)
        if self.start >= self.end:
            raise ValueError("empty trading segment")

    @property
    def count(self) -> int:
        return (self.end - self.start) // MINUTE


@dataclass(frozen=True, slots=True)
class TradingDay:
    date: date
    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        if not self.segments or any(a.end > b.start for a, b in zip(self.segments, self.segments[1:])):
            raise ValueError("trading day requires ordered nonoverlapping segments")


@dataclass(frozen=True, slots=True)
class Bar:
    instrument: str
    role: PriceRole
    frame: str
    trading_date: date
    start: datetime
    end: datetime
    known_at: datetime | None
    scheduled_minutes: int
    observed_minutes: int
    price: OHLC | None


def _windows(day: TradingDay, size: int | None) -> Iterator[tuple[Segment, ...]]:
    if size is None:
        yield day.segments
        return
    width = size * MINUTE
    for segment in day.segments:
        start = segment.start
        while start < segment.end:
            end = min(start + width, segment.end)
            yield (Segment(start, end),)
            start = end


def _build_day(
    day: TradingDay,
    minutes: dict[datetime, Minute],
    instrument: str,
    role: PriceRole,
    frames: tuple[str, ...],
    as_of: datetime | None,
) -> Iterator[Bar]:
    for frame in frames:
        for window in _windows(day, FRAME_MINUTES[frame]):
            start, end = window[0].start, window[-1].end
            if as_of is not None and end > as_of:
                break
            covered = []
            scheduled = 0
            for segment in window:
                scheduled += segment.count
                for i in range(segment.count):
                    minute = minutes.get(segment.start + i * MINUTE)
                    if minute is not None and (as_of is None or minute.known_at <= as_of):
                        covered.append(minute)
            price, known_at = None, None
            if len(covered) == scheduled:
                price = OHLC(covered[0].price.open, max(m.price.high for m in covered),
                             min(m.price.low for m in covered), covered[-1].price.close)
                known_at = max(end, max(m.known_at for m in covered))
            yield Bar(instrument, role, frame, day.date, start, end, known_at, scheduled, len(covered), price)


def build_bars(
    minutes: Iterable[Minute],
    calendar: Iterable[TradingDay],
    *,
    instrument: str,
    role: PriceRole,
    frames: tuple[str, ...] = tuple(FRAME_MINUTES),
    as_of: datetime | None = None,
) -> Iterator[Bar]:
    """Store one trading day at a time and retain unsupported buckets."""
    if not instrument or not frames or not set(frames) <= FRAME_MINUTES.keys() or len(set(frames)) != len(frames):
        raise ValueError("expected an instrument and unique supported frames")
    if as_of is not None:
        _require_utc(as_of)
    rows = iter(minutes)
    pending = next(rows, None)
    previous_day = None
    for day in calendar:
        if previous_day is not None and (day.date <= previous_day.date
                                         or day.segments[0].start < previous_day.segments[-1].end):
            raise ValueError("trading dates and sessions must be ordered")
        previous_day = day
        if as_of is not None and day.segments[0].start >= as_of:
            break
        known = {}
        until = day.segments[-1].end if as_of is None else min(day.segments[-1].end, as_of)
        segment_index = 0
        while pending is not None and pending.start < until:
            while pending.start >= day.segments[segment_index].end:
                segment_index += 1
            if pending.start < day.segments[segment_index].start:
                raise ValueError(f"minute outside calendar at {pending.start.isoformat()}")
            known[pending.start] = pending
            following = next(rows, None)
            if following is not None and following.start <= pending.start:
                raise ValueError("minutes must be strictly increasing")
            pending = following
        yield from _build_day(day, known, instrument, role, frames, as_of)
    if pending is not None and (as_of is None or pending.start < as_of):
        raise ValueError(f"unassigned minute at {pending.start.isoformat()}")
