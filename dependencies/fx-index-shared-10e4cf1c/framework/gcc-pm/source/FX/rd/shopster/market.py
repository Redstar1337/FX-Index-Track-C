"""Side-preserving bars and explicit scheduled execution clocks."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from math import isfinite
from typing import Literal

ENTRY_FRAMES = (1, 3, 5, 15, 30, 60, 120, 240, 1440)
CONTEXT_FRAME = dict(zip(ENTRY_FRAMES, (*ENTRY_FRAMES[1:], 10080)))
_MONDAY = datetime(1970, 1, 5, tzinfo=timezone.utc)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _utc(stamp: datetime) -> None:
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("expected a UTC timestamp")


def period_start(stamp: datetime, minutes: int) -> datetime:
    _utc(stamp)
    origin = _MONDAY if minutes == 10080 else _EPOCH
    width = timedelta(minutes=minutes)
    return origin + ((stamp - origin) // width) * width


@dataclass(frozen=True, slots=True)
class OHLC:
    open: float
    high: float
    low: float
    close: float

    def __post_init__(self) -> None:
        values = (self.open, self.high, self.low, self.close)
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("OHLC prices must be finite and positive")
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError("OHLC range does not contain open and close")


@dataclass(frozen=True, slots=True)
class USDConversion:
    """Exact modeled event marks for notional and signed quote cash flows."""

    event_at: datetime
    known_at: datetime
    base_bid: float
    base_ask: float
    quote_gain: float
    quote_loss: float

    def __post_init__(self) -> None:
        _utc(self.event_at)
        _utc(self.known_at)
        if self.known_at < self.event_at:
            raise ValueError("conversion evidence precedes the event")
        values = (self.base_bid, self.base_ask, self.quote_gain, self.quote_loss)
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("USD conversion marks must be finite and positive")
        if self.base_bid > self.base_ask or self.quote_gain > self.quote_loss:
            raise ValueError("crossed USD conversion marks")


@dataclass(frozen=True, slots=True)
class LevelMark:
    """Separately qualified quote facts for one intrabar exit event."""

    kind: Literal["STOP", "PROFIT"]
    side: int
    level: float
    event_at: datetime
    known_at: datetime
    spread: float | None = None
    conversion: USDConversion | None = None

    def __post_init__(self) -> None:
        _utc(self.event_at)
        _utc(self.known_at)
        if self.kind not in ("STOP", "PROFIT") or self.side not in (-1, 1):
            raise ValueError("invalid level mark identity")
        if not isfinite(self.level) or self.level <= 0 or self.known_at < self.event_at:
            raise ValueError("invalid intrabar price or evidence clock")
        if self.spread is not None and (not isfinite(self.spread) or self.spread < 0):
            raise ValueError("invalid intrabar spread")
        if self.conversion is not None and self.conversion.event_at != self.event_at:
            raise ValueError("conversion must match the intrabar event")


@dataclass(frozen=True, slots=True)
class StopRange:
    """Original paired opening prices and the adverse extrema on each side."""

    bid_open: Decimal
    bid_low: Decimal
    ask_open: Decimal
    ask_high: Decimal

    def __post_init__(self) -> None:
        prices = (self.bid_low, self.bid_open, self.ask_open, self.ask_high)
        if not all(isinstance(price, Decimal) and price.is_finite() and price > 0 for price in prices):
            raise ValueError("invalid native stop prices")
        if not self.bid_low <= self.bid_open <= self.ask_open <= self.ask_high:
            raise ValueError("invalid native stop range")


@dataclass(frozen=True, slots=True)
class Bar:
    start: datetime
    end: datetime
    known_at: datetime
    bid: OHLC
    ask: OHLC
    open_fill: bool = True
    open_conversion: USDConversion | None = None
    stop_conversion: USDConversion | None = None
    stop_spread: float | None = None
    bid_high_from: datetime | None = None
    bid_low_from: datetime | None = None
    level_marks: tuple[LevelMark, ...] = ()
    open_event_at: datetime | None = None
    stop_range: StopRange | None = None

    @property
    def opening_at(self) -> datetime:
        """Event time of the paired opens when supplied, otherwise the grid time."""
        return self.open_event_at or self.start

    def stop_hits(self, side: int, level: float, *, reference: bool = False) -> tuple[bool, bool]:
        """Report opening breach and any touch using the applicable price side."""
        if not reference and self.stop_range is not None:
            stop = Decimal(str(level))
            if side == 1:
                return self.stop_range.bid_open <= stop, self.stop_range.bid_low <= stop
            return self.stop_range.ask_open >= stop, self.stop_range.ask_high >= stop
        quotes = self.bid if reference or side == 1 else self.ask
        if side == 1:
            return quotes.open <= level, quotes.low <= level
        return quotes.open >= level, quotes.high >= level

    def __post_init__(self) -> None:
        for stamp in (self.start, self.end, self.known_at):
            _utc(stamp)
        if not self.start < self.end <= self.known_at:
            raise ValueError("bar evidence cannot precede its close")
        if self.bid.open > self.ask.open or self.bid.close > self.ask.close:
            raise ValueError("crossed paired opening or closing bar marks")
        if self.stop_range is not None:
            exact = self.stop_range
            if (float(exact.bid_open), float(exact.bid_low), float(exact.ask_open), float(exact.ask_high)) != (
                self.bid.open, self.bid.low, self.ask.open, self.ask.high,
            ):
                raise ValueError("native stop range differs from its bar")
        _utc(self.opening_at)
        if not self.start <= self.opening_at < self.end:
            raise ValueError("opening quote outside its bar")
        if self.open_conversion is not None and self.open_conversion.event_at != self.opening_at:
            raise ValueError("conversion must bind the exact opening event")
        if self.stop_conversion is not None and not self.opening_at <= self.stop_conversion.event_at < self.end:
            raise ValueError("conversion must bind this stop bar")
        if self.stop_spread is not None and (not isfinite(self.stop_spread) or self.stop_spread < 0):
            raise ValueError("invalid modeled stop spread")
        for origin in (self.bid_high_from, self.bid_low_from):
            if origin is not None:
                _utc(origin)
                if not self.opening_at <= origin < self.end:
                    raise ValueError("extreme origin outside its bar")
        keys = {(mark.kind, mark.side, mark.level) for mark in self.level_marks}
        if len(keys) != len(self.level_marks) or any(
            not self.opening_at <= mark.event_at < self.end for mark in self.level_marks
        ):
            raise ValueError("ambiguous or off-slot intrabar marks")


@dataclass(frozen=True, slots=True)
class Slot:
    """A scheduled bar. None denotes unresolved evidence for that exact slot."""

    start: datetime
    bar: Bar | None
    proved_gap: bool = False

    def __post_init__(self) -> None:
        if self.bar is not None and self.proved_gap:
            raise ValueError("an observed slot cannot be a proved gap")


@dataclass(frozen=True, slots=True)
class Tape:
    """Explicit coverage window and scheduled slots for one pair and cadence.

    The caller supplies the calendar and bars. Skipped slots are calendar
    closures. A missing expected observation must be represented by Slot(...,
    None). This type does not grant permission to read physical sources.
    """

    pair: str
    minutes: int
    start: datetime
    end: datetime
    slots: tuple[Slot, ...]
    stop_quote: Callable[[Bar, int, float], LevelMark | None] | None = field(default=None, repr=False)
    starts: tuple[datetime, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.pair) != 6 or not self.pair.isascii() or not self.pair.isalpha() or not self.pair.isupper():
            raise ValueError("expected a six-letter FX pair")
        if self.minutes not in (*ENTRY_FRAMES, 10080):
            raise ValueError("unsupported cadence")
        _utc(self.start)
        _utc(self.end)
        if self.start >= self.end:
            raise ValueError("empty tape coverage")
        if self.stop_quote is not None and not callable(self.stop_quote):
            raise ValueError("invalid stop quote resolver")
        width = timedelta(minutes=self.minutes)
        previous = self.start - width
        for slot in self.slots:
            if slot.start != period_start(slot.start, self.minutes):
                raise ValueError("misaligned scheduled slot")
            if not (previous + width <= slot.start and slot.start + width <= self.end):
                raise ValueError("out-of-order, duplicate, or out-of-coverage slot")
            if slot.bar is not None and (slot.bar.start != slot.start or slot.bar.end != slot.start + width):
                raise ValueError("bar associated with a different scheduled slot")
            previous = slot.start
        object.__setattr__(self, "starts", tuple(slot.start for slot in self.slots))

    def next_index(self, time: datetime, *, strictly_later: bool = True) -> int:
        _utc(time)
        after = bisect_right if strictly_later else bisect_left
        return after(self.starts, time)


def _aggregate(values: Iterable[OHLC]) -> OHLC:
    first, *rest = values
    return OHLC(
        first.open,
        max([first.high, *(value.high for value in rest)]),
        min([first.low, *(value.low for value in rest)]),
        (rest[-1] if rest else first).close,
    )


def eurgbp_open_conversion(eurgbp: Bar, eurusd: Bar, gbpusd: Bar) -> USDConversion:
    """Bind separate EURUSD notional and GBPUSD P&L marks at one opening."""
    if (
        eurusd.start != eurgbp.start or gbpusd.start != eurgbp.start
        or eurusd.end != eurgbp.end or gbpusd.end != eurgbp.end
        or eurusd.opening_at != eurgbp.opening_at or gbpusd.opening_at != eurgbp.opening_at
    ):
        raise ValueError("EURGBP conversion needs exact matching quote events")
    return USDConversion(
        eurgbp.opening_at, max(eurusd.known_at, gbpusd.known_at),
        eurusd.bid.open, eurusd.ask.open, gbpusd.bid.open, gbpusd.ask.open,
    )


def derive(tape: Tape, minutes: int) -> Tape:
    """Derive complete UTC buckets directly from a partitioning cadence."""
    if minutes == tape.minutes:
        return tape
    if minutes < tape.minutes or minutes % tape.minutes:
        raise ValueError("source cadence does not partition target boundaries")
    if minutes not in (*ENTRY_FRAMES, 10080):
        raise ValueError("unsupported target cadence")
    buckets: dict[datetime, list[Slot]] = {}
    for slot in tape.slots:
        buckets.setdefault(period_start(slot.start, minutes), []).append(slot)
    width = timedelta(minutes=minutes)
    derived = []
    for start, members in buckets.items():
        end = start + width
        if start < tape.start or end > tape.end:
            continue
        bars = [slot.bar for slot in members if slot.bar is not None]
        if len(bars) != len(members):
            gap = all(slot.bar is not None or slot.proved_gap for slot in members)
            derived.append(Slot(start, None, gap))
            continue
        high = max(bars, key=lambda bar: bar.bid.high)
        low = min(bars, key=lambda bar: bar.bid.low)
        opens_on_grid = bars[0].start == start
        derived.append(Slot(start, Bar(
            start, end, max(end, *(bar.known_at for bar in bars)),
            _aggregate(bar.bid for bar in bars), _aggregate(bar.ask for bar in bars),
            open_fill=opens_on_grid and bars[0].open_fill,
            open_conversion=bars[0].open_conversion if opens_on_grid else None,
            open_event_at=bars[0].open_event_at if opens_on_grid else None,
            bid_high_from=high.bid_high_from or high.opening_at,
            bid_low_from=low.bid_low_from or low.opening_at,
        )))
    return Tape(tape.pair, minutes, tape.start, tape.end, tuple(derived))
