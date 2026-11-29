"""Supply observed paired CFD candles to the shared Shopster replay."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path

from .cfd_quotes import COLUMNS
from .shopster import market


MINUTE = timedelta(minutes=1)
MINUTE_MS = 60_000
CALENDAR = "observed paired UTC minutes, reset at unavailable minutes"


@dataclass(frozen=True, slots=True)
class Tape:
    pair: str
    minutes: int
    slots: tuple[market.Slot, ...]
    starts: tuple[datetime, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "starts", tuple(slot.start for slot in self.slots))

    def next_index(self, stamp: datetime) -> int:
        return bisect_right(self.starts, stamp)


def derive(tape: Tape, minutes: int) -> Tape:
    if minutes == tape.minutes:
        return tape
    if tape.minutes != 1 or minutes not in market.ENTRY_FRAMES:
        raise ValueError("expected paired minute data and a supported signal frame")
    width = timedelta(minutes=minutes)
    slots = []
    for start, group in groupby(tape.slots, key=lambda slot: market.period_start(slot.start, minutes)):
        members = tuple(group)
        if len(members) != minutes:
            continue
        bars = [slot.bar for slot in members if slot.bar is not None]
        if len(bars) != minutes:
            slots.append(market.Slot(start, None))
            continue
        end = start + width
        slots.append(market.Slot(start, market.Bar(
            start, end, end, market._aggregate(bar.bid for bar in bars), market._aggregate(bar.ask for bar in bars),
            open_fill=bars[0].open_fill,
        )))
    return Tape(tape.pair, minutes, tuple(slots))


def _ms(stamp: datetime) -> int:
    return round(stamp.timestamp() * 1000)


def _utc(ms: int) -> datetime:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc)


def segments(pair: str, source: Path, start: datetime, end: datetime, coverage: dict) -> Iterator[Tape]:
    import numpy as np
    import pyarrow.parquet as pq

    data = pq.read_table(source, columns=list(COLUMNS), use_threads=False,
                         filters=[("minute_ms", "<", _ms(end))]).combine_chunks()
    if any(data[name].null_count for name in COLUMNS):
        raise ValueError("CFD quotes contain unavailable operands")
    clock = data["minute_ms"].to_numpy()
    if not len(clock) or np.any(clock % MINUTE_MS) or np.any(clock[1:] <= clock[:-1]):
        raise ValueError("expected strictly ascending UTC minute observations")
    scope_start = _ms(start)
    first = int(clock.searchsorted(scope_start))
    prices = tuple(data[name].to_numpy() for name in COLUMNS[1:])
    quoted_open = prices[4] > prices[0]
    coverage.update(observed_paired_minutes=len(clock) - first,
                    positive_open_spread_minutes=int(np.count_nonzero(quoted_open[first:])),
                    longest_usable_span_minutes=0)
    boundaries = np.r_[0, np.flatnonzero(np.diff(clock) != MINUTE_MS) + 1, len(clock)]
    for low, high in zip(boundaries, boundaries[1:]):
        if high - low < 21 or clock[high - 1] < scope_start:
            continue
        coverage["longest_usable_span_minutes"] = max(coverage["longest_usable_span_minutes"], int(high - low))
        slots = []
        for index in range(int(low), int(high)):
            stamp = _utc(clock[index])
            close = stamp + MINUTE
            values = [float(column[index]) for column in prices]
            slots.append(market.Slot(stamp, market.Bar(
                stamp, close, close, market.OHLC(*values[:4]), market.OHLC(*values[4:]),
                open_fill=bool(quoted_open[index]),
            )))
        next_minute = slots[-1].start + MINUTE
        if next_minute < end:
            slots.append(market.Slot(next_minute, None))
        yield Tape(pair, 1, tuple(slots))
