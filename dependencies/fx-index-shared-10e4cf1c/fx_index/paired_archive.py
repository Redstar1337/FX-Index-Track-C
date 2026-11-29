"""Stream the existing paired archives on their declared replay clocks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from . import cfd_quotes, shopster_cfd
from .shopster import market
from .shopster_development import BEGIN, COLUMNS, MINUTE, MINUTE_MS, _clock, _ms, _schedule


def _tape(pair, parts, missing, cfd):
    slots = []
    for part in parts:
        for row in zip(*part, strict=True):
            stamp = _clock(row[0])
            close = stamp + MINUTE
            if cfd:
                prices = row[1:9]
                options = dict(open_fill=prices[4] > prices[0])
            else:
                opening, low, high = map(_clock, row[1:4])
                prices = row[4:12]
                options = dict(open_event_at=opening, bid_low_from=low, bid_high_from=high)
            bar = market.Bar(stamp, close, close, market.OHLC(*map(float, prices[:4])),
                             market.OHLC(*map(float, prices[4:])), **options)
            slots.append(market.Slot(stamp, bar))
    if missing is not None:
        slots.append(market.Slot(_clock(missing), None))
    if cfd:
        return shopster_cfd.Tape(pair, 1, tuple(slots))
    return market.Tape(pair, 1, slots[0].start, slots[-1].start + MINUTE, tuple(slots))


def segments(pair: str, source: Path, start: datetime, end: datetime, coverage: dict,
             *, batch_size: int = 16384):
    import numpy as np
    import pyarrow.parquet as pq

    cfd = pair in cfd_quotes.PROXIES
    columns = cfd_quotes.COLUMNS if cfd else COLUMNS
    begin, scope, limit = _ms(cfd_quotes.BEGIN if cfd else BEGIN), _ms(start), _ms(end)
    schedule = None if cfd else _schedule(end, np)
    coverage["longest_usable_span_minutes"] = 0
    if cfd:
        coverage.update(observed_paired_minutes=0, positive_open_spread_minutes=0)
    else:
        scheduled = len(schedule) - int(schedule.searchsorted(scope))
        coverage.update(scheduled_minutes=scheduled, observed_scheduled_minutes=0, off_schedule_minutes=0,
                        conflicting_minutes=0, missing_minutes=scheduled)

    def finish(parts, size, last_key, last_minute):
        if size < 21 or last_minute < scope:
            return None
        coverage["longest_usable_span_minutes"] = max(coverage["longest_usable_span_minutes"], size)
        if cfd:
            successor = last_minute + MINUTE_MS
            missing = successor if successor < limit else None
        else:
            missing = int(schedule[last_key + 1]) if last_key + 1 < len(schedule) else None
        return _tape(pair, parts, missing, cfd)

    parts, size, last_key, last_minute = [], 0, None, None
    previous = None
    for batch in pq.ParquetFile(source).iter_batches(batch_size=batch_size, columns=list(columns), use_threads=False):
        if any(column.null_count for column in batch.columns):
            raise ValueError("paired archive contains unavailable operands")
        values = tuple(column.to_numpy(zero_copy_only=False) for column in batch.columns)
        clock = values[0]
        if not len(clock):
            continue
        if ((previous is not None and clock[0] <= previous) or np.any(clock % MINUTE_MS)
                or np.any(clock[1:] <= clock[:-1])):
            raise ValueError("archive minutes must be strictly increasing on the UTC grid")
        previous = clock[-1]
        if clock[0] >= limit:
            break
        valid = (clock >= begin) & (clock < limit)
        in_scope = valid & (clock >= scope)
        if cfd:
            key = clock // MINUTE_MS
            coverage["observed_paired_minutes"] += int(np.count_nonzero(in_scope))
            coverage["positive_open_spread_minutes"] += int(np.count_nonzero(in_scope & (values[5] > values[1])))
        else:
            key = np.minimum(schedule.searchsorted(clock), len(schedule) - 1)
            on_schedule = schedule[key] == clock
            present = int(np.count_nonzero(in_scope & on_schedule))
            coverage["observed_scheduled_minutes"] += present
            coverage["missing_minutes"] -= present
            coverage["off_schedule_minutes"] += int(np.count_nonzero(in_scope & ~on_schedule))
            coverage["conflicting_minutes"] += int(np.count_nonzero(in_scope & on_schedule & values[-1]))
            valid &= on_schedule & ~values[-1]
        selected = np.flatnonzero(valid)
        keys = key[selected]
        for group in np.split(np.arange(len(selected)), np.flatnonzero(np.diff(keys) != 1) + 1):
            if not len(group):
                continue
            first, last = int(keys[group[0]]), int(keys[group[-1]])
            if last_key is not None and first != last_key + 1:
                tape = finish(parts, size, last_key, last_minute)
                if tape is not None:
                    yield tape
                parts, size = [], 0
            indices = selected[group]
            parts.append(tuple(column[indices] for column in values))
            size += len(group)
            last_key, last_minute = last, int(clock[indices[-1]])
    if last_key is not None:
        tape = finish(parts, size, last_key, last_minute)
        if tape is not None:
            yield tape
