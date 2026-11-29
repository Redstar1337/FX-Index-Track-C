"""Read only complete, original-vintage context at a Shopster decision."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby

from .adx import AdxTemaBands
from .sessions import LONDON_NEW_YORK
from .shopster import indicators, market
from .shopster_development import MINUTE, SIGNAL_FRAMES


CONTEXT_FEATURES = (
    "macd_level", "macd_change", "rads_level", "rads_gap", "ema174_distance", "tr5_tr20",
)
ANCHOR_FEATURES = (*CONTEXT_FEATURES, "rads_change", "adx14", "spread_tr20")
SESSIONS = ("London", "New York", "overlap", "outside")


def session_at(clock):
    names = [window.name for window in LONDON_NEW_YORK if window.contains(clock)]
    if not names:
        return "outside"
    return "overlap" if len(names) == 2 else names[0]


@dataclass(frozen=True, slots=True)
class Observation:
    end: datetime
    known_at: datetime | None
    status: str
    point: indicators.Point | None = None
    previous: indicators.Point | None = None
    valid_k: bool = False
    valid_d: bool = False
    previous_valid_k: bool = False
    adx14: float | None = None

    def block(self, decision, side, *, anchor=False):
        supported = self.status == "complete" and self.known_at <= decision
        names = ANCHOR_FEATURES if anchor else CONTEXT_FEATURES
        values = self._features(side) if supported else {}
        return {
            "expected_end": self.end,
            "source_end": self.end if self.known_at else None,
            "known_at": self.known_at,
            "age_seconds": int((decision - self.end).total_seconds()) if self.known_at else None,
            "segment_start": self.point.segment_from if supported else None,
            "status": self.status if supported or self.status != "complete" else "late",
            "values": {name: values.get(name) for name in names},
        }

    def _features(self, side):
        point, prior = self.point, self.previous
        scale = point.tr20
        bid, ask = point.bar.bid.close, point.bar.ask.close
        return {
            "macd_level": side * point.macd / scale if scale else None,
            "macd_change": side * (point.macd - prior.macd) / scale if scale and prior else None,
            "rads_level": side * (point.k - 50) / 100 if self.valid_k else None,
            "rads_gap": side * (point.k - point.d) / 100 if self.valid_d else None,
            "ema174_distance": side * (bid - point.ema174) / scale if scale and point.ordinal >= 174 else None,
            "tr5_tr20": point.compression,
            "rads_change": side * (point.k - prior.k) / 100 if self.valid_k and self.previous_valid_k else None,
            "adx14": self.adx14,
            "spread_tr20": (ask - bid) / scale if scale else None,
        }


def _bucket(start, members, frame):
    """Require every minute, including both edges of the scheduled bucket."""
    end = start + frame * MINUTE
    expected = tuple(start + index * MINUTE for index in range(frame))
    if tuple(slot.start for slot in members) != expected or any(slot.bar is None for slot in members):
        status = "scheduled_break" if any(slot.proved_gap for slot in members) else "missing_constituent"
        return end, None, status
    bars = tuple(slot.bar for slot in members)
    if any(bar.start != stamp or bar.end != stamp + MINUTE for stamp, bar in zip(expected, bars, strict=True)):
        raise ValueError("Minute evidence is off grid")
    known = max(bar.known_at for bar in bars)
    if known > end:
        return end, known, "late"
    if frame == 1:
        return end, bars[0], "complete"
    bar = market.Bar(
        start, end, known,
        market._aggregate(bar.bid for bar in bars), market._aggregate(bar.ask for bar in bars),
    )
    return end, bar, "complete"


def _history(slots, frame):
    engine, adx = indicators._Indicators(), AdxTemaBands()
    k_mask = deque(maxlen=4)
    previous = None
    for start, group in groupby(slots, key=lambda slot: market.period_start(slot.start, frame)):
        end, evidence, status = _bucket(start, tuple(group), frame)
        if previous is None or previous.bar.end != start:
            engine, adx = indicators._Indicators(), AdxTemaBands()
            k_mask.clear()
            previous = None
        if status != "complete":
            yield Observation(end, evidence, status)
            previous = None
            continue
        point = engine.update(evidence)
        bid = evidence.bid
        previous_valid = bool(k_mask and k_mask[-1])
        k_mask.append(point.k is not None and sum(engine.ranges) > 0)
        yield Observation(end, evidence.known_at, status, point, previous,
                          k_mask[-1], point.d is not None and all(k_mask), previous_valid,
                          adx.update(bid.high, bid.low, bid.close).adx14)
        previous = point


class ContextBook:
    def __init__(self, minutes):
        if minutes.minutes != 1:
            raise ValueError("Context requires a single instrument on the M1 grid")
        for left, right in zip(minutes.slots, minutes.slots[1:]):
            if right.start <= left.start:
                raise ValueError("Duplicate or disordered M1 slot")
        self.views = {frame: {row.end: row for row in _history(minutes.slots, frame)}
                      for frame in SIGNAL_FRAMES}

    def at(self, frame, clock):
        end = market.period_start(clock, frame)
        return self.views[frame].get(end, Observation(end, None, "missing_expected"))

    def blocks(self, frame, decision, side):
        return {str(cadence): self.at(cadence, decision).block(decision, side, anchor=cadence == frame)
                for cadence in SIGNAL_FRAMES}

    def require_anchor(self, frame, point):
        observed = self.at(frame, point.bar.end)
        actual = observed.point
        if (observed.status != "complete" or actual.bar.end != point.bar.end
                or (actual.bar.bid, actual.bar.ask, actual.bar.known_at, actual.ordinal, actual.macd, actual.tr20)
                != (point.bar.bid, point.bar.ask, point.bar.known_at, point.ordinal, point.macd, point.tr20)):
            raise ValueError("Completed context differs from the native anchor reading")
