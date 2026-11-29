"""Point-in-time translation of the Shopster Pine indicator and FX scaling."""

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import log
from statistics import fmean, pstdev

from .market import Bar, Slot


class _Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1 - self.alpha) * self.value
        return self.value


class _CorrectedEma:
    def __init__(self, length: int, correction: float) -> None:
        self.first = _Ema(length)
        self.second = _Ema(length)
        self.correction = correction

    def update(self, value: float) -> float:
        first = self.first.update(value)
        return first + self.correction * (first - self.second.update(first))


class _T3:
    def __init__(self) -> None:
        self.stages = tuple(_CorrectedEma(5, 0.63) for _ in range(3))

    def update(self, value: float) -> float:
        for stage in self.stages:
            value = stage.update(value)
        return value


@dataclass(frozen=True, slots=True)
class Point:
    bar: Bar
    ordinal: int
    macd: float
    signal: float
    k: float | None
    d: float | None
    ema20: float
    ema50: float
    ema174: float
    wilder14: float | None
    tr20: float | None
    compression: float | None
    log_return: float | None
    vol20: float | None
    segment_from: datetime
    ema89: float | None = None
    ema729: float | None = None

    @property
    def pressure(self) -> float:
        return self.macd - self.signal


class _Indicators:
    def __init__(self) -> None:
        self.count = 0
        self.fast = _CorrectedEma(12, 1)
        self.slow = _CorrectedEma(24, 1)
        self.signal = _CorrectedEma(9, 1)
        self.ema20, self.ema50, self.ema89, self.ema174, self.ema729 = (
            _Ema(length) for length in (20, 50, 89, 174, 729)
        )
        self.k_filter = _T3()
        self.d_filter = _T3()
        self.closes: deque[float] = deque(maxlen=21)
        self.distances: deque[float] = deque(maxlen=3)
        self.ranges: deque[float] = deque(maxlen=3)
        self.slowed_k: deque[float] = deque(maxlen=4)
        self.ranges20: deque[float] = deque(maxlen=20)
        self.returns20: deque[float] = deque(maxlen=20)
        self.wilder14: float | None = None
        self.segment_from: datetime | None = None

    def update(self, bar: Bar) -> Point:
        bid = bar.bid
        previous_close = self.closes[-1] if self.closes else None
        if previous_close is None:
            tr = bid.high - bid.low
            return1 = None
            self.segment_from = bar.start
        else:
            tr = max(bid.high - bid.low, abs(bid.high - previous_close), abs(bid.low - previous_close))
            return1 = log(bid.close) - log(previous_close)
            self.returns20.append(return1)
        self.closes.append(bid.close)
        self.ranges20.append(tr)
        self.count += 1
        if self.count == 14:
            self.wilder14 = fmean(self.ranges20)
        elif self.wilder14 is not None:
            self.wilder14 = (13 * self.wilder14 + tr) / 14
        tr20 = fmean(self.ranges20) if self.count >= 21 else None
        compression = fmean(tuple(self.ranges20)[-5:]) / tr20 if tr20 else None

        if len(self.closes) == 21:
            lo = min(self.closes)
            self.distances.append(bid.close - lo)
            self.ranges.append(max(self.closes) - lo)
        k_ready = self.count >= 23
        range_sum = sum(self.ranges)
        slowed = (100.0 * sum(self.distances) / range_sum if range_sum else 100.0) if k_ready else 0.0
        self.slowed_k.append(slowed)
        d_ready = self.count >= 26
        weighted = sum(weight * sample for weight, sample in enumerate(self.slowed_k, 1)) / 10 if d_ready else 0.0
        k = self.k_filter.update(slowed)
        d = self.d_filter.update(weighted)
        macd = self.fast.update(bid.close) - self.slow.update(bid.close)
        ema89 = self.ema89.update(bid.close)
        ema729 = self.ema729.update(bid.close)
        return Point(
            bar, self.count, macd, self.signal.update(macd),
            k if k_ready else None, d if d_ready else None,
            self.ema20.update(bid.close), self.ema50.update(bid.close), self.ema174.update(bid.close),
            self.wilder14, tr20, compression, return1,
            pstdev(self.returns20) if len(self.returns20) == 20 else None,
            self.segment_from,
            ema89=ema89 if self.count >= 89 else None,
            ema729=ema729 if self.count >= 729 else None,
        )


@dataclass(frozen=True, slots=True)
class Snapshot:
    decision: datetime
    point: Point | None
    updates: tuple[Point, ...]
    reset: bool


def snapshots(slots: Iterable[Slot], minutes: int) -> Iterator[Snapshot]:
    """Warm on the original order, withholding outputs behind unknown history."""
    engine = _Indicators()
    pending: deque[Bar] = deque()
    blocked = False
    width = timedelta(minutes=minutes)
    for slot in slots:
        decision = slot.start + width
        if slot.proved_gap:
            engine = _Indicators()
            pending.clear()
            blocked = False
            yield Snapshot(decision, None, (), True)
            continue
        if slot.bar is None:
            pending.clear()
            blocked = True
        if blocked:
            yield Snapshot(decision, None, (), False)
            continue
        pending.append(slot.bar)
        updates = []
        while pending and pending[0].known_at <= decision:
            updates.append(engine.update(pending.popleft()))
        point = updates[-1] if updates and updates[-1].bar.end == decision else None
        yield Snapshot(decision, point, tuple(updates), False)


def ols5(values: tuple[float, ...]) -> float | None:
    if len(values) != 5:
        return None
    return sum(weight * value for weight, value in zip((-2, -1, 0, 1, 2), values)) / 10
