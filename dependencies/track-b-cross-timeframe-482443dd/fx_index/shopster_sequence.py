"""Causal price compression, MACD release, and a failed recovery exit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import median


TAIL_BARS = 3


def material_reversals(values, step):
    """Count a direction change only after a move of the specified size."""
    direction, count = 0, 0
    low = high = values[0]
    for value in values[1:]:
        if direction == 0:
            low, high = min(low, value), max(high, value)
            if value - low >= step:
                direction, high = 1, value
            elif high - value >= step:
                direction, low = -1, value
        elif direction == 1:
            high = max(high, value)
            if high - value >= step:
                direction, low, count = -1, value, count + 1
        else:
            low = min(low, value)
            if value - low >= step:
                direction, high, count = 1, value, count + 1
    return count


@dataclass(frozen=True, slots=True)
class Sequence:
    setup_blockers: tuple[str, ...]
    release_blockers: tuple[str, ...] = ()
    approach: datetime | None = None
    first_momentum_low: datetime | None = None
    relief_momentum_high: datetime | None = None
    shelf_start: datetime | None = None
    box_low: float | None = None
    box_high: float | None = None
    drive_scale: float | None = None
    drive_efficiency: float | None = None
    reaction_scale: float | None = None
    momentum_drop: float | None = None
    relief_fraction: float | None = None
    retest_improvement: float | None = None
    shelf_momentum_fraction: float | None = None
    shelf_price_fraction: float | None = None
    retest_reversals: int | None = None
    release_step_fraction: float | None = None
    entry_main: float | None = None
    broke_box: bool = False

    @property
    def ready(self) -> bool:
        return not (self.setup_blockers or self.release_blockers)


def evaluate(points, approach, origin, reaction, retest, decision, side, tick):
    """Read the known path from the prior swing through the completed decision."""
    if approach is None or approach.ordinal - 1 not in points:
        return Sequence(("APPROACH_WARMUP",))
    scale = points[approach.ordinal - 1].tr20
    p, a, b, c, t = (item.ordinal for item in (approach, origin, reaction, retest, decision))
    if not scale or not p < a < b <= c <= t:
        return Sequence(("APPROACH_WARMUP",))
    if t - b <= TAIL_BARS or c == t:
        return Sequence(("RETEST_STILL_FORMING",))

    def close(item):
        return side * item.bar.bid.close

    def wick(item):
        bid = item.bar.bid
        return (bid.low, bid.high) if side == 1 else (-bid.high, -bid.low)

    drive_path = [points[i] for i in range(p, a + 1)]
    drive_closes = [close(item) for item in drive_path]
    distance = sum(abs(now - before) for before, now in zip(drive_closes, drive_closes[1:]))
    drive_efficiency = (drive_closes[0] - drive_closes[-1]) / distance if distance else 0.0
    first = min(drive_path, key=lambda item: side * item.macd)
    relief = max((points[i] for i in range(a + 1, b + 1)), key=lambda item: side * item.macd)
    m1 = side * first.macd
    drop = side * approach.macd - m1
    drive = wick(approach)[1] - wick(origin)[0]
    reaction_edge = wick(reaction)[1]
    bounce = reaction_edge - wick(origin)[0]
    if drop <= 0 or bounce <= 0:
        return Sequence(("NO_DIRECTIONAL_MACD_DRIVE",))

    before = [points[i] for i in range(b + 1, t)]
    tail = before[-TAIL_BARS:]
    before_main = [side * item.macd for item in before]
    tail_main = before_main[-TAIL_BARS:]
    box_low = min(wick(item)[0] for item in tail)
    box_high = max(wick(item)[1] for item in tail)
    width = box_high - box_low
    price_fraction = width / bounce
    momentum_fraction = (max(tail_main) - min(tail_main)) / drop
    improvement = (min(before_main) - m1) / drop
    relief_fraction = (side * relief.macd - m1) / drop
    reversals = material_reversals(before_main, .15 * drop)

    main = side * decision.macd
    release_step = main - tail_main[-1]
    local_step = median(abs(now - old) for old, now in zip(tail_main, tail_main[1:]))
    body = side * (decision.bar.bid.close - decision.bar.bid.open)
    end = close(decision)
    clearance = max(tick, .05 * scale)
    setup = tuple(reason for reason, passed in (
        ("WEAK_PRICE_DRIVE", drive >= 2 * scale and drive_efficiency >= .50),
        ("WEAK_MACD_DRIVE", m1 < 0 and drop >= .25 * scale),
        ("WEAK_REACTION", bounce >= scale and relief_fraction >= .35),
        ("SECOND_MACD_LEG_NOT_WEAKER", improvement >= .25),
        ("PRICE_BOX_NOT_COMPRESSED", 0 < price_fraction <= .75 and (reaction_edge - box_low) / bounce >= .61),
        ("OSCILLATING_RETEST", momentum_fraction <= .30 and reversals <= 2),
    ) if not passed)
    launch = tuple(reason for reason, passed in (
        ("NO_PRICE_RELEASE", body >= .25 * scale and end >= max(map(close, tail)) + clearance and end > close(retest)),
        ("NO_MACD_ACCELERATION", release_step >= max(.05 * drop, 1.5 * local_step)),
    ) if not passed)
    return Sequence(setup, launch, approach.bar.start, first.bar.start, relief.bar.start, tail[0].bar.start,
                    box_low, box_high, drive / scale, drive_efficiency, bounce / scale, drop, relief_fraction,
                    improvement, momentum_fraction, price_fraction, reversals, release_step / drop, main, end > box_high)


@dataclass(slots=True)
class FailedRecovery:
    """Watch a favorable MACD lobe against the fixed entry box."""

    side: int
    sequence: Sequence
    patience: tuple[float, float, float] = (.08, .25, .06)
    peak: float | None = None
    peak_at: datetime | None = None
    responded_at: datetime | None = None
    observed_at: datetime | None = None
    closing_macd: float | None = None
    closing_price: float | None = None

    def observe(self, held):
        shape = self.sequence
        if shape.momentum_drop is None:
            return None
        if self.side != held.side:
            raise ValueError("held side differs from the retest box")
        move = shape.momentum_drop
        close = self.side * held.point.bar.bid.close
        buffer = .20 * (shape.box_high - shape.box_low)
        if self.responded_at is None and close > shape.box_high + buffer:
            self.responded_at = held.point.bar.end
        if self.observed_at is not None:
            return None
        main = self.side * held.point.macd
        if self.peak is None or main > self.peak:
            self.peak = main
            self.peak_at = held.point.bar.end
        minimum, recovery, rollover = self.patience
        if (self.responded_at is not None or close < shape.box_low - buffer
                or held.units != 2 or held.reference_action is not None
                or self.peak < max(minimum * move, shape.entry_main + recovery * move)
                or self.peak - main < rollover * move
                or main >= self.side * held.prior.macd):
            return None
        self.observed_at = held.point.bar.end
        self.closing_macd = main
        self.closing_price = close
        return "CLOSE"
