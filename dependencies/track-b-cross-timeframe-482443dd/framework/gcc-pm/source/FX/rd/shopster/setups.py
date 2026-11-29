"""Shopster parent truth and the fixed LTF and completed-HTF feature menus."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from math import log

from .expansion import FIB_FEATURES, ExpansionBasis, round_to_tick
from .indicators import Point, ols5, snapshots
from .market import CONTEXT_FRAME, Tape

LTF = (
    "macd_tr20", "signal_tr20", "gap_tr20", "macd_d1_tr20", "signal_d1_tr20",
    "macd_ols5_tr20", "macd_curvature_tr20", "ema174_ols5_tr20", "ema174_curvature_tr20",
    "close_from_swing_tr20", "close_from_stop_tr20", "close_from_ema174_tr20",
    "price_divergence_tr20", "macd_divergence_tr20", "fib_depth", "retest_age",
    "signed_k", "signed_d", "rads_gap", "rads_turn", "rads_cross", "rads_release", "rads_extreme_age",
    "signed_return", "range_tr20", "vol20", "tr5_tr20", "spread_tr20", "utc_minute", "log_frame_minutes",
    "price_ols5_tr20", "opposing_macd_rise_stall_tr20", "opposing_macd_level_stall_tr20",
    "opposing_macd_zero_cross_stall", "confirmed_hidden_divergence",
    "close_from_ema89_tr20", "close_from_ema729_tr20", "retest_ema174_stretch_tr20",
    "rads_cross_against", "rads_retest_k_delta",
    "rads_regular_divergence", "rads_hidden_divergence",
    "opposing_rads_regular_divergence", "opposing_rads_hidden_divergence",
)
HTF = (
    "higher_macd_tr20", "higher_gap_tr20", "higher_macd_d1_tr20", "higher_ema20_50_tr20",
    "higher_close_from_ema89_tr20", "higher_close_from_ema174_tr20", "higher_close_from_ema729_tr20",
    "higher_signed_k", "higher_signed_d", "higher_rads_gap", "higher_rads_cross_direction",
    "higher_age",
)
HELD = ("elapsed_bars", "favorable_so_far_tr20", "adverse_so_far_tr20", "remaining_fraction", *FIB_FEATURES)
RadsDivergence = tuple[float | None, float | None, float | None, float | None]


@dataclass(frozen=True, slots=True)
class Geometry:
    first: Point
    adverse: Point
    stop: float
    depth: float
    expansion: ExpansionBasis | None = None


@dataclass(frozen=True, slots=True)
class State:
    pair: str
    frame: int
    side: int
    decision: datetime
    point: Point | None
    episode: str | None
    anchor: str | None
    stop: float | None
    target: float | None  # Legacy stored EMA target.
    triggered: bool
    zero_comparator: bool
    ltf: tuple[float | None, ...] | None
    htf: tuple[float | None, ...] | None
    history: tuple[Point, ...] = ()
    geometry: Geometry | None = None
    rads_extreme: int = 0
    hidden_swing: float | None = None
    rads_divergence: RadsDivergence = (None, None, None, None)

    @property
    def identity(self) -> str:
        return f"{self.pair}/{self.frame}/{self.side}/{self.decision.isoformat()}"

    @property
    def eligible(self) -> bool:
        return self.stop is not None and self.ltf is not None


def _adverse(point: Point, side: int) -> float:
    return point.bar.bid.low if side == 1 else -point.bar.bid.high


def _confirmed_turn(history: tuple[Point, ...], side: int) -> bool:
    """The middle wick is the rightmost extreme of seven published bars."""
    value = _adverse(history[3], side)
    return (value <= min(_adverse(row, side) for row in history[:3])
            and value < min(_adverse(row, side) for row in history[4:]))


def _difference(value: float | None, prior: float | None) -> float | None:
    return None if value is None or prior is None else value - prior


def _signed(value: float | None, side: int) -> float | None:
    return None if value is None else side * value


def _rads_cross(previous_gap: float | None, gap: float | None) -> float | None:
    if previous_gap is None or gap is None:
        return None
    if previous_gap <= 0 < gap:
        return 1.0
    if previous_gap >= 0 > gap:
        return -1.0
    return 0.0


def _rads_release(previous: Point, point: Point, side: int) -> bool | None:
    if previous.k is None or point.k is None:
        return None
    level = 20 if side == 1 else 80
    return side * (previous.k - level) <= 0 < side * (point.k - level)


@dataclass(slots=True)
class _Retest:
    first: Point
    middle: Point
    adverse: Point
    setup_ordinal: int = 0
    stop: float | None = None
    stopped: bool = False
    sent_release: bool = False
    sent_zero: bool = False


class _Swings:
    def __init__(self, side: int) -> None:
        self.side = side
        self.window: deque[Point] = deque(maxlen=7)
        self.last_swing: Point | None = None
        self.previous_swing: Point | None = None
        self.retest: _Retest | None = None
        self.last_extreme = 0
        self.rads_divergence: tuple[float | None, float | None] = (None, None)

    def update(self, point: Point) -> None:
        side = self.side
        self.window.append(point)
        if point.k is not None and side * (point.k - (20 if side == 1 else 80)) <= 0:
            self.last_extreme = point.ordinal
        if len(self.window) < 7:
            return
        history = tuple(self.window)
        middle = history[3]
        if _confirmed_turn(history, side):
            self.previous_swing = self.last_swing
            self.last_swing = middle
            self.rads_divergence = self._rads_swing()
        first = self.last_swing
        if first is not None and first.ordinal < middle.ordinal and _confirmed_turn(history, -side):
            extreme = min(history[4:], key=lambda row: (_adverse(row, side), -row.ordinal))
            self.retest = _Retest(first, middle, extreme)
        retest = self.retest
        if retest is None:
            return
        if _adverse(point, side) <= _adverse(retest.adverse, side):
            retest.adverse = point
        if retest.stop is not None and (
            point.ordinal - retest.setup_ordinal > 8
            or _adverse(point, side) <= side * retest.stop
        ):
            retest.stopped = True

    def hidden_divergence(self) -> float | None:
        first, second = self.previous_swing, self.last_swing
        if first is None or second is None or first.ordinal < 25:
            return None
        side = self.side
        return float(_adverse(second, side) > _adverse(first, side) and side * (second.macd - first.macd) < 0)

    def _rads_swing(self) -> tuple[float | None, float | None]:
        first, second = self.previous_swing, self.last_swing
        if first is None or second is None or first.k is None or second.k is None:
            return None, None
        side = self.side
        price_delta = _adverse(second, side) - _adverse(first, side)
        k_delta = side * (second.k - first.k)
        return float(price_delta <= 0 and k_delta > 0), float(price_delta > 0 and k_delta < 0)

    def qualify(self, point: Point, pip: float, tick: float) -> tuple[_Retest, float, float] | None:
        retest = self.retest
        if retest is None or retest.stopped:
            return None
        side = self.side
        first, middle, extreme = retest.first, retest.middle, retest.adverse
        peak = -_adverse(middle, -side)
        size = peak - _adverse(first, side)
        if point.ordinal - first.ordinal > 60 or size <= 0:
            self.retest = None
            return None
        depth = (peak - _adverse(extreme, side)) / size
        if depth > 1.08:
            self.retest = None
            return None
        if (
            depth < 0.62 or extreme.ordinal - first.ordinal < 7
            or point.ordinal - extreme.ordinal > 8 or middle.wilder14 is None or extreme.wilder14 is None
            or size < max(3 * pip, middle.wilder14)
            or side * first.macd >= 0 or side * (extreme.macd - first.macd) <= 0
        ):
            return None
        if retest.stop is None:
            stop_offset = max(tick, 0.10 * extreme.wilder14)
            retest.stop = round_to_tick(side * (min(_adverse(first, side), _adverse(extreme, side)) - stop_offset), tick)
            retest.setup_ordinal = point.ordinal
        if _adverse(point, side) <= side * retest.stop:
            retest.stopped = True
            return None
        return retest, depth, size


def _ema_distances(point: Point, scale: float) -> tuple[float | None, ...]:
    close = point.bar.bid.close
    levels = (point.ema89, point.ema174 if point.ordinal >= 174 else None, point.ema729)
    return tuple(None if level is None else (close - level) / scale for level in levels)


def _higher_rows(tape: Tape) -> Iterator[tuple[datetime, tuple[float | None, ...] | None]]:
    prior = None
    for snapshot in snapshots(tape.slots, tape.minutes):
        point = snapshot.point
        context = None
        if point is not None and prior is not None and point.tr20 and point.ordinal >= 25:
            scale = point.tr20
            gap = _difference(point.k, point.d)
            context = (point.macd / scale, point.pressure / scale,
                       (point.macd - prior.macd) / scale, (point.ema20 - point.ema50) / scale,
                       *_ema_distances(point, scale), _difference(point.k, 50), _difference(point.d, 50),
                       gap, _rads_cross(_difference(prior.k, prior.d), gap))
        yield snapshot.decision, context
        prior = point


def _feature_ready(point: Point, history: tuple[Point, ...]) -> bool:
    return len(history) == 6 and bool(point.tr20)


def _features(
    point: Point, history: tuple[Point, ...], side: int, frame: int, retest: Geometry,
    extreme_ordinal: int, hidden_swing: float | None,
    rads_divergence: RadsDivergence = (None, None, None, None),
) -> tuple[float | None, ...] | None:
    if not _feature_ready(point, history):
        return None
    prior = history[-2]
    scale = point.tr20
    macd = tuple(row.macd for row in history)
    macd_fit, prior_macd_fit = ols5(macd[1:]), ols5(macd[:5])
    ema_slope, ema_curvature = None, None
    if history[0].ordinal >= 174:
        ema = tuple(row.ema174 for row in history)
        ema_slope = side * ols5(ema[1:]) / scale
        ema_curvature = ema_slope - side * ols5(ema[:5]) / scale
    first, extreme = retest.first, retest.adverse
    bid = point.bar.bid
    ema89, ema174, ema729 = (None if distance is None else side * distance
                            for distance in _ema_distances(point, scale))
    stretch = ((side * extreme.ema174 - _adverse(extreme, side)) / scale
               if extreme.ordinal >= 174 else None)
    price_slope = side * ols5(tuple(row.bar.bid.close - bid.close for row in history[1:])) / scale
    opposing_level = -side * point.macd
    opposing_zero_cross = -side * prior.macd <= 0 < opposing_level
    opposing_price_slope = max(0.0, -price_slope)
    opposing_price_move = max(0.0, -side * (bid.close - history[1].bar.bid.close) / scale)
    rads_gap = _difference(point.k, point.d)
    rads_cross = _signed(_rads_cross(_difference(prior.k, prior.d), rads_gap), side)
    release = _rads_release(prior, point, side)
    return (
        side * point.macd / scale, side * point.signal / scale, side * point.pressure / scale,
        side * (point.macd - prior.macd) / scale, side * (point.signal - prior.signal) / scale,
        side * macd_fit / scale, side * (macd_fit - prior_macd_fit) / scale,
        ema_slope, ema_curvature,
        (side * bid.close - _adverse(first, side)) / scale,
        side * (bid.close - retest.stop) / scale, ema174,
        (_adverse(extreme, side) - _adverse(first, side)) / scale,
        side * (extreme.macd - first.macd) / scale, retest.depth, float(point.ordinal - extreme.ordinal),
        _signed(_difference(point.k, 50), side), _signed(_difference(point.d, 50), side),
        _signed(rads_gap, side), _signed(_difference(point.k, prior.k), side),
        None if rads_cross is None else float(rads_cross > 0), None if release is None else float(release),
        float(point.ordinal - extreme_ordinal) if extreme_ordinal >= first.ordinal else None,
        side * point.log_return, (bid.high - bid.low) / scale,
        point.vol20, point.compression, (point.bar.ask.close - bid.close) / scale,
        float(point.bar.end.hour * 60 + point.bar.end.minute), log(frame),
        price_slope, max(0.0, -side * macd_fit / scale - opposing_price_slope),
        max(0.0, opposing_level / scale - opposing_price_move),
        float(opposing_zero_cross and side * (bid.close - prior.bar.bid.close) >= 0),
        hidden_swing, ema89, ema729, stretch,
        None if rads_cross is None else float(rads_cross < 0),
        _signed(_difference(extreme.k, first.k), side), *rads_divergence,
    )


def states(tape: Tape, higher: Tape | None = None, *, pip: float, tick: float) -> Iterator[State]:
    """Emit a state on each side of every scheduled entry-frame close."""
    if tape.minutes not in CONTEXT_FRAME or not 0 < tick <= pip:
        raise ValueError("invalid entry timeframe or price units")
    if higher is not None and (higher.pair != tape.pair or higher.minutes != CONTEXT_FRAME[tape.minutes]):
        raise ValueError("wrong higher-context tape")
    context_rows = iter(()) if higher is None else _higher_rows(higher)
    future_context = next(context_rows, None)
    current_context = None
    sw = (_Swings(1), _Swings(-1))
    ready: deque[Point] = deque(maxlen=6)
    for snapshot in snapshots(tape.slots, tape.minutes):
        point = snapshot.point
        if snapshot.reset:
            sw = (_Swings(1), _Swings(-1))
        if point is None:
            ready.clear()
        else:
            ready.append(point)
        while future_context is not None and future_context[0] <= snapshot.decision:
            current_context = future_context
            future_context = next(context_rows, None)
        context = None
        if current_context is not None and current_context[1] is not None:
            age = (snapshot.decision - current_context[0]).total_seconds() / (60 * tape.minutes)
            context = (*current_context[1], age)
        history = tuple(ready)
        ready_for_decision = point is not None and _feature_ready(point, history)
        for swing in sw:
            for update in snapshot.updates:
                swing.update(update)
        for i, swing in enumerate(sw):
            result = swing.qualify(point, pip, tick) if ready_for_decision else None
            side = swing.side
            hidden_swing = swing.hidden_divergence()
            rads_divergence = (*swing.rads_divergence, *sw[1 - i].rads_divergence)
            htf = None if context is None else (
                *(_signed(value, side) for value in context[:-1]), context[-1],
            )
            if result is None:
                yield State(tape.pair, tape.minutes, side, snapshot.decision, point, None, None,
                            None, None, False, False, None, htf, history,
                            rads_extreme=swing.last_extreme, hidden_swing=hidden_swing, rads_divergence=rads_divergence)
                continue
            retest, depth, size = result
            previous = history[-2]
            basis = ExpansionBasis(side * _adverse(retest.first, side), size, tick)
            geometry = Geometry(retest.first, retest.adverse, retest.stop, depth, basis)
            ltf = _features(point, history, side, tape.minutes, geometry, swing.last_extreme, hidden_swing,
                            rads_divergence)
            rads_gap = _signed(_difference(point.k, point.d), side)
            rads_retest = _signed(_difference(retest.adverse.k, retest.first.k), side)
            comparator_ready = (previous.k is not None and previous.d is not None
                                and rads_gap is not None and rads_gap > 0
                                and rads_retest is not None and rads_retest > 0)
            trigger = comparator_ready and _rads_release(previous, point, side) is True and not retest.sent_release
            zero = comparator_ready and side * point.macd > 0 and not retest.sent_zero
            retest.sent_release |= trigger
            retest.sent_zero |= zero
            first = retest.first.bar
            origin = (first.bid_low_from if side == 1 else first.bid_high_from) or first.start
            episode = f"{tape.pair}/{tape.minutes}/{side}/{retest.middle.bar.start.isoformat()}"
            anchor = f"{tape.pair}/{side}/{origin.isoformat()}"
            yield State(tape.pair, tape.minutes, side, snapshot.decision, point, episode, anchor,
                        retest.stop, None, trigger, zero, ltf, htf, history, geometry,
                        swing.last_extreme, hidden_swing, rads_divergence)


def held_features(state: State, entry: State) -> tuple[float | None, ...] | None:
    if state.point is None or entry.geometry is None:
        return None
    if state.point.segment_from != entry.point.segment_from:
        return None
    return _features(
        state.point, state.history, entry.side, entry.frame, entry.geometry,
        state.rads_extreme, state.hidden_swing, state.rads_divergence,
    )
