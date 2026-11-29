"""Source-derived closed-bar entry candidates for a separate Shopster study."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .expansion import round_to_tick
from .indicators import Point, snapshots
from .market import Tape
from .replay import Fill, _fill
from .setups import _adverse, _confirmed_turn

PLAYBOOK = "shopster_entry_playbook_v2"
MIN_ENTRY_DEPTH = .61
MAX_ENTRY_DEPTH = 1.
MAX_SETUP_BARS = 60
MAX_CONFIRMATION_BARS = 8
_NY = ZoneInfo("America/New_York")


@dataclass(frozen=True, slots=True)
class Assessment:
    pair: str
    frame: int
    side: int
    decision: Point
    first: Point
    bounce: Point
    retest: Point
    depth: float
    incoming_main: float | None
    retest_main: float
    stop: float
    routes: tuple[str, ...]
    reason: str

    @property
    def clock(self) -> datetime:
        return self.decision.bar.end

    def depth_at(self, price: float) -> float:
        edge = _favorable(self.bounce, self.side)
        span = edge - _adverse(self.first, self.side)
        return _retracement(edge, span, self.side * price)


@dataclass(frozen=True, slots=True)
class _Turn:
    point: Point
    approach: Point | None
    prior: Point | None
    at_session_edge: bool


@dataclass(slots=True)
class _Watch:
    origin: _Turn
    bounce: Point
    retest: Point
    reaction: float
    incoming: float | None
    recovery: float
    confirmed: bool = False


def _favorable(point: Point, side: int) -> float:
    return -_adverse(point, -side)


def _retracement(edge: float, span: float, signed_price: float) -> float:
    # Remove floating point drift at the inclusive price boundaries.
    return round((edge - signed_price) / span, 10)


def _in_entry_zone(depth: float) -> bool:
    return MIN_ENTRY_DEPTH <= depth <= MAX_ENTRY_DEPTH


def _session_open(stamp: datetime) -> datetime:
    local = stamp.astimezone(_NY)
    boundary = local.replace(hour=17, minute=0, second=0, microsecond=0)
    if local < boundary:
        boundary -= timedelta(days=1)
    return boundary.astimezone(stamp.tzinfo)


def _retest(
    watch: _Watch, point: Point, previous: Point, points: dict[int, Point], side: int, pip: float,
) -> tuple[float, str | None, str]:
    """Compare published MACD excursions and require a separate price response."""
    first, bounce, extreme = watch.origin.point, watch.bounce, watch.retest
    retest_end = max(extreme.ordinal, previous.ordinal)
    retest_main = min(side * points[i].macd for i in range(bounce.ordinal + 1, retest_end + 1))
    prior = watch.origin.prior
    approach = watch.origin.approach
    aligned_structure = (prior is not None and approach is not None
                         and _adverse(first, side) > _adverse(prior, side)
                         and _favorable(bounce, side) > _favorable(approach, side))
    fresh_extreme = prior is not None and _adverse(first, side) < _adverse(prior, side)
    if (approach is None or first.wilder14 is None or not (fresh_extreme or aligned_structure)
        or _favorable(approach, side) - _adverse(first, side) < max(3 * pip, first.wilder14)):
        return retest_main, None, "NO_PRIOR_DRIVE"
    incoming = watch.incoming
    if incoming is None or incoming >= 0 or watch.recovery <= incoming or retest_main <= incoming:
        return retest_main, None, "NO_WEAKER_MACD_LEG"
    if retest_main < 0 and watch.recovery <= retest_main:
        return retest_main, None, "NO_SEPARATE_MACD_LEGS"
    close = side * point.bar.bid.close
    if (point.ordinal <= extreme.ordinal
        or close <= side * point.bar.bid.open
        or close <= max(side * previous.bar.bid.close, side * extreme.bar.bid.close)):
        return retest_main, None, "AWAIT_PRICE_RESPONSE"
    if (_adverse(extreme, side) < _adverse(first, side)
        and close <= _adverse(first, side)):
        return retest_main, None, "AWAIT_LEVEL_RECLAIM"
    main = side * point.macd
    if main <= side * previous.macd or side * point.pressure <= 0:
        return retest_main, None, "AWAIT_MACD_TURN"
    if main < 0:
        # The remaining gap to zero must fit inside both the recovery and the lobe improvement.
        if -main > min(main - retest_main, retest_main - incoming):
            return retest_main, None, "PRE_ZERO_TURN_TOO_EARLY"
        return retest_main, "PRE_ZERO_RETEST", "CONFIRMED"
    return retest_main, "CORKSCREW" if retest_main >= 0 else "CLASSIC_RETEST", "CONFIRMED"


def assessments(tape: Tape, *, pip: float, tick: float) -> Iterator[Assessment]:
    """Use published bars only. Keep geometric watches separate from entries."""
    if not 0 < tick <= pip:
        raise ValueError("invalid price units")
    history: deque[Point] = deque(maxlen=7)
    points: dict[int, Point] = {}
    turns: dict[int, _Turn] = {}
    watches: dict[int, _Watch] = {}
    edges: dict[int, frozenset[int]] = {}
    previous = None
    session = None
    session_ready = False
    session_edges: dict[int, float] = {}
    for snapshot in snapshots(tape.slots, tape.minutes):
        point = snapshot.point
        if point is None or (previous is not None and (
            point.ordinal != previous.ordinal + 1 or point.segment_from != previous.segment_from
            or point.bar.start != previous.bar.end
        )):
            history.clear()
            points.clear()
            turns.clear()
            watches.clear()
            edges.clear()
            previous = None
            session = None
        if point is None:
            continue
        open_at = _session_open(point.bar.start)
        if open_at != session:
            session = open_at
            session_ready = point.bar.start == open_at
            session_edges = {}
        found = set()
        for side in (1, -1):
            adverse = _adverse(point, side)
            before = session_edges.get(side)
            if session_ready and (before is None or adverse <= before):
                found.add(side)
            session_edges[side] = adverse if before is None else min(before, adverse)
        history.append(point)
        points[point.ordinal] = point
        edges[point.ordinal] = frozenset(found)
        old = point.ordinal - 2 * MAX_SETUP_BARS - 7
        points.pop(old, None)
        edges.pop(old, None)
        if len(history) < 7:
            previous = point
            continue
        known = tuple(history)
        pivots = tuple(side for side in (1, -1) if _confirmed_turn(known, side))
        if len(pivots) == 1:
            side = pivots[0]
            pivot = known[3]
            opposite = turns.get(-side)
            old_turn = turns.get(side)
            if opposite is not None:
                origin = opposite.point
                leg = _favorable(pivot, -side) - _adverse(origin, -side)
                if (pivot.ordinal - origin.ordinal <= MAX_SETUP_BARS and pivot.wilder14 is not None
                    and leg >= max(3 * pip, pivot.wilder14)):
                    p = opposite.approach
                    incoming = None
                    if p is not None and p.ordinal in points:
                        incoming = min(-side * points[i].macd for i in range(p.ordinal, origin.ordinal + 1))
                    recovery = max(-side * points[i].macd for i in range(origin.ordinal + 1, pivot.ordinal + 1))
                    latest = min(known[4:], key=lambda row: (_adverse(row, -side), -row.ordinal))
                    watches[-side] = _Watch(opposite, pivot, latest, leg, incoming, recovery)
                else:
                    watches.pop(-side, None)
            turns[side] = _Turn(pivot, None if opposite is None else opposite.point,
                                None if old_turn is None else old_turn.point, side in edges[pivot.ordinal])

        for side, watch in tuple(watches.items()):
            a = watch.origin.point
            if (point.ordinal - a.ordinal > MAX_SETUP_BARS
                or point.ordinal - watch.retest.ordinal > MAX_CONFIRMATION_BARS):
                del watches[side]
                continue
            if watch.confirmed:
                continue
            if _adverse(point, side) <= _adverse(watch.retest, side):
                watch.retest = point
            c = watch.retest
            bounce_edge = _favorable(watch.bounce, side)
            depth = _retracement(bounce_edge, watch.reaction, _adverse(c, side))
            if side * point.bar.bid.close > bounce_edge:
                del watches[side]
            if depth < MIN_ENTRY_DEPTH or c.wilder14 is None:
                continue
            second, route, reason = _retest(watch, point, previous, points, side, pip)
            routes = [] if route is None else [route]
            edge = _adverse(a, side)
            reclaim = (
                c.ordinal == point.ordinal and side * point.bar.bid.open >= edge
                or c.ordinal == previous.ordinal and side * previous.bar.bid.close <= edge
            )
            if (watch.origin.at_session_edge and session_ready and _session_open(a.bar.start) == session
                and _adverse(c, side) < edge and side * point.bar.bid.close > edge and reclaim):
                routes.append("SESSION_SWEEP")
            entry_depth = _retracement(bounce_edge, watch.reaction, side * point.bar.bid.close)
            if routes and not _in_entry_zone(entry_depth):
                routes.clear()
                reason = "OUTSIDE_ENTRY_ZONE"
            pad = max(tick, .10 * c.wilder14)
            stop = round_to_tick(side * (min(_adverse(a, side), _adverse(c, side)) - pad), tick)
            watch.confirmed = bool(routes)
            yield Assessment(tape.pair, tape.minutes, side, point, a, watch.bounce, c, depth,
                             watch.incoming, second, stop, tuple(routes), "CONFIRMED" if routes else reason)
        previous = point


def opening_quote(tape: Tape, signal: Assessment) -> tuple[Fill | None, str]:
    """Model only the next scheduled paired opening, using the replay clock."""
    if tape.pair != signal.pair or tape.minutes != 1 or not tape.pair.endswith("USD"):
        raise ValueError("playbook study requires a matching USD-quoted M1 tape")
    if not signal.routes:
        raise ValueError("a watch does not authorize an entry")
    index = tape.next_index(signal.clock)
    if index == len(tape.slots) or tape.slots[index].start != signal.clock + timedelta(minutes=1):
        return None, "ENTRY_SLOT"
    bar = tape.slots[index].bar
    if bar is None:
        return None, "ENTRY_EVIDENCE"
    if not bar.open_fill or bar.stop_hits(signal.side, signal.stop)[0]:
        return None, "ENTRY_REFUSED"
    price = bar.ask.open if signal.side == 1 else bar.bid.open
    if not _in_entry_zone(signal.depth_at(price)):
        return None, "ENTRY_OUTSIDE_ZONE"
    return _fill(bar, price, tape.pair, buy=signal.side == 1), "FILLED"
