"""Shopster's causal flat roster and paired action labels."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime

from .sessions import entry_sessions
from .shopster import WatchEnd, WatchState, playbook, replay, strict_policy, watch_events
from .shopster_action_replay import ActionReplay, Trace, cash, unsupported
from .shopster_development import MINUTE
from .shopster_drive_minutes import _reading
from .shopster_drive_timing import _efficiency
from .shopster_multiframe import session_at
from .shopster_positions import STARTING_UNITS
from .shopster_replay import Outcome


FLAT_FEATURES = (
    "drive_size", "drive_efficiency", "reaction_size", "reaction_efficiency",
    "retest_depth", "decision_depth", "retest_age", "post_c_path_efficiency", "approach_macd_excursion",
    "macd_retest_decay", "macd_recovery_from_c", "stop_distance", "crossing_cost_to_risk",
)
HELD_FEATURES = (
    "mark_net_r", "best_mark_net_r", "worst_mark_net_r", "remaining_fraction", "held_age",
    "held_macd_recovery", "held_macd_rollover", "held_price_response", "fib_position", "furthest_fib_position",
)


@dataclass(frozen=True, slots=True)
class Parent:
    key: str
    activation: WatchState
    risk: float
    cash_per_price: float
    rows: tuple[WatchState, ...]
    retired: Outcome
    end_clock: datetime | None


@dataclass(frozen=True, slots=True)
class Branch:
    outcome: Outcome
    order: WatchState | None = None
    trace: Trace | None = None


@dataclass(frozen=True, slots=True)
class FlatPlan:
    row: WatchState
    constraint: Outcome | None
    enter: Branch
    wait: Branch
    skip: Branch


def _parent_key(signal):
    return f"{signal.pair}/{signal.frame}/{signal.side}/{signal.first.bar.start.isoformat()}"


def _order(row, stop):
    signal = replace(row.signal, stop=stop)
    decision = signal.decision.bar.bid.close
    swept = playbook._adverse(signal.retest, signal.side) < playbook._adverse(signal.first, signal.side)
    if not playbook._in_entry_zone(signal.depth_at(decision)):
        gate = "OUTSIDE_DECISION_BAND"
    elif swept and signal.side * decision <= playbook._adverse(signal.first, signal.side):
        gate = "AWAIT_LEVEL_RECLAIM"
    elif not entry_sessions(row.decision, row.decision + MINUTE):
        gate = "OUTSIDE_ENTRY_SESSION"
    else:
        gate = "ELIGIBLE"
    return replace(row, signal=signal, gate=gate)


def roster(engine: ActionReplay, candles, pip, tick, points, *, score_from):
    groups, ends = defaultdict(list), {}
    for event in watch_events(candles, pip=pip, tick=tick, record_features=False):
        if isinstance(event, WatchEnd):
            ends[event.episode] = event
        else:
            groups[event.episode].append(event)

    seen = set()
    width = candles.minutes * MINUTE
    for episode, rows in groups.items():
        key = _parent_key(rows[0].signal)
        if key in seen:
            continue
        admitted = []
        activation = risk = retirement = current_c = None
        end_clock = None
        for event in rows:
            signal = event.signal
            bar = signal.decision.bar
            if activation is None:
                if not (event.a_available <= event.b_available <= event.decision and bar.known_at <= event.decision):
                    raise ValueError("Retest activation precedes its witnessed source")
                if signal.depth < playbook.MIN_ENTRY_DEPTH or engine.risk(event) is None:
                    continue
                if signal.side * (engine.protection_mark(bar, signal.side) - signal.stop) <= 0:
                    continue
                activation = _order(event, signal.stop)
                risk = engine.risk(activation)
                seen.add(key)
                edge = playbook._adverse(signal.retest, signal.side)
                current_c = next(points[index] for index in range(signal.bounce.ordinal + 1,
                                                                  signal.retest.ordinal + 1)
                                 if playbook._adverse(points[index], signal.side) == edge)
            elif event.decision != admitted[-1].decision + width:
                retirement = unsupported("NEXT_ANCHOR_UNOBSERVED")
                break
            else:
                retirement = engine.protection(activation, admitted[-1].decision, event.decision)
                if retirement is not None:
                    end_clock = event.decision
                    break
            if playbook._adverse(signal.retest, signal.side) < playbook._adverse(current_c, signal.side):
                current_c = signal.retest
            observed = replace(event, signal=replace(signal, retest=current_c))
            admitted.append(_order(observed, activation.signal.stop))
        if activation is None or activation.decision < score_from:
            continue
        if retirement is None:
            end = ends.get(episode)
            if end and end.observed and end.decision <= admitted[-1].decision + width:
                end_clock = end.decision
                retirement = (engine.protection(activation, admitted[-1].decision, end_clock)
                              or cash(end.reason, end_clock))
            else:
                end_clock = admitted[-1].decision + width
                retirement = (engine.protection(activation, admitted[-1].decision, end_clock)
                              or unsupported(end.reason if end else "SOURCE_OR_STUDY_END"))
        stop = activation.signal.stop
        close = activation.signal.decision.bar.bid.close
        usd_per_price = (engine.execution.contract.point_value_usd * STARTING_UNITS if engine.execution
                         else replay.INTENDED_USD / close)
        if risk != activation.signal.side * (close - stop) * usd_per_price:
            raise ValueError("Parent risk differs from its frozen price basis")
        yield Parent(key, activation, risk, usd_per_price, tuple(admitted), retirement, end_clock)


def flat_plans(parent: Parent, engine: ActionReplay):
    """Wait uses one predeclared continuation from the next exact decision."""
    rows = parent.rows
    constraints, entries = [], []
    activation = parent.activation
    first = activation.signal.decision.bar
    side, stop = activation.signal.side, activation.signal.stop
    constraint = None
    if side * (engine.protection_mark(first, side) - stop) <= 0:
        constraint = cash("SCENARIO_STOP_AT_ACTIVATION", activation.decision)
    previous = activation.decision
    for row in rows:
        constraint = constraint or engine.protection(activation, previous, row.decision)
        constraints.append(constraint)
        if constraint is None and row.eligible:
            trace = engine.value_path(row, collect=strict_policy(row))
            entries.append(Branch(trace.trade.outcome, row, trace))
        else:
            entries.append(Branch(unsupported(constraint.reason if constraint else row.gate)))
        previous = row.decision

    terminal = parent.retired
    if parent.end_clock is not None:
        terminal = engine.protection(activation, previous, parent.end_clock) or terminal
    following = Branch(terminal)
    plans = []
    for row, constraint, enter in reversed(tuple(zip(rows, constraints, entries, strict=True))):
        wait = Branch(unsupported(constraint.reason)) if constraint is not None else following
        plans.append(FlatPlan(row, constraint, enter, wait, Branch(cash("SKIP", row.decision))))
        if constraint is not None:
            following = Branch(constraint)
        elif enter.order is not None and strict_policy(row):
            following = enter
    plans.reverse()
    reference = next((plan.enter for plan in plans if plan.enter.order and strict_policy(plan.row)), None)
    return plans, reference


def flat_features(parent, row, points, approaches, execution):
    signal = row.signal
    point, retest, side = signal.decision, signal.retest, signal.side
    mark, scale = point.bar.bid.close, point.tr20
    shape = _reading(signal, points, approaches)
    c_path = [points[index].bar.bid.close for index in range(retest.ordinal, point.ordinal + 1)]
    spread = point.bar.ask.close - mark
    cost = (execution.round_trip_usd * STARTING_UNITS if execution
            else (spread + 2 * replay.FEE_RATE * mark) * parent.cash_per_price)
    return {
        "drive_size": shape.drive_size if shape else None,
        "drive_efficiency": shape.drive_efficiency if shape else None,
        "reaction_size": shape.reaction_size if shape else None,
        "reaction_efficiency": shape.reaction_efficiency if shape else None,
        "retest_depth": signal.depth,
        "decision_depth": signal.depth_at(mark),
        "retest_age": point.ordinal - retest.ordinal,
        "post_c_path_efficiency": _efficiency(c_path, side) if len(c_path) >= 2 else None,
        "approach_macd_excursion": shape.macd_excursion if shape else None,
        "macd_retest_decay": shape.retest_decay if shape else None,
        "macd_recovery_from_c": side * (point.macd - retest.macd) / scale if scale else None,
        "stop_distance": side * (mark - signal.stop) / scale if scale else None,
        "crossing_cost_to_risk": cost / parent.risk,
    }


def held_features(parent, reference):
    trade = reference.trace.trade
    fill = trade.entry
    signal = reference.order.signal
    width = signal.frame * MINUTE
    side = signal.side
    origin = playbook._adverse(signal.first, side)
    span = playbook._favorable(signal.bounce, side) - origin
    best = worst = minimum = peak = price_at_min = None
    for state in reference.trace.states:
        point = state.point
        clock, price, scale = point.bar.end, point.bar.bid.close, point.tr20
        if clock < fill.known_at:
            raise ValueError("Held decision precedes observed entry")
        mark = state.mark_net / parent.risk if state.mark_net is not None else None
        if mark is not None:
            best = max(mark, best) if best is not None else mark
            worst = min(mark, worst) if worst is not None else mark
        macd = side * point.macd
        if minimum is None or macd <= minimum:
            minimum, peak, price_at_min = macd, macd, price
        else:
            peak = max(macd, peak)
        yield state, {
            "mark_net_r": mark,
            "best_mark_net_r": best if mark is not None else None,
            "worst_mark_net_r": worst if mark is not None else None,
            "remaining_fraction": state.units / STARTING_UNITS,
            "held_age": (clock - fill.start) // width,
            "held_macd_recovery": (macd - minimum) / scale if scale else None,
            "held_macd_rollover": (peak - macd) / scale if scale else None,
            "held_price_response": side * (price - price_at_min) / scale if scale else None,
            "fib_position": (side * price - origin) / span,
            "furthest_fib_position": (state.favorable - origin) / span,
        }


def state_metadata(parent, point, book):
    signal = parent.activation.signal
    book.require_anchor(signal.frame, point)
    return {
        "parent": parent.key,
        "episode": parent.activation.episode,
        "side": signal.side,
        "activation": parent.activation.decision,
        "a_known_at": parent.activation.a_available,
        "b_known_at": parent.activation.b_available,
        "a_price": signal.side * playbook._adverse(signal.first, signal.side),
        "b_price": signal.side * playbook._favorable(signal.bounce, signal.side),
        "decision": point.bar.end,
        "order_slot": point.bar.end + MINUTE,
        "p0_bid": signal.decision.bar.bid.close,
        "decision_bid": point.bar.bid.close,
        "initial_stop": signal.stop,
        "risk_usd": parent.risk,
        "cash_per_price": parent.cash_per_price,
        "local_session": session_at(point.bar.end),
        "blocks": book.blocks(signal.frame, point.bar.end, signal.side),
    }


def action_view(branch, risk, feasible, *, execution=None):
    outcome = branch.outcome
    trade = branch.trace.trade if branch.trace else None
    fill = trade.entry if trade else None
    fill_risk = None
    if fill:
        signal = branch.order.signal
        cash_per_price = (execution.contract.point_value_usd * STARTING_UNITS if execution
                          else replay.INTENDED_USD / fill.price)
        fill_risk = signal.side * (fill.price - signal.stop) * cash_per_price
    return {
        "feasible": feasible, "status": outcome.status, "reason": outcome.reason,
        "mature_at": outcome.matured, "opened": outcome.opened,
        "order_decision": branch.order.decision if branch.order else None,
        "entry_at": fill.start if fill else None,
        "entry_known_at": fill.known_at if fill else None,
        "entry_price": fill.price if fill else None,
        "fill_to_stop_risk_usd": fill_risk,
        "net_r": outcome.net / risk if feasible and outcome.net is not None else None,
        "stress_net_r": trade.stress_net_usd / risk if trade and trade.stress_net_usd is not None else None,
        "intervention": branch.trace.intervention if branch.trace else None,
        "entry_fee_usd": trade.entry_fee_usd if fill else None,
        "exits": [{"slot": lot.slot, "event_at": lot.event_at, "known_at": lot.known_at, "units": lot.units,
                   "price": lot.price, "kind": lot.kind, "gross_usd": lot.gross_usd, "fee_usd": lot.fee_usd}
                  for lot in trade.exits] if trade else [],
    }
