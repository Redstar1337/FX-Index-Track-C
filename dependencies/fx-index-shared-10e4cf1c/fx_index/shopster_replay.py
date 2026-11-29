"""Position replay and paired enter/wait labels under a supplied exit policy."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime

from .shopster import (
    EntryPolicy, WatchEnd, WatchEvent, WatchState, attempts, expansion, market,
    opening_quote, replay, setups, strict_policy,
)


@dataclass(frozen=True, slots=True)
class Outcome:
    status: str
    reason: str
    matured: datetime | None
    net: float | None
    opened: bool = False


@dataclass(frozen=True, slots=True)
class EntryLabel:
    episode: str
    decision: datetime
    enter: Outcome
    wait: Outcome
    mature_at: datetime | None
    enter_minus_wait: float | None


class PositionReplay:
    """Use the pinned paper exit engine with the new, checked opening."""

    def __init__(self, minutes: market.Tape, decision_bars: market.Tape,
                 exit_policy: replay.ContextExit, *, pip: float = .0001, tick: float = .00001) -> None:
        if minutes.minutes != 1 or minutes.pair != decision_bars.pair:
            raise ValueError("position replay requires matching decision and minute tapes")
        if not exit_policy.modeled_m1 or not callable(exit_policy.rule):
            raise ValueError("supply a frozen context exit rule for the modeled minute path")
        self.minutes = minutes
        self.exit_policy = exit_policy
        self.tick = tick
        rows = tuple(setups.states(decision_bars, pip=pip, tick=tick))
        self.decisions = replay.Decisions(minutes.pair, decision_bars.minutes, rows)
        self._by_clock = {(row.decision, row.side): row for row in rows}

    def outcome(self, row: WatchState) -> Outcome:
        opening = opening_quote(self.minutes, row)
        if opening.fill is None:
            status = "ENTRY_NONFILL" if opening.known_at is not None else "UNSUPPORTED"
            return Outcome(status, opening.status, opening.known_at, 0.0 if opening.known_at else None)

        signal = row.signal
        state = self._by_clock.get((row.decision, signal.side))
        if state is None or state.point != signal.decision or not signal.decision.tr20:
            return Outcome("UNSUPPORTED", "POSITION_STATE", None, None, True)
        a, b = signal.first, signal.bounce
        origin = signal.side * setups._adverse(a, signal.side)
        span = -setups._adverse(b, -signal.side) - setups._adverse(a, signal.side)
        basis = expansion.ExpansionBasis(origin, span, self.tick)
        geometry = setups.Geometry(a, signal.retest, signal.stop, signal.depth, basis)
        state = replace(
            state, episode=row.episode, anchor=a.bar.start.isoformat(), stop=signal.stop,
            ltf=tuple(row.features[name] for name in setups.LTF), geometry=geometry,
            triggered=True, zero_comparator=False,
        )
        trade = replay.replay(self.minutes, self.decisions, state, context_exit=self.exit_policy)
        if trade.entry != opening.fill:
            raise RuntimeError("context replay diverged from the admitted opening quote")
        return Outcome(trade.status, trade.reason, trade.matured, trade.net, True)

    def book(self, rows: Iterable[WatchState], policy: EntryPolicy) -> Iterator[tuple[WatchState, Outcome]]:
        yield from booked_outcomes(rows, policy, self.outcome)


def booked_outcomes(rows: Iterable[WatchState], policy: EntryPolicy,
                    evaluate: Callable[[WatchState], Outcome]) -> Iterator[tuple[WatchState, Outcome]]:
    """Simulate one position at a time within one observed coverage block."""
    free_at, unresolved_position = None, False
    for row, conflict in attempts(rows, policy):
        if unresolved_position or (free_at is not None and free_at > row.decision):
            outcome = Outcome("OCCUPIED", "ACTIVE_POSITION", row.decision, 0.0)
        elif conflict:
            outcome = Outcome("CONFLICT", "SIMULTANEOUS_WATCHES", row.decision, 0.0)
        else:
            outcome = evaluate(row)
            if outcome.opened:
                free_at = outcome.matured
                unresolved_position = outcome.status != "CLOSED" or free_at is None
        yield row, outcome


def action_labels(events: Iterable[WatchEvent], evaluate: Callable[[WatchState], Outcome],
                  *, mature_before: datetime, continuation: EntryPolicy = strict_policy) -> Iterator[EntryLabel]:
    """Use one future attempt under the selected policy for the wait branch.

    A resolved expiry can leave the wait branch in cash. A gap or the end of
    the tape leaves it unsupported unless the continuation already resolved.
    """
    episodes: dict[str, list[WatchState]] = defaultdict(list)
    ends: dict[str, WatchEnd] = {}
    for event in events:
        if isinstance(event, WatchEnd):
            ends[event.episode] = event
        elif event.eligible and event.decision < mature_before:
            episodes[event.episode].append(event)
    for episode, rows in episodes.items():
        end = ends.get(episode)
        if end is not None and end.observed:
            following = Outcome("CASH", end.reason, end.decision, 0.0)
        else:
            following = Outcome("UNSUPPORTED", "WAIT_PATH_UNOBSERVED", None, None)
        labels = []
        for row in reversed(rows):
            enter = evaluate(row)
            wait = following
            maturity, target = None, None
            if enter.matured is not None and wait.matured is not None:
                maturity = max(enter.matured, wait.matured)
                if maturity < mature_before and enter.net is not None and wait.net is not None:
                    target = enter.net - wait.net
            visible_enter = replace(enter, net=None) if enter.matured and enter.matured >= mature_before else enter
            visible_wait = replace(wait, net=None) if wait.matured and wait.matured >= mature_before else wait
            labels.append(EntryLabel(episode, row.decision, visible_enter, visible_wait, maturity, target))
            if continuation(row):
                following = enter
        yield from reversed(labels)
