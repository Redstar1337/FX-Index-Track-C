"""Observed path measurements for the two Shopster retest types."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .shopster import indicators, playbook
from .shopster_pilot_ticks import UNIT
from .shopster_tick_entry import RANGE


ORDINARY = "ordinary"
SWEEP = "sweep_reclaim"
COHORTS = (ORDINARY, SWEEP)


def cohort(case) -> str:
    watch = case.episode
    return SWEEP if watch.side * (case.price_intent.c_price - watch.a) < 0 else ORDINARY


def confirmed_pivots(tape) -> tuple[tuple[int, int], ...]:
    points = tuple(snapshot.point for snapshot in indicators.snapshots(tape.detector.slots, tape.detector.minutes))
    pivots = []
    for center in range(3, len(points) - 3):
        history = points[center-3:center+4]
        confirmed = [side for side in (1, -1) if playbook._confirmed_turn(history, side)]
        if len(confirmed) == 1:
            pivots.append((center, confirmed[0]))
    return tuple(pivots)


def alternate_initial(case, pivots):
    """Offer an earlier price anchor while preserving the existing A and B."""
    e, tape = case.episode, case.tape
    preceding = [index for index, side in pivots if side == -e.side and index < e.a_bar
                 and index >= e.a_bar - playbook.MAX_SETUP_BARS and tape.closes[index+3] <= e.a_known]
    if len(preceding) < 2 or e.incoming is None:
        return e.incoming, None
    older, recent = preceding[-2:]
    def favorable(index):
        bar = tape.bars[index]
        return bar.high if e.side == 1 else -bar.low
    if favorable(older) <= favorable(recent):
        return e.incoming, None
    incoming = min(e.side * main for main in tape.macd[recent:e.a_bar+1])
    if abs(incoming - e.incoming) > 1e-12:
        raise ValueError("Price-derived current anchor differs from the detector")
    return min(e.side * main for main in tape.macd[older:e.a_bar+1]), older


@dataclass(frozen=True, slots=True)
class Reading:
    cohort: str
    score: float | None
    anchor_score: float | None
    initial_macd: float | None
    alternate_macd: float | None
    earlier_anchor_bar: int | None
    retest_macd: float
    decision_macd: float
    state_recovery: float
    reclaim_efficiency: float
    elapsed_ms: int


def measure(case, pivots=()) -> Reading:
    e, intent, tape = case.episode, case.price_intent, case.tape
    kind = cohort(case)
    width = RANGE / UNIT
    c = intent.c_quote
    d = intent.quote
    if not e.b_known < d or c >= d:
        raise ValueError("Retest and anchor must be observed before the decision")
    now_closed = int(np.searchsorted(tape.closes, d, side="right"))
    state = e.side * tape.preview(now_closed, intent.c_price) - intent.c_macd
    path = tape.ticks[c:d+1, 1]
    movement = int(np.abs(np.diff(path)).sum())
    efficiency = e.side * (intent.price - intent.c_price) / movement if movement else 0.0
    older_main, earlier = alternate_initial(case, pivots) if kind == ORDINARY else (e.incoming, None)
    if kind == SWEEP:
        score = alternate = state / width + efficiency
    else:
        score = None if e.incoming is None else (intent.c_macd - e.incoming) / width
        alternate = None if older_main is None else (intent.c_macd - older_main) / width
    return Reading(kind, score, alternate, e.incoming, older_main, earlier, intent.c_macd, intent.main,
                   state, efficiency, int(tape.ticks[d, 0] - tape.ticks[c, 0]))


def cut_for_budget(values: list[float], target: int) -> dict:
    if not values or not all(isfinite(value) for value in values) or not 0 <= target <= len(values):
        raise ValueError("Invalid continuous calibration support or acceptance budget")
    cumulative = 0
    options = [(0, None)]
    for cut, count in sorted(Counter(values).items(), reverse=True):
        cumulative += count
        options.append((cumulative, cut))
    count, score = min(options, key=lambda selection: (abs(selection[0] - target), selection[0]))
    return {"cutoff": score, "target_intents": target, "calibration_intents": count, "support": len(values)}


def accepts(score: float | None, cutoff: float | None) -> bool:
    return score is not None and cutoff is not None and score >= cutoff
