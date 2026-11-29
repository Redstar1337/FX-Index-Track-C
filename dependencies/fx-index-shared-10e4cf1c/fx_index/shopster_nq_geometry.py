"""Shopster entry geometry at an original, completed NQ minute decision."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .shopster import WatchState, playbook
from .shopster_drive_timing import _efficiency

if TYPE_CHECKING:
    from .shopster_action_states import Parent


PRICE_FEATURES = (
    "drive_size", "drive_efficiency", "reaction_size", "reaction_efficiency",
    "retest_depth", "decision_depth", "retest_age", "retest_efficiency",
    "post_c_path_efficiency", "price_response", "stop_distance", "retest_wick_overlap",
)
MOMENTUM_FEATURES = (
    "approach_macd_excursion", "macd_retest_decay", "macd_recovery_from_c",
    "macd_histogram", "histogram_recovery_from_c", "histogram_recovery_efficiency",
    "rads_level", "rads_gap", "rads_change", "rads_release", "rads_retest_improvement",
)


def _close_efficiency(path, side):
    return _efficiency([point.bar.bid.close for point in path], side)


def _wick_overlap(path):
    """Sum of adjacent wick intersections divided by sum of their unions."""
    intersection = union = 0.0
    bids = [point.bar.bid for point in path]
    for left, right in zip(bids, bids[1:]):
        overlap = max(0.0, min(left.high, right.high) - max(left.low, right.low))
        intersection += overlap
        union += (left.high - left.low) + (right.high - right.low) - overlap
    return intersection / union if union > 0 else None


def _rads_k(point, observed):
    if point.k is None:
        return None
    # The three overlapping 21-close ranges have positive sum exactly when
    # their complete 23-close union is nonflat. Keep the native filter value.
    path = observed(point.ordinal - 22, point.ordinal)
    if path and any(item.bar.bid.close != point.bar.bid.close for item in path):
        return point.k
    return None


def entry_geometry(parent: Parent, row: WatchState, points, approaches) -> dict[str, float | None]:
    """Measure the frozen P/A/B and the row's observed C through decision T.

    The history maps come from shopster_drive_minutes._history on one segment.
    Path features require all their scheduled operands. The original watch
    fixes the pivots and their publication clocks without rerunning detection.
    """
    values = dict.fromkeys((*PRICE_FEATURES, *MOMENTUM_FEATURES))
    activation = parent.activation
    a, b = activation.signal.first, activation.signal.bounce
    c, t = row.signal.retest, row.signal.decision
    side, clock = activation.signal.side, row.decision
    width = t.bar.end - t.bar.start

    def observed(first, last, cutoff=clock):
        if not 1 <= first <= last <= t.ordinal:
            return ()
        path = []
        for index in range(first, last + 1):
            point = points.get(index)
            end = clock - (t.ordinal - index) * width
            if (point is None or point.ordinal != index or point.segment_from != t.segment_from
                    or point.bar.start != end - width or point.bar.end != end
                    or point.bar.known_at > cutoff):
                return ()
            path.append(point)
        return path

    if (row.episode != activation.episode or row.signal.side != side
            or not activation.a_available <= activation.b_available <= activation.decision <= clock
            or not a.ordinal < b.ordinal < c.ordinal <= t.ordinal
            or any(observed(point.ordinal, point.ordinal) != [point] for point in (a, b, c, t))):
        return values

    adverse, favorable = playbook._adverse, playbook._favorable
    a_edge, b_edge, c_edge = adverse(a, side), favorable(b, side), adverse(c, side)
    span = b_edge - a_edge
    if span <= 0:
        return values

    close, scale = side * t.bar.bid.close, t.tr20
    values.update(
        retest_depth=playbook._retracement(b_edge, span, c_edge),
        decision_depth=playbook._retracement(b_edge, span, close),
        retest_age=float(t.ordinal - c.ordinal),
    )
    if scale is not None and scale > 0:
        values.update(
            price_response=(close - c_edge) / scale,
            stop_distance=(close - side * activation.signal.stop) / scale,
            macd_recovery_from_c=side * (t.macd - c.macd) / scale,
            macd_histogram=side * t.pressure / scale,
            histogram_recovery_from_c=side * (t.pressure - c.pressure) / scale,
        )

    reaction = observed(a.ordinal, b.ordinal)
    retest = observed(b.ordinal, c.ordinal)
    response = observed(c.ordinal, t.ordinal)
    if reaction:
        values["reaction_efficiency"] = _close_efficiency(reaction, side)
    if retest:
        values["retest_efficiency"] = _close_efficiency(retest, -side)
        values["retest_wick_overlap"] = _wick_overlap(retest)
    if len(response) >= 2:
        values["post_c_path_efficiency"] = _close_efficiency(response, side)
        values["histogram_recovery_efficiency"] = _efficiency([item.pressure for item in response], side)

    p = approaches.get((a.ordinal, side))
    if p is not None and 0 < a.ordinal - p.ordinal <= playbook.MAX_SETUP_BARS:
        # _history records a turn after three right-hand bars. It must
        # already have been confirmed when A was first made available.
        confirmed = observed(p.ordinal, p.ordinal + 3, activation.a_available)
        drive = observed(p.ordinal, a.ordinal, activation.a_available)
        if confirmed and drive and confirmed[0] == p:
            values["drive_efficiency"] = _close_efficiency(drive, -side)
            prior = observed(p.ordinal - 1, p.ordinal - 1, activation.a_available)
            prior_scale = prior[0].tr20 if prior else None
            if prior_scale is not None and prior_scale > 0:
                minimum = min(side * item.macd for item in drive)
                values.update(drive_size=(favorable(p, side) - a_edge) / prior_scale,
                              reaction_size=span / prior_scale,
                              approach_macd_excursion=(side * p.macd - minimum) / prior_scale)
                deep = [side * item.macd for item in retest[1:]
                        if playbook._retracement(b_edge, span, adverse(item, side)) >= playbook.MIN_ENTRY_DEPTH]
                if deep:
                    values["macd_retest_decay"] = (min(deep) - minimum) / prior_scale

    k = _rads_k(t, observed)
    if k is not None:
        values["rads_level"] = side * (k - 50) / 100
        recent = observed(t.ordinal - 3, t.ordinal - 1)
        # K's support is required for each contributor to the weighted D input.
        if t.d is not None and recent and all(_rads_k(item, observed) is not None for item in recent):
            values["rads_gap"] = side * (k - t.d) / 100
        previous = observed(t.ordinal - 1, t.ordinal - 1)
        prior_k = _rads_k(previous[0], observed) if previous else None
        if prior_k is not None:
            values["rads_change"] = side * (k - prior_k) / 100
            values["rads_release"] = float(side * (prior_k - 50) <= -30 < side * (k - 50))
    a_k, c_k = _rads_k(a, observed), _rads_k(c, observed)
    if a_k is not None and c_k is not None:
        values["rads_retest_improvement"] = side * (c_k - a_k) / 100
    return values
