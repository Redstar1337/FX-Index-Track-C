"""Sided path adjudication, with conservative incomplete-order bounds."""
import numpy as np
from numba import njit

HEADS = ("cross", "close", "clean", "adverse", "chop")
PROBES = {head: (.20, .25, .30) for head in HEADS[:3]}
PROBES.update(adverse=(.05, .10, .125), chop=(.05, .10, .20))
META = (
    "status", "cancel_reason", "stop_signed", "fill_signed", "deadline_dist",
    "end_reason", "first_possible_fail", "first_certain_fail", "last_observed_age",
    "cross25_age", "close25_age", "clean25_age",
)
BOUNDS = tuple(f"{head}_{bound}" for head in HEADS for bound in ("lo", "hi"))
FIELDS = META + BOUNDS
EPS = 1e-10


@njit
def one_path(x, t, frame, adr, increment):
    out = np.full(len(FIELDS), np.nan)
    out[0] = 0
    if not np.isfinite(adr) or adr <= 0 or not np.isfinite(x[t-frame:t, 0]).all():
        return out

    start = t + 1
    end = min(t + 60, len(x) - 1)
    stop = np.min(x[t-frame:t, 2]) - increment
    out[2] = stop
    latency = np.isfinite(x[t, 0])
    opening = np.isfinite(x[start, 0])
    if (latency and x[t, 2] <= stop) or (opening and x[start, 0] <= stop):
        out[0] = 1
        out[1] = 1 if latency and x[t, 2] <= stop else 2
        out[len(META):] = 0.
        return out
    if not (latency and opening):
        out[0] = 2
        out[len(META)::2] = 0.
        out[len(META)+1::2] = np.inf
        return out

    fill = x[start, 6]
    origin = x[start, 0]
    out[0] = 3
    out[3] = fill
    out[4] = (x[end, 0] - fill) / adr
    certain = True
    cross_lo = cross_hi = 0.
    close_lo = close_hi = 0.
    clean_lo = clean_hi = 0.
    adverse_lo = adverse_hi = 0.
    chop_lo = chop_hi = 0.
    guaranteed_adverse = possible_adverse = 0.
    previous = origin
    travel = 0.
    for j in range(start, end + 1):
        age = j - start
        op = x[j, 0]
        if not np.isfinite(op):
            out[5] = 4
            cross_hi = adverse_hi = np.inf
            if j < end:
                close_hi = chop_hi = np.inf
                if guaranteed_adverse <= .125 + EPS:
                    clean_hi = np.inf
            break
        out[8] = age
        opening_adverse = (fill - op) / adr
        adverse_hi = max(adverse_hi, opening_adverse)
        if certain:
            adverse_lo = max(adverse_lo, opening_adverse)
        if op <= stop:
            out[5] = 2
            if not np.isfinite(out[6]):
                out[6] = age
            out[7] = age
            adverse_lo = max(adverse_lo, (fill - stop) / adr)
            break

        cross_hi = max(cross_hi, (op - fill) / adr)
        if certain:
            cross_lo = max(cross_lo, (op - fill) / adr)
            if cross_lo >= .25 - EPS and not np.isfinite(out[9]):
                out[9] = age
        if j == end:
            out[5] = 1
            break

        can_fail = x[j, 2] <= stop
        must_fail = x[j, 3] <= stop
        cross_hi = max(cross_hi, (x[j, 5] - fill) / adr)
        adverse_hi = max(adverse_hi, (fill - x[j, 2]) / adr)
        if certain and not can_fail:
            cross_lo = max(cross_lo, (x[j, 4] - fill) / adr)
            adverse_lo = max(adverse_lo, (fill - x[j, 3]) / adr)
            if cross_lo >= .25 - EPS and not np.isfinite(out[9]):
                out[9] = age
        if can_fail and not np.isfinite(out[6]):
            out[6] = age
        if must_fail:
            out[5] = 3
            out[7] = age
            # Even if an earlier minute could fail, every possible earlier
            # or current failure has reached this same fixed price stop.
            adverse_lo = max(adverse_lo, (fill - stop) / adr)
            break

        certain = certain and not can_fail
        close = x[j, 1]
        travel += abs(close - previous)
        previous = close
        detour = max(0., travel - abs(close - origin)) / adr
        favorable = (close - fill) / adr
        close_hi = max(close_hi, favorable)
        chop_hi = max(chop_hi, detour)
        if certain:
            close_lo = max(close_lo, favorable)
            chop_lo = max(chop_lo, detour)
            if close_lo >= .25 - EPS and not np.isfinite(out[10]):
                out[10] = age + 1
        guaranteed_adverse = max(guaranteed_adverse, (fill - x[j, 3]) / adr)
        possible_adverse = max(possible_adverse, (fill - x[j, 2]) / adr)
        if close - origin >= .50 * travel and travel > 0.:
            if guaranteed_adverse <= .125 + EPS:
                clean_hi = max(clean_hi, favorable)
            if certain and possible_adverse <= .125 + EPS:
                clean_lo = max(clean_lo, favorable)
                if clean_lo >= .25 - EPS and not np.isfinite(out[11]):
                    out[11] = age + 1

    out[len(META):] = (cross_lo, cross_hi, close_lo, close_hi, clean_lo, clean_hi,
                      adverse_lo, adverse_hi, chop_lo, chop_hi)
    return out


@njit
def day_paths(ex, frame, adr, increment):
    decisions = (ex.shape[1] - 3) // frame
    out = np.empty((2 * decisions, len(FIELDS)))
    for k in range(decisions):
        t = (k + 1) * frame
        for side_index in range(2):
            out[2*k + side_index] = one_path(ex[side_index], t, frame, adr, increment)
    return out


def bins(lo, hi, head):
    boundaries = np.array(PROBES[head]) - EPS
    return np.searchsorted(boundaries, lo, side="right"), np.searchsorted(boundaries, hi, side="right")
