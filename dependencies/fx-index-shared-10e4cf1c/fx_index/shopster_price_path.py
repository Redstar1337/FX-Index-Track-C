"""Price-path inputs on an already admitted, completed Shopster clock."""

from decimal import Decimal, localcontext
from math import isfinite

import numpy as np


VR_BARS, VARIANCE_LAG, EFFECTIVE_BARS, ZONE_BARS = 63, 5, 20, 20


def log_returns(closes, count):
    """Return consecutive log changes from a bound window of positive closes."""
    close = np.asarray(closes, dtype=float)
    if close.shape != (count + 1,) or not np.isfinite(close).all() or np.any(close <= 0):
        return None
    previous, current = close[:-1], close[1:]
    with np.errstate(over="ignore", divide="ignore"):
        relative = (current - previous) / previous
        nearby = np.abs(relative) < .5
        changes = np.log(current) - np.log(previous)
        changes[nearby] = np.log1p(relative[nearby])
    return changes


def variance_ratio(closes):
    returns = log_returns(closes, VR_BARS)
    if returns is None:
        return None
    scale = np.max(np.abs(returns))
    if scale == 0.:
        return None
    r = returns / scale
    variance = float(r.var(ddof=1))
    if variance == 0.:
        return None
    overlapping = np.convolve(r, np.ones(VARIANCE_LAG), mode="valid")
    return float(overlapping.var(ddof=1)) / (VARIANCE_LAG * variance)


def effective_bars(closes):
    returns = log_returns(closes, EFFECTIVE_BARS)
    if returns is None:
        return None
    scale = np.max(np.abs(returns))
    if scale == 0.:
        return None
    squared = (returns / scale) ** 2
    return float(squared.sum() ** 2 / (squared @ squared))


def zone_count(closes, lower, upper, known):
    """Use bounds that were known at each original close, inclusive of both edges."""
    close, lo, hi = (np.asarray(v, dtype=float) for v in (closes, lower, upper))
    visible = np.asarray(known, dtype=bool)
    if any(v.shape != (ZONE_BARS,) for v in (close, lo, hi, visible)) or not visible.all():
        return None
    if not all(np.isfinite(v).all() for v in (close, lo, hi)) or np.any(close <= 0) or np.any(lo >= hi):
        return None
    return int(np.count_nonzero((lo <= close) & (close <= hi)))


def retest_zone(a, b, side, minimum):
    """Return the proper price-ordered bounds of the native retracement zone."""
    if side not in (-1, 1) or not all(isfinite(v) and v > 0 for v in (a, b, minimum)) or minimum >= 1:
        return None
    if side * (b - a) <= 0:
        return None
    partial = b - minimum * (b - a)
    lo, hi = sorted((a, partial))
    return (lo, hi) if lo < hi else None


def conditional_exit_time(lower, spot, upper, sigma, horizon=1.):
    """Zero-arithmetic-drift time divided by the declared reference bar horizon."""
    values = tuple(Decimal(x) if isinstance(x, (str, Decimal)) else Decimal.from_float(float(x))
                   for x in (lower, spot, upper, sigma, horizon))
    lo, current, hi, sd, reference = values
    if not all(x.is_finite() for x in values) or not (0 < lo < current < hi and sd > 0 and reference > 0):
        return None
    # Work on the exact input floats with enough precision for tightly spaced barriers.
    # The logarithmic terms cancel to second order near the spot.
    with localcontext() as ctx:
        ctx.prec = 85
        up, down = (hi / current).ln(), (current / lo).ln()
        p = (current - lo) / (hi - lo)
        value = float(2 * (down - (up + down) * p) / (sd * sd * reference))
    return value if isfinite(value) and value > 0 else None
