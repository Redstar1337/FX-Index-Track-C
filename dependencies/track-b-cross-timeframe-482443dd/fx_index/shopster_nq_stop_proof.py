"""Index certain stop touches on observed paired NQ proxy minutes."""

from math import isfinite
from numbers import Real

import numpy as np


_MINUTE_MS = 60_000
_BLOCK_SIZE = 1_024


def _finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    return float(value)


class StopWitnessIndex:
    """Find proof of a resting stop from supported pairs of CFD candles.

    Supply only observed pairs, with strictly increasing UTC minute openings.
    Gaps are omitted and a later observed minute can still witness the stop.
    A witness gives the latest time by which the stop must have triggered
    under the modeled spread. Fill time and payoff inside a gap or a
    possibly touching minute remain unresolved.
    """

    def __init__(
        self,
        minute_ms: np.ndarray,
        bid_open: np.ndarray,
        bid_high: np.ndarray,
        bid_low: np.ndarray,
        ask_open: np.ndarray,
        ask_high: np.ndarray,
        ask_low: np.ndarray,
        spread_points: float,
    ) -> None:
        clock = np.asarray(minute_ms)
        if clock.ndim != 1 or clock.dtype.kind not in "iu":
            raise ValueError("minute_ms must be a one-dimensional integer array")
        if (np.any(clock % _MINUTE_MS) or np.any(clock[1:] <= clock[:-1])
                or (clock.size and int(clock[-1]) > np.iinfo(np.int64).max)):
            raise ValueError("minute_ms must contain increasing supported UTC minute openings")
        self._clock = clock.astype(np.int64, copy=True)

        prices = []
        for column in (bid_open, bid_high, bid_low, ask_open, ask_high, ask_low):
            values = np.asarray(column)
            if values.shape != clock.shape or values.dtype.kind not in "iuf":
                raise ValueError("quote columns must be real arrays aligned with minute_ms")
            values = values.astype(np.float64, copy=False)
            if not np.isfinite(values).all():
                raise ValueError("quote columns must contain only finite values")
            prices.append(values)
        bid_open, bid_high, bid_low, ask_open, ask_high, ask_low = prices
        if (np.any(bid_low > bid_open) or np.any(bid_open > bid_high)
                or np.any(ask_low > ask_open) or np.any(ask_open > ask_high)):
            raise ValueError("quote opens must lie within their sided lows and highs")

        spread = _finite_scalar(spread_points, "spread_points")
        if spread < 0:
            raise ValueError("spread_points must be nonnegative")
        half_spread = spread / 2
        try:
            with np.errstate(over="raise"):
                midpoint_open = (bid_open + ask_open) / 2
                cross_low_high = bid_low + ask_high
                cross_high_low = bid_high + ask_low
                # ReferenceReplay._liquidation uses crossed extrema as its certain
                # bound. Use side-signed prices so both sides test <= side * stop.
                certain_long = np.minimum(cross_low_high, cross_high_low) / 2
                certain_short = np.maximum(cross_low_high, cross_high_low) / 2
                self._thresholds = {
                    1: np.minimum(midpoint_open - half_spread, certain_long - half_spread),
                    -1: np.minimum(-(midpoint_open + half_spread), -(certain_short + half_spread)),
                }
        except FloatingPointError as exc:
            raise ValueError("modeled stop quote is out of range") from exc

        block_starts = np.arange(0, clock.size, _BLOCK_SIZE)
        self._block_minima = {
            side: np.minimum.reduceat(thresholds, block_starts)
            for side, thresholds in self._thresholds.items()
        }

    def first_certain_touch(self, side: int, stop: float, *, start_ms: int) -> int | None:
        """Return the close time of the first witness whose opening is at or after start_ms."""
        if isinstance(side, bool) or not isinstance(side, (int, np.integer)) or side not in (1, -1):
            raise ValueError("side must be 1 (long) or -1 (short)")
        stop = int(side) * _finite_scalar(stop, "stop")
        if isinstance(start_ms, bool) or not isinstance(start_ms, (int, np.integer)):
            raise ValueError("start_ms must be an integer UTC timestamp in milliseconds")
        start_ms = int(start_ms)
        if not self._clock.size or start_ms > int(self._clock[-1]):
            return None
        first = 0 if start_ms <= int(self._clock[0]) else int(self._clock.searchsorted(start_ms))

        thresholds = self._thresholds[side]
        next_block = first // _BLOCK_SIZE + 1
        hits = np.flatnonzero(thresholds[first:next_block * _BLOCK_SIZE] <= stop)
        if hits.size:
            return int(self._clock[first + hits[0]]) + _MINUTE_MS

        # Skip all later blocks whose best bound still falls short of the stop.
        later_blocks = np.flatnonzero(self._block_minima[side][next_block:] <= stop)
        if not later_blocks.size:
            return None
        first = (next_block + later_blocks[0]) * _BLOCK_SIZE
        hits = np.flatnonzero(thresholds[first:first + _BLOCK_SIZE] <= stop)
        return int(self._clock[first + hits[0]]) + _MINUTE_MS
