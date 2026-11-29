"""Causal Wilder ADX and the FX Shopster bands on smoothed ADX."""

from collections import deque
from dataclasses import dataclass
from math import fsum, isfinite
from statistics import pstdev


ADX_LENGTH = 14
TEMA_LENGTH = 789
ADX_BAND_MULTIPLIERS = (-1.618, 1.618, 2.618, 3.618)
MIN_ADX_BAND_BARS = 1 + 2 * ADX_LENGTH - 1 + 3 * (TEMA_LENGTH - 1)


@dataclass(frozen=True, slots=True)
class AdxBandState:
    adx14: float | None = None
    adx14_change: float | None = None
    adx_tema789: float | None = None
    adx_sd789: float | None = None
    adx_position: float | None = None
    adx_above_lower_1618: float | None = None
    adx_above_upper_1618: float | None = None
    adx_above_upper_2618: float | None = None
    adx_above_upper_3618: float | None = None


class _SeededEMA:
    def __init__(self) -> None:
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, sample: float) -> float | None:
        if self.value is not None:
            self.value += (sample - self.value) * (2 / (TEMA_LENGTH + 1))
        else:
            self.seed.append(sample)
            if len(self.seed) == TEMA_LENGTH:
                self.value = fsum(self.seed) / TEMA_LENGTH
                self.seed.clear()
        return self.value


class AdxTemaBands:
    """One clock and price basis. Restart the instance at an evidence gap."""

    def __init__(self) -> None:
        self._prior: tuple[float, float, float] | None = None
        self._moves: list[tuple[float, float, float]] = []
        self._smoothed: tuple[float, float, float] | None = None
        self._reset_adx()

    def _reset_adx(self) -> None:
        self._dx_seed: list[float] = []
        self._adx: float | None = None
        self._stages = (_SeededEMA(), _SeededEMA(), _SeededEMA())
        self._width: deque[float] = deque(maxlen=TEMA_LENGTH)

    def update(self, high: float, low: float, close: float) -> AdxBandState:
        if not all(map(isfinite, (high, low, close))) or not low <= close <= high:
            raise ValueError("ADX requires finite ordered prices")
        prior = self._prior
        self._prior = high, low, close
        if prior is None:
            return AdxBandState()

        previous_high, previous_low, previous_close = prior
        up, down = high - previous_high, previous_low - low
        movement = (
            max(high - low, abs(high - previous_close), abs(low - previous_close)),
            up if up > down and up > 0 else 0.0,
            down if down > up and down > 0 else 0.0,
        )
        if self._smoothed is None:
            self._moves.append(movement)
            if len(self._moves) < ADX_LENGTH:
                return AdxBandState()
            self._smoothed = tuple(fsum(values) for values in zip(*self._moves, strict=True))
            self._moves.clear()
        else:
            self._smoothed = tuple(
                smoothed - smoothed / ADX_LENGTH + value
                for smoothed, value in zip(self._smoothed, movement, strict=True)
            )
        tr, plus, minus = self._smoothed
        if not all(map(isfinite, self._smoothed)):
            raise ValueError("nonfinite Wilder movement")
        if tr <= 0 or plus + minus <= 0:
            self._reset_adx()
            return AdxBandState()
        dx = 100 * (abs(plus - minus) / (plus + minus))
        previous_adx = self._adx
        if previous_adx is None:
            self._dx_seed.append(dx)
            if len(self._dx_seed) < ADX_LENGTH:
                return AdxBandState()
            self._adx = fsum(self._dx_seed) / ADX_LENGTH
            self._dx_seed.clear()
        else:
            self._adx = (previous_adx * (ADX_LENGTH - 1) + dx) / ADX_LENGTH
        level = self._adx
        change = None if previous_adx is None else level - previous_adx
        self._width.append(level)

        first = self._stages[0].update(level)
        second = None if first is None else self._stages[1].update(first)
        third = None if second is None else self._stages[2].update(second)
        if third is None:
            return AdxBandState(level, change)
        tema = 3 * first - 3 * second + third
        width = pstdev(self._width)
        if width <= 0:
            return AdxBandState(level, change, tema, width)
        position = (level - tema) / width
        return AdxBandState(
            level, change, tema, width, position,
            *(position - multiplier for multiplier in ADX_BAND_MULTIPLIERS),
        )
