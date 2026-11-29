"""Fib projections and their point-in-time held-position inputs."""

from dataclasses import dataclass
from decimal import Decimal
from math import floor, isfinite

FINALS = (4.236, 5.76, 6.85)
RATIOS = (1.618, 2.618, 3.14, *FINALS)
_NAMES = tuple(str(ratio).replace(".", "_") for ratio in RATIOS)
FIB_FEATURES = (
    *(f"fib_{name}_distance_tr20" for name in _NAMES),
    *(f"fib_{name}_reached" for name in _NAMES),
)


def validate_final(final: float | None) -> None:
    """Validate the historical fixed-ladder identifier on stored samples."""
    if final is not None and final not in FINALS:
        raise ValueError("expected expansion final 4.236, 5.76, or 6.85")


def round_to_tick(value: float, tick: float) -> float:
    index = floor(value / tick + 0.5)
    # Form the grid price before converting back to the comparison type.
    return float(index * Decimal(str(tick)))


@dataclass(frozen=True, slots=True)
class ExpansionBasis:
    origin: float
    leg: float
    tick: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) and value > 0 for value in (self.origin, self.leg, self.tick)):
            raise ValueError("invalid expansion basis")

    def levels(self, side: int) -> tuple[float | None, ...]:
        if side not in (-1, 1):
            raise ValueError("expansion requires a trade side")
        levels = []
        for ratio in RATIOS:
            raw = self.origin + side * self.leg * ratio
            rounded = round_to_tick(raw, self.tick) if raw > 0 and isfinite(raw / self.tick) else 0.0
            levels.append(rounded if rounded > 0 else None)
        return tuple(levels)


def context(levels: tuple[float | None, ...], *, side: int, quote: float,
            furthest: float, tr20: float) -> tuple[float | None, ...]:
    """Describe each level using the close and the witnessed path since entry."""
    distances = tuple(None if level is None else side * (level - quote) / tr20 for level in levels)
    reached = tuple(None if level is None else float(furthest >= side * level) for level in levels)
    return (*distances, *reached)
