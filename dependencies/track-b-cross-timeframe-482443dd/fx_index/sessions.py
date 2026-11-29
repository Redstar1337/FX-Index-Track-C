"""Local-time windows for entry eligibility."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo


@dataclass(frozen=True, slots=True)
class EntryWindow:
    name: str
    zone: str
    opens: time
    closes: time

    def __post_init__(self) -> None:
        if not self.name or self.opens.tzinfo is not None or self.closes.tzinfo is not None:
            raise ValueError("entry windows require a name and local wall times")
        if self.opens >= self.closes:
            raise ValueError("use a single local date per entry window")

    def contains(self, stamp: datetime) -> bool:
        if stamp.utcoffset() != timedelta(0):
            raise ValueError("entry clocks must be UTC")
        local = stamp.astimezone(ZoneInfo(self.zone)).time()
        return self.opens <= local < self.closes


LONDON_NEW_YORK = (
    EntryWindow("London", "Europe/London", time(8), time(17)),
    EntryWindow("New York", "America/New_York", time(8), time(17)),
)


def entry_sessions(
    decision: datetime,
    opening: datetime,
    windows: tuple[EntryWindow, ...] = LONDON_NEW_YORK,
) -> frozenset[str]:
    """Return windows covering both the decision and its scheduled entry opening."""
    if opening < decision:
        raise ValueError("opening precedes decision")
    return frozenset(window.name for window in windows if window.contains(decision) and window.contains(opening))
