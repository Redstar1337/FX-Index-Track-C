"""Compare chronological policies on the same opportunity roster and cash basis."""

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from enum import IntEnum
from hashlib import sha256
import json
from math import fsum, isfinite

import numpy as np


DAY_MS = 86_400_000
EPOCH = date(1970, 1, 1)
DISPOSITIONS = frozenset(("closed", "nonfill", "no_order", "unresolved"))


class CashStatus(IntEnum):
    CLOSED = 0
    NONFILL = 1
    UNRESOLVED = 2


@dataclass(frozen=True, slots=True)
class BookScope:
    family: str
    market: str
    frame: str
    sleeve: str
    cohort: str
    cash_unit: str
    capital_id: str
    start: date
    end: date
    evidence_cutoff_ms: int
    coverage_id: str

    def __post_init__(self):
        names = (self.family, self.market, self.frame, self.sleeve, self.cohort,
                 self.cash_unit, self.capital_id, self.coverage_id)
        if (type(self.start) is not date or type(self.end) is not date or self.start >= self.end
                or not all(isinstance(value, str) and value for value in names)):
            raise ValueError("A book requires a dated scope, admitted coverage and fixed cash and capital conventions")
        if type(self.evidence_cutoff_ms) is not int or self.evidence_cutoff_ms < (self.end - EPOCH).days * DAY_MS:
            raise ValueError("The evidence cutoff must cover the scoring window")


@dataclass(frozen=True, slots=True)
class BookCash:
    """Cash from one admitted parent, using its shared roster clock.

    On an unresolved path, known_cash contains only observed cash events.
    Both evidence bounds are for the total payoff, including that cash.
    """

    parent: str
    roster_ms: int
    disposition: str
    known_cash: float | None = None
    evidence_ms: int | None = None
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        if (not isinstance(self.parent, str) or not self.parent or type(self.roster_ms) is not int
                or self.disposition not in DISPOSITIONS):
            raise ValueError("Unsupported opportunity identity or disposition")
        values = (self.known_cash, self.lower, self.upper)
        if any(value is not None and (isinstance(value, bool) or not isfinite(value)) for value in values):
            raise ValueError("Cash and price-supported bounds must be finite")
        if self.evidence_ms is not None and (type(self.evidence_ms) is not int or self.evidence_ms < self.roster_ms):
            raise ValueError("Evidence must be available at or after the opportunity clock")
        if any(value is not None for value in values) and self.evidence_ms is None:
            raise ValueError("Reported cash and bounds require an evidence clock")
        if self.disposition == "unresolved":
            if self.lower is not None and self.upper is not None and self.lower > self.upper:
                raise ValueError("The payoff interval is reversed")
        elif self.known_cash is None or self.lower is not None or self.upper is not None:
            raise ValueError("A resolved row requires an exact cash value")
        elif self.disposition != "closed" and self.known_cash != 0:
            raise ValueError("A witnessed nonfill or absent order has zero payoff")


class _Totals:
    def __init__(self):
        self.counts = dict.fromkeys(sorted(DISPOSITIONS), 0)
        self.known_cash = 0.
        self.lower = 0.
        self.upper = 0.

    def add(self, row):
        self.counts[row.disposition] += 1
        if row.known_cash is not None:
            self.known_cash += row.known_cash
        lower = row.lower if row.disposition == "unresolved" else row.known_cash
        upper = row.upper if row.disposition == "unresolved" else row.known_cash
        self.lower = None if self.lower is None or lower is None else self.lower + lower
        self.upper = None if self.upper is None or upper is None else self.upper + upper


def _combined(totals, days):
    lower = fsum(row.lower for row in totals) if all(row.lower is not None for row in totals) else None
    upper = fsum(row.upper for row in totals) if all(row.upper is not None for row in totals) else None
    known = fsum(row.known_cash for row in totals)
    counts = {status: sum(row.counts[status] for row in totals) for status in sorted(DISPOSITIONS)}
    return {"counts": counts, "known_cash_is_complete": counts["unresolved"] == 0,
            "known_cash": known, "payoff_lower": lower, "payoff_upper": upper,
            "known_cash_per_day": known / days,
            "payoff_lower_per_day": lower / days if lower is not None else None,
            "payoff_upper_per_day": upper / days if upper is not None else None}


def compare_books(reference_scope, reference, challenger_scope, challenger):
    """Stream two complete sorted books in common roster order.

    Cash is attributed to the roster day for paired inference. The scope
    identifies the upstream coverage receipt that admits this roster.
    This compares payoff over calendar time, separate from a NAV path.
    """
    if reference_scope != challenger_scope:
        raise ValueError("Books differ in scope or capital convention")
    scope = reference_scope
    lo = (scope.start - EPOCH).days * DAY_MS
    hi = (scope.end - EPOCH).days * DAY_MS
    weeks = {}
    digest = sha256()
    previous = None
    seen = set()
    for left, right in zip(reference, challenger, strict=True):
        key = (left.roster_ms, left.parent)
        if key != (right.roster_ms, right.parent):
            raise ValueError("Books differ in opportunity identity or clock")
        if left.parent in seen or (previous is not None and previous >= key):
            raise ValueError("Opportunity identities must be unique and sorted by clock")
        if not lo <= left.roster_ms < hi:
            raise ValueError("Opportunity falls outside the scoring window")
        if any(row.evidence_ms is not None and row.evidence_ms >= scope.evidence_cutoff_ms for row in (left, right)):
            raise ValueError("A book uses evidence beyond the declared cutoff")
        previous = key
        seen.add(left.parent)
        digest.update((json.dumps(key, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        day = EPOCH + timedelta(days=left.roster_ms // DAY_MS)
        monday = day - timedelta(days=day.weekday())
        if monday not in weeks:
            weeks[monday] = (_Totals(), _Totals())
        baseline, candidate = weeks[monday]
        baseline.add(left)
        candidate.add(right)

    return _result(scope, weeks, digest.hexdigest(), "json-parent-utc-ms")


def compare_cash_control(scope, roster_ms, sides, event_rows, disposition, known_cash, evidence_ms,
                         *, lower=None, upper=None):
    """Compare a sparse execution ledger with cash on one native-sleeve roster.

    Absent execution rows count as policy no-orders. Executed rows use their
    roster index, including entries with unknown execution or payoff.
    NaN is missing observed cash or an unbounded total payoff. The evidence
    clock covers all amounts on that row. A missing clock is -1.
    """
    lo = (scope.start - EPOCH).days * DAY_MS
    hi = (scope.end - EPOCH).days * DAY_MS
    if (not np.issubdtype(roster_ms.dtype, np.signedinteger)
            or roster_ms.shape != sides.shape or roster_ms.ndim != 1
            or np.any(np.diff(roster_ms) <= 0) or np.any((roster_ms < lo) | (roster_ms >= hi))
            or np.any((sides != -1) & (sides != 1))):
        raise ValueError("The signed roster must have unique ascending UTC clocks")
    if (not np.issubdtype(event_rows.dtype, np.signedinteger) or event_rows.ndim != 1
            or not event_rows.shape == disposition.shape == known_cash.shape == evidence_ms.shape
            or np.any(np.diff(event_rows) <= 0) or np.any((event_rows < 0) | (event_rows >= len(roster_ms)))):
        raise ValueError("Each execution row must bind to a unique roster row")
    if (not np.isin(disposition, [CashStatus.CLOSED, CashStatus.NONFILL, CashStatus.UNRESOLVED]).all()
            or not np.issubdtype(evidence_ms.dtype, np.signedinteger)):
        raise ValueError("Unrecognized cash disposition or evidence clock")

    exact = disposition != CashStatus.UNRESOLVED
    has_cash = np.isfinite(known_cash)
    if (np.isinf(known_cash).any() or np.any(exact & ~has_cash)
            or np.any((disposition == CashStatus.NONFILL) & (known_cash != 0))
            or np.any(has_cash & (evidence_ms == -1)) or np.any(evidence_ms >= scope.evidence_cutoff_ms)
            or np.any((evidence_ms != -1) & (evidence_ms < roster_ms[event_rows]))):
        raise ValueError("Cash is missing, unproven or outside the evidence window")
    bounds = tuple(value if value is not None else np.full(len(event_rows), np.nan)
                   for value in (lower, upper))
    if any(value.shape != known_cash.shape or np.isinf(value).any()
           or np.any(np.isfinite(value) & (exact | (evidence_ms < 0))) for value in bounds):
        raise ValueError("Payoff bounds require evidenced unresolved rows")
    if np.any(bounds[0] > bounds[1]):
        raise ValueError("The payoff interval is reversed")

    first_monday = scope.start - timedelta(days=scope.start.weekday())
    monday_ms = (first_monday - EPOCH).days * DAY_MS
    week_index = (roster_ms - monday_ms) // (7 * DAY_MS)
    event_week = week_index[event_rows]
    size = ((scope.end - first_monday).days + 6) // 7
    roster_counts = np.bincount(week_index, minlength=size)
    event_counts = np.bincount(event_week, minlength=size)
    known = np.bincount(event_week[has_cash], weights=known_cash[has_cash], minlength=size)
    limits = []
    for bound in bounds:
        payoff = np.where(exact, known_cash, bound)
        supported = np.isfinite(payoff)
        sums = np.bincount(event_week[supported], weights=payoff[supported], minlength=size)
        missing = np.bincount(event_week[~supported], minlength=size)
        limits.append([None if count else float(value) for value, count in zip(sums, missing, strict=True)])
    counts = {status.name.lower(): np.bincount(event_week[disposition == status], minlength=size)
              for status in (CashStatus.CLOSED, CashStatus.NONFILL, CashStatus.UNRESOLVED)}
    counts["no_order"] = roster_counts - event_counts
    weeks = {}
    for index in range(size):
        week = first_monday + timedelta(days=7 * index)
        cash, policy = _Totals(), _Totals()
        cash.counts["no_order"] = int(roster_counts[index])
        policy.counts = {status: int(values[index]) for status, values in counts.items()}
        policy.known_cash = float(known[index])
        policy.lower, policy.upper = (bound[index] for bound in limits)
        weeks[week] = (cash, policy)
    digest = sha256()
    digest.update(roster_ms.astype("<i8", copy=False).tobytes())
    digest.update(sides.astype("i1", copy=False).tobytes())
    return _result(scope, weeks, digest.hexdigest(), "utc-ms-le64-then-int8-side")


def _result(scope, weeks, roster_sha256, roster_encoding):
    days = (scope.end - scope.start).days
    control = _combined([pair[0] for pair in weeks.values()], days)
    alternative = _combined([pair[1] for pair in weeks.values()], days)
    difference = {}
    for name, inverse in (("lower", "upper"), ("upper", "lower")):
        first, second = alternative[f"payoff_{name}"], control[f"payoff_{inverse}"]
        delta = first - second if first is not None and second is not None else None
        difference[f"payoff_{name}"] = delta
        difference[f"payoff_{name}_per_day"] = delta / days if delta is not None else None
    weekly = []
    monday = scope.start - timedelta(days=scope.start.weekday())
    while monday < scope.end:
        stop = monday + timedelta(days=7)
        count = (min(stop, scope.end) - max(monday, scope.start)).days
        pair = weeks.get(monday)
        weekly.append({"week_utc": monday.isoformat(), "calendar_days": count,
                       "reference": _combined([pair[0]] if pair else [], count),
                       "challenger": _combined([pair[1]] if pair else [], count)})
        monday = stop
    identity = asdict(scope)
    identity.update(start=scope.start.isoformat(), end=scope.end.isoformat())
    return {"scope": identity, "calendar_days": days, "roster_sha256": roster_sha256, "roster_encoding": roster_encoding,
            "reference": control, "challenger": alternative, "difference": difference, "weeks": weekly}
