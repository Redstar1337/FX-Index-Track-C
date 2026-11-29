"""Bind replay availability to source clocks and explicit calendar evidence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
import json
import re

import numpy as np


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class CalendarState(IntEnum):
    UNKNOWN = 0
    OPEN = 1
    CLOSED = 2


@dataclass(frozen=True, slots=True)
class CalendarInterval:
    """An exclusive UTC-minute span supported by one calendar receipt."""

    start_minute: int
    end_minute: int
    state: CalendarState
    evidence_id: str | None = None

    def __post_init__(self) -> None:
        if self.start_minute >= self.end_minute:
            raise ValueError("calendar intervals must have positive duration")
        try:
            state = CalendarState(self.state)
        except ValueError as exc:
            raise ValueError("unknown calendar state") from exc
        object.__setattr__(self, "state", state)
        if state is not CalendarState.UNKNOWN and not self.evidence_id:
            raise ValueError("OPEN and CLOSED intervals need an evidence id")


@dataclass(frozen=True, slots=True)
class HistoricalCalendar:
    instrument: str
    receipt_sha256: str
    intervals: tuple[CalendarInterval, ...]

    def __post_init__(self) -> None:
        if not self.instrument or not _SHA256.fullmatch(self.receipt_sha256):
            raise ValueError("calendar evidence needs an instrument and SHA-256 receipt")
        previous_end: int | None = None
        for interval in self.intervals:
            if previous_end is not None and interval.start_minute < previous_end:
                raise ValueError("calendar evidence intervals must not overlap")
            previous_end = interval.end_minute


@dataclass(frozen=True, slots=True)
class AvailabilityGap:
    start_minute: int
    end_minute: int
    state: CalendarState
    evidence_ids: tuple[str, ...]
    boundary_index: int


@dataclass(frozen=True, slots=True)
class AvailabilityBinding:
    instrument: str
    source_receipt_sha256: str
    calendar_receipt_sha256: str | None
    coverage_start_minute: int
    coverage_end_minute: int
    observed_minute_sha256: str
    boundaries: np.ndarray
    boundary_states: np.ndarray
    boundary_evidence_indices: np.ndarray
    boundary_gap_end_minutes: np.ndarray
    gaps: tuple[AvailabilityGap, ...]
    binding_sha256: str

    def last_available(self, last_observation_indices: np.ndarray) -> np.ndarray:
        """Return strict physical source-block ends for observed row indices."""
        indices = np.asarray(last_observation_indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.boundaries[-1]):
            raise ValueError("last-observation indices are outside the bound source rows")
        blocks = np.searchsorted(self.boundaries, indices, side="right")
        return self.boundaries[blocks]

    def replay_inputs(self, last_observation_indices: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return strict block ends plus the state/evidence arrays for replay."""
        return (self.last_available(last_observation_indices), self.boundary_states,
                self.boundary_evidence_indices, self.boundary_gap_end_minutes)

    def receipt(self) -> dict:
        counts = {state.name.lower(): 0 for state in CalendarState}
        for gap in self.gaps:
            counts[gap.state.name.lower()] += 1
        return {
            "instrument": self.instrument,
            "source_receipt_sha256": self.source_receipt_sha256,
            "calendar_receipt_sha256": self.calendar_receipt_sha256,
            "coverage_start_minute": self.coverage_start_minute,
            "coverage_end_minute": self.coverage_end_minute,
            "observed_minute_sha256": self.observed_minute_sha256,
            "physical_boundary_count": len(self.boundaries),
            "gap_count_by_calendar_state": counts,
            "gap_count": len(self.gaps),
            "binding_sha256": self.binding_sha256,
        }

    def write_gaps(self, path) -> str:
        """Write a compact auditable gap ledger and return its SHA-256."""
        digest = sha256()
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for index, gap in enumerate(self.gaps):
                line = json.dumps({
                    "availability_evidence_index": index,
                    "boundary_index": gap.boundary_index,
                    "start_minute": gap.start_minute,
                    "end_minute_exclusive": gap.end_minute,
                    "calendar_state": gap.state.name,
                    "evidence_ids": list(gap.evidence_ids),
                    "source_receipt_sha256": self.source_receipt_sha256,
                    "calendar_receipt_sha256": self.calendar_receipt_sha256,
                    "availability_binding_sha256": self.binding_sha256,
                }, sort_keys=True, separators=(",", ":")) + "\n"
                stream.write(line)
                digest.update(line.encode("utf-8"))
        return digest.hexdigest()


def _classify(start: int, end: int, calendar: HistoricalCalendar | None):
    if calendar is None:
        return CalendarState.UNKNOWN, ()
    cursor = start
    states: set[CalendarState] = set()
    evidence: set[str] = set()
    for interval in calendar.intervals:
        if interval.end_minute <= cursor:
            continue
        if interval.start_minute >= end:
            break
        if interval.start_minute > cursor:
            return CalendarState.UNKNOWN, tuple(sorted(evidence))
        states.add(interval.state)
        if interval.evidence_id:
            evidence.add(interval.evidence_id)
        cursor = min(end, interval.end_minute)
        if cursor == end:
            break
    if cursor != end or len(states) != 1 or CalendarState.UNKNOWN in states:
        return CalendarState.UNKNOWN, tuple(sorted(evidence))
    return next(iter(states)), tuple(sorted(evidence))


def bind_availability(
    instrument: str,
    source_receipt_sha256: str,
    observed_minutes: np.ndarray,
    coverage_start_minute: int,
    coverage_end_minute: int,
    calendar: HistoricalCalendar | None = None,
    *,
    source_minutes: np.ndarray | None = None,
) -> AvailabilityBinding:
    """Bind strict UTC blocks; absent minutes stay UNKNOWN without full evidence.

    `boundary_states` is indexed by the physical block end index used by the
    replay kernel. Its array length is `len(observed_minutes) + 1`. The return
    object's `last_available` method rebuilds the parallel boundary array for
    bars without changing the legacy analytical/session boundaries.
    Optional source minutes let even rejected raw observations contradict a
    calendar closure while remaining ineligible for execution.
    """
    if not instrument or not _SHA256.fullmatch(source_receipt_sha256):
        raise ValueError("source availability needs an instrument and receipt SHA-256")
    if coverage_start_minute >= coverage_end_minute:
        raise ValueError("availability coverage must have positive duration")
    if calendar is not None and calendar.instrument != instrument:
        raise ValueError("calendar instrument differs from the source instrument")
    raw_observed = np.asarray(observed_minutes)
    if raw_observed.dtype.kind not in "iu":
        raise ValueError("observed clock must use whole UTC minutes")
    observed = np.asarray(raw_observed, dtype=np.int64)
    if (observed.ndim != 1 or not len(observed)
            or np.any(np.diff(observed) <= 0)
            or np.any(observed < coverage_start_minute)
            or np.any(observed >= coverage_end_minute)):
        raise ValueError("observed UTC minutes must be nonempty, increasing, and inside coverage")

    if calendar is not None:
        clocks = (observed,)
        if source_minutes is not None:
            if (source_minutes.ndim != 1 or not np.issubdtype(source_minutes.dtype, np.signedinteger)
                    or np.any(np.diff(source_minutes) <= 0)
                    or np.any((source_minutes < coverage_start_minute) | (source_minutes >= coverage_end_minute))):
                raise ValueError("raw contradiction clocks must be sorted UTC minutes inside coverage")
            clocks += (source_minutes,)
        for interval in calendar.intervals:
            if interval.start_minute < coverage_start_minute or interval.end_minute > coverage_end_minute:
                raise ValueError("calendar evidence extends outside the bound coverage window")
            if interval.state is CalendarState.CLOSED:
                for clock in clocks:
                    left = np.searchsorted(clock, interval.start_minute, side="left")
                    right = np.searchsorted(clock, interval.end_minute, side="left")
                    if left < right:
                        raise ValueError("source quotes contradict a CLOSED calendar interval")

    boundaries = np.r_[np.flatnonzero(np.diff(observed) != 1) + 1, len(observed)].astype(np.int64)
    boundary_states = np.full(len(observed) + 1, CalendarState.UNKNOWN, dtype=np.uint8)
    boundary_evidence = np.full(len(observed) + 1, -1, dtype=np.int32)
    boundary_gap_end = np.full(len(observed) + 1, -1, dtype=np.int64)
    gaps: list[AvailabilityGap] = []

    def add_gap(start: int, end: int, boundary_index: int) -> None:
        if start >= end:
            return
        state, evidence_ids = _classify(start, end, calendar)
        index = len(gaps)
        gaps.append(AvailabilityGap(start, end, state, evidence_ids, boundary_index))
        boundary_states[boundary_index] = state
        boundary_evidence[boundary_index] = index
        boundary_gap_end[boundary_index] = end

    add_gap(coverage_start_minute, int(observed[0]), 0)
    for block_end in boundaries:
        if block_end < len(observed):
            add_gap(int(observed[block_end - 1]) + 1, int(observed[block_end]), int(block_end))
    add_gap(int(observed[-1]) + 1, coverage_end_minute, len(observed))

    observed_hash = sha256(observed.astype("<i8", copy=False).tobytes()).hexdigest()
    calendar_hash = calendar.receipt_sha256 if calendar is not None else None
    binding = sha256()
    metadata = {
        "instrument": instrument,
        "source_receipt_sha256": source_receipt_sha256,
        "calendar_receipt_sha256": calendar_hash,
        "coverage_start_minute": coverage_start_minute,
        "coverage_end_minute": coverage_end_minute,
        "observed_minute_sha256": observed_hash,
    }
    binding.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for gap in gaps:
        row = {
            "start_minute": gap.start_minute,
            "end_minute": gap.end_minute,
            "state": gap.state.name,
            "evidence_ids": gap.evidence_ids,
            "boundary_index": gap.boundary_index,
        }
        binding.update(b"\n")
        binding.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    return AvailabilityBinding(
        instrument, source_receipt_sha256, calendar_hash, coverage_start_minute, coverage_end_minute,
        observed_hash, boundaries, boundary_states, boundary_evidence, boundary_gap_end,
        tuple(gaps), binding.hexdigest(),
    )
