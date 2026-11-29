"""Read supported Shopster development quotes and certify later flatness."""

from bisect import bisect_left

import numpy as np
import pyarrow.parquet as pq

from . import cfd_quotes, shopster_cfd
from .paired_archive import _tape
from .shopster import market
from .shopster_development import BEGIN, COLUMNS, MINUTE, MINUTE_MS, VALIDATION, _ms, _schedule
from .shopster_nq_close_witness import CloseWitness, _always_closes, _opening_known
from .shopster_nq_development import _coverage, tape_boundaries
from .shopster_nq_stop_proof import StopWitnessIndex


def load_market_quotes(pair, path, start, end):
    """Follow the same strict availability cutoff on FX and CFD input."""
    if not BEGIN <= start < end <= VALIDATION:
        raise ValueError("The reader is limited to development through 2021")
    cfd = pair in cfd_quotes.PROXIES
    columns = cfd_quotes.COLUMNS if cfd else COLUMNS
    lower, upper = _ms(start), _ms(end) - MINUTE_MS
    table = pq.read_table(path, columns=list(columns), use_threads=False,
                          filters=[("minute_ms", ">=", lower), ("minute_ms", "<", upper)])
    if not len(table) or any(table[name].null_count for name in columns):
        raise ValueError(f"No supported paired source for {pair} in the requested window")
    quotes = {name: table[name].to_numpy() for name in columns}
    clock = quotes["minute_ms"]
    if np.any(clock % MINUTE_MS) or np.any(clock[1:] <= clock[:-1]) or clock[0] < lower or clock[-1] >= upper:
        raise ValueError("Paired minutes must match the ordered UTC development grid")
    coverage = {"paired_source_minutes": len(clock)}
    if cfd:
        coverage["clock_policy"] = "Observed paired CFD minutes, closures and missing intervals unclassified"
        coverage["equal_open_minutes"] = int(np.count_nonzero(quotes["bid_open"] == quotes["ask_open"]))
    else:
        schedule = _schedule(end, np)
        schedule = schedule[schedule.searchsorted(lower):schedule.searchsorted(upper)]
        scheduled = np.isin(clock, schedule)
        conflicts = quotes["same_ms_price_conflict"]
        valid = scheduled & ~conflicts
        coverage.update(clock_policy="Archived FX NY 17:00 weekday grid with conflict minutes withheld",
                        expected_schedule_minutes=len(schedule),
                        missing_schedule_minutes=len(schedule) - int(np.count_nonzero(scheduled)),
                        off_schedule_minutes=int(np.count_nonzero(~scheduled)),
                        conflicting_schedule_minutes=int(np.count_nonzero(scheduled & conflicts)))
        quotes = {name: values[valid] for name, values in quotes.items()}
    if not len(quotes["minute_ms"]):
        raise ValueError("The development clock contains no eligible paired minutes")
    return quotes, {**coverage, **_coverage(quotes)}


def observed_minutes(pair, quotes, end, *, min_size=21):
    """Every span has only consecutive observed UTC minutes before its sentinel."""
    clock = quotes["minute_ms"]
    edges = tape_boundaries(quotes)
    cfd = pair in cfd_quotes.PROXIES
    columns = cfd_quotes.COLUMNS if cfd else COLUMNS
    for left, right in zip(edges, edges[1:]):
        if right - left < min_size:
            continue
        start = int(clock[left])
        next_minute = int(clock[right - 1]) + MINUTE_MS
        missing = next_minute if right < len(clock) and next_minute + MINUTE_MS < _ms(end) else None
        parts = tuple(quotes[name][left:right] for name in columns)
        yield start, _tape(pair, [parts], missing, cfd)


def signal_candles(minutes, frame):
    """Use full UTC buckets of consecutive paired minutes only."""
    if frame == 1:
        return minutes
    if isinstance(minutes, shopster_cfd.Tape):
        return shopster_cfd.derive(minutes, frame)
    # The FX reader's span ends before any appended missing-slot sentinel.
    # Trim both sides to whole UTC buckets, so market.derive cannot summarize
    # a shortened bucket or a missing minute as a candle.
    slots = minutes.slots
    if slots[-1].bar is None:
        slots = slots[:-1]
    width = frame * MINUTE
    first = market.period_start(slots[0].start, frame)
    if first < slots[0].start:
        first += width
    last = market.period_start(slots[-1].bar.end, frame)
    if last <= first:
        return None
    aligned = tuple(slot for slot in slots if first <= slot.start < last)
    if len(aligned) * MINUTE != last - first:
        raise ValueError("A signal bucket contains a minute gap")
    return market.derive(market.Tape(minutes.pair, 1, first, last, aligned), frame)


class _FxStopWitness:
    def __init__(self, quotes):
        self.clocks = quotes["minute_ms"]
        self.edges = {1: quotes["bid_low"], -1: -quotes["ask_high"]}
        self.block_size = 1_024
        starts = np.arange(0, len(self.clocks), self.block_size)
        self.minima = {side: np.minimum.reduceat(edges, starts) for side, edges in self.edges.items()}

    def first_certain_touch(self, side, stop, *, start_ms):
        start = int(self.clocks.searchsorted(start_ms))
        block = start // self.block_size + 1
        price = side * stop
        edge = self.edges[side]
        hits = np.flatnonzero(edge[start:block * self.block_size] <= price)
        if not hits.size:
            blocks = np.flatnonzero(self.minima[side][block:] <= price)
            if not blocks.size:
                return None
            start = (block + int(blocks[0])) * self.block_size
            hits = np.flatnonzero(edge[start:start + self.block_size] <= price)
        return int(self.clocks[start + hits[0]]) + MINUTE_MS


def stop_indices(pair, quotes, settings):
    if pair not in cfd_quotes.PROXIES:
        return {"base": _FxStopWitness(quotes)}
    columns = tuple(quotes[name] for name in ("minute_ms", "bid_open", "bid_high", "bid_low",
                                             "ask_open", "ask_high", "ask_low"))
    return {case: StopWitnessIndex(*columns, value.spread_points) for case, value in settings.items()}


class CloseWitnesses:
    """A later no-position certificate, independent of the amount held or any payoff."""

    def __init__(self):
        self.proofs = {-1: [], 1: []}
        self.clocks = {-1: [], 1: []}

    def observe(self, minutes, frame, source_span_start, hold_states):
        previous_close = {}
        for clock, (point, prior) in hold_states.items():
            if point.bar.known_at > clock or prior.bar.end != clock - frame * MINUTE:
                raise ValueError("Context requires fully known consecutive decision bars")
            opening = _opening_known(minutes, clock)
            if opening is None:
                previous_close.clear()
                continue
            for side in (-1, 1):
                if not _always_closes(point, prior, side):
                    previous_close.pop(side, None)
                    continue
                first = previous_close.get(side)
                if first == clock - frame * MINUTE:
                    # Covers a pending trim in the 1m engine. Use the same
                    # conservative two-decision certificate on slower frames.
                    self.proofs[side].append(CloseWitness(first, clock, opening, source_span_start))
                    self.clocks[side].append(first)
                previous_close[side] = clock

    def first(self, side, no_earlier_than):
        index = bisect_left(self.clocks[side], no_earlier_than)
        return self.proofs[side][index] if index < len(self.proofs[side]) else None

    def extend(self, side, decision, path):
        if path["order_decision"] is None or path["net_r"] is not None or path["mature_at"] is not None:
            return False
        proof = self.first(side, decision + 2 * MINUTE)
        if proof is None or (path["flat_at"] is not None and path["flat_at"] <= proof.flat_known_at):
            return False
        path["resting_stop_flat_at"] = path["flat_at"]
        path["flat_at"] = proof.flat_known_at
        path["flat_reason"] = "RESUMED_REFERENCE_CLOSE_WITNESSED"
        path["close_proof"] = {"first_decision": proof.first_decision, "second_decision": proof.second_decision,
                               "source_span_start": proof.source_span_start}
        return True
