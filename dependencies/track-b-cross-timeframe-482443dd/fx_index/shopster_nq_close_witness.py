"""Prove flatness when a resumed reference exit closes every possible open branch."""

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import gzip
from pathlib import Path

from . import cfd_quotes
from .shopster import expansion, indicators
from .shopster_development import BEGIN, MINUTE, VALIDATION, _digest, _write
from .shopster_drive_minutes import _archive
from .shopster_nq_development import (
    SYMBOL, _summary_years, load_quotes, observed_tapes, read_rows,
)
from .shopster_positions import context_action
from .shopster_tick_pilot import _json
from .shopster_timing_policies import book


_EMPTY_FIB_LEVELS = (None,) * len(expansion.RATIOS)


@dataclass(frozen=True, slots=True)
class CloseWitness:
    first_decision: datetime
    second_decision: datetime
    flat_known_at: datetime
    source_span_start: int


def _opening_known(tape, decision):
    index = tape.next_index(decision)
    if index >= len(tape.slots):
        return None
    slot = tape.slots[index]
    if slot.bar is None or slot.start != decision + MINUTE or slot.bar.known_at > slot.start + MINUTE:
        return None
    return slot.bar.known_at


def _always_closes(point, prior, side):
    scheduled = context_action(point, prior, side, 1, _EMPTY_FIB_LEVELS, 0.)
    if scheduled is None or scheduled[0] != "CLOSE":
        return False
    scheduled = context_action(point, prior, side, 2, _EMPTY_FIB_LEVELS, 0.)
    return scheduled is not None and scheduled[0] == "CLOSE"


def witnesses(tape, start):
    """Work within a rewarmed span. Orders for earlier missed openings have expired."""
    prior = None
    last = {}
    for snap in indicators.snapshots(tape.slots, tape.minutes):
        point = snap.point
        if point is None or prior is None or prior.bar.end != point.bar.start:
            last.clear()
            prior = point
            continue
        clock = point.bar.end
        for side in (-1, 1):
            if not _always_closes(point, prior, side):
                last.pop(side, None)
                continue
            opened = _opening_known(tape, clock)
            if opened is None:
                last.pop(side, None)
                continue
            first = last.get(side)
            if first == clock - MINUTE:
                # A preceding pending trim can block the first decision but not a second
                # consecutive close after its opening. The other branch is already closing.
                yield side, CloseWitness(first, clock, opened, start)
            last[side] = clock
        prior = point


class CloseWitnessIndex:
    def __init__(self, quotes, cutoff):
        self.proofs = {-1: [], 1: []}
        for start, tape in observed_tapes(quotes, cutoff):
            for side, witness in witnesses(tape, start):
                self.proofs[side].append(witness)
        self.clocks = {side: [p.first_decision for p in rows] for side, rows in self.proofs.items()}

    def first(self, side, earliest_decision):
        clocks = self.clocks[side]
        index = bisect_left(clocks, earliest_decision)
        return self.proofs[side][index] if index < len(clocks) else None


def extend(row, proof):
    changed = 0
    if row["decision"] is None:
        return changed
    order = datetime.fromisoformat(row["decision"])
    for path in row["paths"].values():
        if path["order_decision"] is None or path["net_r"] is not None or path["mature_at"] is not None:
            continue
        found = proof.first(row["side"], order + 2 * MINUTE)
        if found is None or (path["flat_at"] and datetime.fromisoformat(path["flat_at"]) <= found.flat_known_at):
            continue
        path["resting_stop_flat_at"] = path["flat_at"]
        path["flat_at"] = found.flat_known_at.isoformat()
        path["flat_reason"] = "RESUMED_REFERENCE_CLOSE_WITNESSED"
        path["close_proof"] = {
            "first_decision": found.first_decision.isoformat(), "second_decision": found.second_decision.isoformat(),
            "source_span_start": found.source_span_start,
        }
        changed += 1
    return changed


def _rebook(candidates, counts, out):
    risk = {row["parent"]: row["risk_usd"] for row in candidates}
    by_parent = {row["parent"]: row for row in candidates}
    output = out / "booked.jsonl.gz"
    results = {}
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=3) as sink:
        for case in ("base", "stress"):
            choices = [(row["parent"], row["risk_usd"], row["paths"][case]) for row in candidates]
            score, ledger = book(choices)
            results[case] = {"continuous": score, "by_entry_year": _summary_years(ledger, risk, counts)}
            for key, status, path in ledger:
                row = by_parent[key]
                _write(sink, {"scenario": case, "parent": key, "segment_ms": row["segment_ms"],
                              "decision": row["decision"], "risk_usd": row["risk_usd"], "status": status, "path": path})
    return results, output


def run(data, reference, out):
    from .shopster_nq_geometry_study import verify_reference

    original, record = verify_reference(reference)
    if "reference_close_witness" in record:
        raise ValueError("Use the frozen resting-stop reference directly")
    archive = _archive(data, SYMBOL)
    if cfd_quotes.binding(SYMBOL, archive) != record["source_binding"]:
        raise ValueError("Later flat proof must use the same source")
    source_before = _digest(Path(__file__))
    quote_index = CloseWitnessIndex(load_quotes(archive, BEGIN, VALIDATION), VALIDATION)
    print(f"Indexed {sum(map(len, quote_index.proofs.values())):,} paired reference close conditions", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    parents = out / "parents.jsonl.gz"
    candidates, counts = [], Counter()
    added = 0
    with gzip.open(parents, "wt", encoding="utf-8", compresslevel=3) as sink:
        for row in read_rows(reference / "parents.jsonl.gz"):
            counts[row["activation"][:4]] += 1
            added += extend(row, quote_index)
            _write(sink, row)
            if row["decision"] is not None:
                candidates.append(row)
    results, book_file = _rebook(candidates, counts, out)
    if (sum(counts.values()) != record["counts"]["parents"] or len(candidates) != record["counts"]["price_response"]
            or source_before != _digest(Path(__file__))
            or cfd_quotes.binding(SYMBOL, archive) != record["source_binding"]):
        raise ValueError("Reference inputs changed during resumed quote proof")
    evidence = {
        **record, "reference": results, "stop_only_reference": record["reference"],
        "file_sha256": {path.name: _digest(path) for path in (parents, book_file)},
        "reference_close_witness": {
            "original_receipt_sha256": _digest(original), "source_sha256": source_before, "changed_paths": added,
            "witness_counts_by_side": {str(side): len(proofs) for side, proofs in quote_index.proofs.items()},
            "model": "exact-slot orders expire if missed; context rewarms on supported prices; "
                     "two successive closes prove flat for every surviving branch",
        },
    }
    _json(out / "DEVELOPMENT.json", evidence)
    print(f"Rebooked {len(candidates):,} fixed response signals, with {added:,} earlier flat proofs", flush=True)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.reference, args.out)


if __name__ == "__main__":
    main()
