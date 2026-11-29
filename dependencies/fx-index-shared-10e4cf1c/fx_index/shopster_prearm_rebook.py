"""Chronologically rebook the admitted C pre-arm comparison on six FX tick windows."""

import argparse
from collections import defaultdict
from datetime import timedelta
import gzip
from itertools import groupby
import json
from operator import itemgetter
from pathlib import Path

from .book_comparison import BookCash, BookScope, compare_books
from .dynamic_sleeves import _git_head
from .shopster_c_prearm_entry import c_prearm_intent
from .shopster_c_prearm_gate import ARM_NAMES, GATE_FILE, verify_gate
from .shopster_c_prearm_pilot import FRESH_WINDOWS, PAIRS, _case_record, fresh_cases
from .shopster_development import _digest, _ms, _write
from .shopster_pilot_ticks import utc
from .shopster_range_exit import prepare, value
from .shopster_tick_entry import LATENCIES, case_for, execute


UNPRICED = ("MISSING_LATER_QUOTE", "STALE_QUOTE")


def _intent(case, first_ms):
    tape, episode = case.tape, case.episode
    control = case_for(tape, episode, case.week, first_ms)
    return {
        "strict": episode.strict,
        "earlier_price": None if control is None else control.price_intent,
        "earlier_macd": None if control is None else control.macd_intent,
        "c_prearm": c_prearm_intent(tape, episode, first_ms)[0],
    }


def _clock(tape, index):
    return int(tape.ticks[index, 0])


def _book(cases, arm, delay, prepared, first_ms, cutoff_ms):
    pending, cash, orders = [], {}, {}
    for case, intent, activation in cases:
        parent = case.identity
        selected = intent[arm]
        if selected is None:
            terminal_index = min(case.episode.end, len(case.tape.ticks) - 1)
            proof = max(activation, _clock(case.tape, terminal_index))
            cash[parent] = BookCash(parent, activation, "no_order", 0., proof)
        else:
            decision = _clock(case.tape, selected.quote)
            if not activation <= decision < cutoff_ms:
                raise ValueError("An order is outside the shared parent and quote clocks")
            pending.append((decision, parent, case, selected, activation))
    pending.sort(key=lambda row: (row[0], row[1]))
    release = first_ms
    for decision, items in groupby(pending, key=lambda row: row[0]):
        simultaneous = tuple(items)
        for _, parent, case, selected, activation in simultaneous:
            tape, episode = case.tape, case.episode
            if decision < release or len(simultaneous) > 1:
                why = "BUSY_OR_UNPROVED_FLAT" if decision < release else "SIMULTANEOUS_INTENTS"
                cash[parent] = BookCash(parent, activation, "no_order", 0., decision)
                orders[parent] = {"status": why, "decision_ms": decision}
                continue
            eligible = execute(tape.ticks, episode, selected, delay)
            orders[parent] = {"status": eligible.status, "decision_ms": decision,
                              "quote_ms": None if eligible.quote is None else _clock(tape, eligible.quote)}
            if eligible.status in UNPRICED:
                release = cutoff_ms
                cash[parent] = BookCash(parent, activation, "unresolved")
            elif eligible.status != "ELIGIBLE_QUOTE":
                release = _clock(tape, eligible.quote)
                cash[parent] = BookCash(parent, activation, "nonfill", 0., release)
            else:
                if id(tape) not in prepared:
                    prepared[id(tape)] = prepare(tape)
                result = value(tape, prepared[id(tape)], episode, selected, eligible)
                flat = result["flat_ms"]
                release = flat if flat is not None else cutoff_ms
                if not decision < result["entry_ms"] <= result["evidence_ms"] < cutoff_ms:
                    raise ValueError("Range replay evidence violates the published quote cutoff")
                if flat is not None and flat != result["evidence_ms"]:
                    raise ValueError("Closed cash requires the final sided liquidation clock")
                state = "closed" if flat is not None else "unresolved"
                cash[parent] = BookCash(parent, activation, state, result["known_cash"], result["evidence_ms"])
                orders[parent]["trade"] = result
    return sorted(cash.values(), key=lambda row: (row.roster_ms, row.parent)), orders


def _week(pair, week, cases, source, out):
    monday = utc(week)
    first, end = monday + timedelta(days=1), monday + timedelta(days=5)
    first_ms, cutoff_ms = _ms(first), _ms(end)
    opportunities = [(case, _intent(case, first_ms), max(first_ms, _clock(case.tape, case.episode.b_known)))
                     for case in cases]
    scope = BookScope("Shopster", pair, "3-pip range", "C-retest", "london_or_new_york",
                      "usd_per_one_usd_intended_notional", "one_usd_intended_notional_one_slot",
                      first.date(), end.date(), cutoff_ms, source["sha256"])
    prepared, results = {}, {}
    for delay in LATENCIES:
        reports, books = {}, {}
        for arm in ARM_NAMES:
            booking, orders = _book(opportunities, arm, delay, prepared, first_ms, cutoff_ms)
            books[arm] = booking
            with gzip.open(out / f"{pair}-{week}-{arm}-{delay}.jsonl.gz", "xt", encoding="utf-8") as stream:
                for row in booking:
                    _write(stream, {"parent": row.parent, "roster_ms": row.roster_ms, "disposition": row.disposition,
                                    "known_cash": row.known_cash, "evidence_ms": row.evidence_ms,
                                    "order": orders.get(row.parent)})
        for comparator in ("strict", "earlier_macd", "earlier_price"):
            reports[comparator] = compare_books(scope, books[comparator], scope, books["c_prearm"])
        results[str(delay)] = reports
    return {"scope": [first.isoformat(), end.isoformat()], "parents": len(opportunities), "comparisons": results}


def run(data, evidence, score, out):
    head = _git_head()
    freeze_sha, score_sha = _digest(evidence / "FREEZE.json"), _digest(score)
    freeze, prereg, sources, _ = verify_gate(evidence)
    gate = json.loads(score.read_bytes())
    if (gate["status"] != "SCORED_AFTER_BLIND_LABEL_JOIN" or gate["freeze_sha256"] != freeze_sha
            or gate["selection_sha256"] != freeze["selection_sha256"] or gate["rules_sha256"] != prereg["rules_sha256"]
            or gate["gate_preregistration_sha256"] != _digest(evidence / GATE_FILE)
            or gate["primary_gate"]["primary_latency_ms"] != 250 or not gate["primary_gate"]["advances"]):
        raise ValueError("The original blinded gate must pass before any range book is evaluated")
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for pair in PAIRS:
        _, cases, missing, proof = fresh_cases(data, pair)
        old = json.loads((evidence / pair / "full-roster.json").read_bytes())
        identity = itemgetter("identity")
        if (missing or sources[pair] != proof or len({case.identity for case in cases}) != len(cases)
                or sorted(old["cases"], key=identity) != sorted((_case_record(case) for case in cases), key=identity)):
            raise ValueError("The full fresh-window parent roster differs from its frozen evidence")
        per_week = defaultdict(list)
        for case in cases:
            per_week[case.week].append(case)
        results[pair] = {}
        for window in proof["fresh_windows"]:
            week = window["week"]
            if week not in FRESH_WINDOWS:
                raise ValueError("Unknown frozen week")
            results[pair][week] = _week(pair, week, per_week[week], window, out)
            print(f"{pair} {week}: {len(per_week[week])} common parents", flush=True)
    if _git_head() != head or _digest(evidence / "FREEZE.json") != freeze_sha or _digest(score) != score_sha:
        raise ValueError("Gate and implementation must remain fixed during rebooking")
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        _write(stream, {"head": head, "gate_sha256": score_sha, "freeze_sha256": freeze_sha, "results": results,
                        "initial_state": "Each non-contiguous week begins flat after an unscored warm-up day.",
                        "missing_quote_state": "A fill or payoff unpriced at a source-span end retains its slot through the end of the week.",
                        "exit_rule": "Pinned Shopster context and initial protection on strictly later sided quote execution.",
                        "files": {path.name: _digest(path) for path in sorted(out.iterdir()) if path.name != "RUN.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "evidence", "score", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    options = parser.parse_args()
    run(options.data, options.evidence, options.score, options.out)
