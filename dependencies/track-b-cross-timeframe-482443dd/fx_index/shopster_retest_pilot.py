"""Freeze, mask, and score the Shopster retest cohort diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .shopster_pilot_charts import contact_sheets, draw
from .shopster_pilot_ticks import EPOCH, MILLISECOND, RETEST_WINDOWS, UNIT, open_source, timestamp, utc
from .shopster_retest_scores import COHORTS, accepts, cohort, confirmed_pivots, cut_for_budget, measure
from .shopster_tick_entry import GAP_MS, LATENCIES, Response, WARMUP, _allowed, build_tape, case_for, episodes, execute
from .shopster_tick_pilot import _fingerprint, _json, roster


PAIRS = ("GBPUSD", "EURUSD")
ARMS = ("price_only", "hard_macd", "retest_score", "alternate_anchor")
LABELS = ("clear", "chop", "ambiguous")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _rule_sources():
    directory = Path(__file__).parent
    return {name: _digest(directory / name) for name in (
        "shopster_retest_pilot.py", "shopster_retest_scores.py", "shopster_tick_entry.py",
        "shopster_pilot_ticks.py", "shopster_tick_pilot.py", "shopster_pilot_charts.py", "shopster.py",
    )}


def freeze(data: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    values, budget, origin = defaultdict(list), Counter(), {}
    original = data / "derived/shopster/causal-entry-pilot-20261123"
    for pair in PAIRS:
        control, bound = roster(data, pair)
        saved = original / pair / "masked-roster.json"
        previous = json.loads(saved.read_bytes())
        hashes = bound.pop("source_modules")
        former = previous.pop("source_modules")
        if bound != previous or any(value != hashes[name] for name, value in former.items()
                                    if name != "shopster_pilot_ticks.py"):
            raise ValueError("Cannot reproduce the calibration window and its original case roster")
        origin[pair] = _digest(saved)
        for case in control.values():
            if case.price_intent is None:
                continue
            row = measure(case)
            if row.score is not None:
                values[row.cohort].append(row.score)
                budget[row.cohort] += int(case.macd_intent is not None)
            elif case.macd_intent is not None:
                raise ValueError("An existing control intent lacks a corresponding score")
    output = {"calibration_roster_hashes": origin, "rules": _rule_sources(),
              "cutoffs": {kind: cut_for_budget(values[kind], budget[kind]) for kind in COHORTS}}
    out.mkdir(parents=True)
    _json(out / "frozen-cutoffs.json", output)
    print(json.dumps(output["cutoffs"]), flush=True)


def _frozen(out: Path):
    path = out / "frozen-cutoffs.json"
    raw = path.read_bytes()
    result = json.loads(raw)
    if result["rules"] != _rule_sources():
        raise ValueError("Rule sources differ from the frozen calibration")
    return result, sha256(raw).hexdigest()


def _rank(case):
    return sha256(("shopster-retest-pilot-v1/" + _fingerprint(case)).encode()).hexdigest()


def fresh_cases(data, pair, *, weeks=RETEST_WINDOWS):
    source = open_source(data, pair)
    selected, receipts = [], []
    for week in weeks:
        ticks, receipt = source.window(week)
        receipts.append(receipt)
        start = (utc(week) + timedelta(days=1) - EPOCH) // MILLISECOND
        splits = [0, *np.flatnonzero(np.diff(ticks[:, 0]) > GAP_MS) + 1, len(ticks)]
        groups = defaultdict(list)
        for a, b in zip(splits, splits[1:]):
            if b-a < WARMUP:
                continue
            tape = build_tape(pair, ticks[a:b], int(a))
            seen = set()
            for watch in episodes(tape, start):
                parent = watch.side, watch.a_bar
                if parent in seen:
                    continue
                case = case_for(tape, watch, week, start)
                if case is None or case.price_intent is None:
                    continue
                seen.add(parent)
                intent = case.price_intent
                case = replace(case, session=_allowed(tape, intent.quote, start),
                               snapshot=Response(intent.quote, intent.c_quote, True))
                groups[(case.session, watch.side, cohort(case))].append(case)
        for session in ("London", "New York"):
            for side in (-1, 1):
                for kind in COHORTS:
                    pool = groups[(session, side, kind)]
                    if len(pool) < 2:
                        raise ValueError(f"Insufficient {pair} observations for {(week, session, side, kind)}")
                    selected.extend(sorted(pool, key=_rank)[:2])
        print(f"{pair} {week}: {len(ticks):,} observed quotes", flush=True)
    cases = {f"C{i:02}": row for i, row in enumerate(sorted(selected, key=_rank), 1)}
    bound = {"pair": pair, "migration_sha256": source.copy_sha256, "development_prefix_sha256": source.prefix_sha256,
             "windows": receipts, "case_order": {i: _fingerprint(row) for i, row in cases.items()}}
    return cases, bound


def mask(data: Path, out: Path):
    _, cut_hash = _frozen(out)
    for pair in PAIRS:
        cases, bound = fresh_cases(data, pair)
        bound["frozen_cutoffs_sha256"] = cut_hash
        folder = out / pair
        charts = folder / "masked"
        charts.mkdir(parents=True, exist_ok=False)
        for i, case in cases.items():
            draw(charts / f"{i}.png", i, case)
        contact_sheets(charts, list(cases))
        _json(folder / "masked-roster.json", bound)
        _json(folder / "label-template.json", dict.fromkeys(cases, ""))


def outcomes(cases, labels, cutoffs):
    result, pivot_cache = [], {}
    for case_id, case in cases.items():
        tape, watch, intent = case.tape, case.episode, case.price_intent
        key = case.week, tape.source_offset
        if key not in pivot_cache:
            pivot_cache[key] = confirmed_pivots(tape)
        reading = measure(case, pivot_cache[key])
        cutoff = cutoffs[reading.cohort]["cutoff"]
        admitted = (True, case.macd_intent is not None, accepts(reading.score, cutoff),
                    accepts(reading.anchor_score, cutoff))
        for rule, allow in zip(ARMS, admitted, strict=True):
            for delay in LATENCIES:
                observed = execute(tape.ticks, watch, intent if allow else None, delay)
                q = observed.quote
                result.append({
                    "case": case_id, "week": case.week, "side": watch.side, "session": case.session,
                    "label": labels[case_id], "policy": rule, "latency_ms": delay, "status": observed.status,
                    "decision_index": intent.quote if allow else None,
                    "decision_price": intent.price / UNIT if allow else None,
                    "decision_utc": timestamp(tape.ticks[intent.quote, 0]).isoformat(timespec="milliseconds") if allow else None,
                    "quote_index": q, "quote_price": None if q is None else observed.price / UNIT,
                    "quote_utc": None if q is None else timestamp(tape.ticks[q, 0]).isoformat(timespec="milliseconds"),
                    "quote_bid": None if q is None else observed.bid / UNIT,
                    "quote_ask": None if q is None else observed.ask / UNIT,
                    "hard_reason": case.macd_reason, **asdict(reading),
                })
    return result


def tally(rows):
    result = {}
    for delay in LATENCIES:
        result[str(delay)] = {}
        for arm in ARMS:
            eligible = [row for row in rows if row["latency_ms"] == delay and row["policy"] == arm
                        and row["status"] == "ELIGIBLE_QUOTE"]
            result[str(delay)][arm] = {
                "eligible": len(eligible), "visual_labels": {label: sum(row["label"] == label for row in eligible)
                                                            for label in LABELS},
                "pre_zero": sum(row["decision_macd"] < 0 for row in eligible),
                "by_cohort": {kind: dict(Counter(row["label"] for row in eligible if row["cohort"] == kind))
                              for kind in COHORTS},
                "by_side": {str(side): dict(Counter(row["label"] for row in eligible if row["side"] == side))
                            for side in (-1, 1)},
            }
    return result


def progression(tallies, candidate):
    comparisons, added = {}, 0
    for pair, details in tallies.items():
        base, hard, revised = (details["250"][arm]["visual_labels"] for arm in ("price_only", "hard_macd", candidate))
        added_here = revised["clear"] - hard["clear"]
        added += added_here
        kept = base["chop"] - revised["chop"]
        original = base["chop"] - hard["chop"]
        comparisons[pair] = {"additional_clear": added_here, "chop_removed": kept, "hard_chop_removed": original,
                             "retains_three_quarters": 4*kept >= 3*original,
                             "both_cohorts_supported": all(details["250"]["price_only"]["by_cohort"][kind]
                                                           for kind in COHORTS)}
    advances = added >= 1 and all(row["additional_clear"] >= 0 and row["retains_three_quarters"]
                                  and row["both_cohorts_supported"] for row in comparisons.values())
    return {"advances": advances, "additional_clear": added, "pair_checks": comparisons}


def _gallery(out, cases, rows):
    scored = out / "scored"
    scored.mkdir()
    items = []
    for i, case in cases.items():
        display = [row for row in rows if row["case"] == i and row["latency_ms"] == 250]
        draw(scored / f"{i}.png", i, case, display[:3])
        table = "".join(f"<tr><th>{v['policy'].replace('_', ' ')}</th><td>{v['decision_utc'] or '—'}</td>"
                        f"<td>{v['quote_utc'] or '—'}</td><td>{v['quote_price'] or '—'}</td><td>{v['status']}</td></tr>"
                        for v in display)
        items.append(f'<details><summary>{i} · {display[0]["label"]} · {display[0]["cohort"].replace("_", " ")}</summary>'
                     f'<p><a href="masked/{i}.png">Masked chart</a></p><a href="scored/{i}.png">'
                     f'<img loading="lazy" src="scored/{i}.png" alt="{i} decision chart"></a>'
                     f"<table><tr><th>Rule</th><th>Decision UTC</th><th>Later quote UTC</th><th>Price</th><th>Result</th></tr>"
                     f"{table}</table></details>")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{out.name} Shopster retest review</title><style>
:root{{color-scheme:dark;background:#0b111b;color:#edf4ff;font:16px/1.55 system-ui}}
main{{max-width:1240px;margin:auto;padding:24px}} a{{color:#8dcaff}} img{{width:100%;height:auto}}
details{{padding:.55em 0;border-bottom:1px solid #344358}} summary{{cursor:pointer}}
table{{border-collapse:collapse}} th,td{{padding:.4em .8em;border-bottom:1px solid #344358}}
</style><main><h1>{out.name} Shopster retest review</h1>
<p>Three plotted rules share the first price opportunity. The alternate-anchor arm is in the table. All displayed quotes use 250 ms.</p>
<p><a href="outcomes.json">Decision and feature ledger</a> · <a href="summary.json">Counts by cohort and delay</a></p>
{''.join(items)}</main></html>"""
    with (out / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(page)


def score(data: Path, out: Path):
    frozen, cut_hash = _frozen(out)
    tallies, label_hashes = {}, {}
    # Check both masked rosters and label files before exposing either result.
    inputs = {}
    for pair in PAIRS:
        cases, bound = fresh_cases(data, pair)
        folder = out / pair
        bound["frozen_cutoffs_sha256"] = cut_hash
        if bound != json.loads((folder / "masked-roster.json").read_bytes()):
            raise ValueError("Masked identity or source changed")
        raw_labels = (folder / "blind-labels.json").read_bytes()
        labels = json.loads(raw_labels)
        if set(cases) != set(labels) or set(labels.values()) - set(LABELS):
            raise ValueError("Every case needs a valid blind label")
        label_hashes[pair] = sha256(raw_labels).hexdigest()
        inputs[pair] = cases, labels, folder
    for pair, (cases, labels, folder) in inputs.items():
        rows = outcomes(cases, labels, frozen["cutoffs"])
        tallies[pair] = tally(rows)
        _json(folder / "outcomes.json", rows)
        _json(folder / "summary.json", {"labels": dict(Counter(labels.values())), "counts": tallies[pair]})
        _gallery(folder, cases, rows)
    record = {"frozen_cutoffs_sha256": cut_hash, "label_hashes": label_hashes, "counts": tallies,
              "retest_score": progression(tallies, "retest_score"),
              "alternate_anchor": progression(tallies, "alternate_anchor")}
    _json(out / "comparison.json", record)
    print(json.dumps({key: value for key, value in record.items() if key != "counts"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "mask", "score"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"freeze": freeze, "mask": mask, "score": score}[args.stage](args.data, args.out)


if __name__ == "__main__":
    main()
