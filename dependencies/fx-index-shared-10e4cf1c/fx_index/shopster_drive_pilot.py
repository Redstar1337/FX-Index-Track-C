"""Freeze and score a matched Shopster drive and same-membership timing pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess

from .shopster import expansion, indicators, market, playbook, replay, setups
from .shopster_drive_timing import FEATURES, next_sustained_turn, response_to_reference, shape_at_first_turn, shape_scores
from .shopster_pilot_charts import contact_sheets, draw
from .shopster_pilot_ticks import DRIVE_WINDOWS, PIP, UNIT, timestamp
from .shopster_retest_pilot import LABELS, PAIRS, _rule_sources, fresh_cases, progression
from .shopster_retest_scores import COHORTS, accepts, confirmed_pivots, cut_for_budget, measure
from .shopster_tick_entry import LATENCIES, execute
from .shopster_tick_pilot import _json


POLICIES = ("price_only", "hard_macd", "prior_score", "price_shape", "full_shape", "sustained_turn")
SHAPES = ("price_shape", "full_shape")
BASELINE = "b1cce6cbe624c3583059f291530b1b60d9743876"
REPO = Path(__file__).resolve().parents[1]


def _load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _sources():
    relatives = (
        "fx_index/shopster_drive_pilot.py", "fx_index/shopster_drive_timing.py",
        "fx_index/sessions.py", "fx_index/shopster_chart_preview.py",
        "docs/SHOPSTER_DRIVE_TIMING_PILOT.md",
    )
    sources = {f"fx_index/{name}": digest for name, digest in _rule_sources().items()}
    paths = [REPO / name for name in relatives]
    paths.extend(Path(module.__file__) for module in (expansion, indicators, market, playbook, replay, setups))
    sources.update({path.relative_to(REPO).as_posix(): sha256(path.read_bytes()).hexdigest() for path in paths})
    return sources


def _engine_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def shapes_for(cases):
    pivots = {}
    for name, case in cases.items():
        key = case.week, case.tape.source_offset
        if key not in pivots:
            pivots[key] = confirmed_pivots(case.tape)
        yield name, shape_at_first_turn(case, pivots[key])


def freeze(data, out):
    if out.exists():
        raise FileExistsError(out)
    previous = data / "derived/shopster/retest-pilot-20261123"
    receipt, receipt_hash = _load(previous / "VERIFICATION.json")
    comparison, comparison_hash = _load(previous / "comparison.json")
    prior, prior_hash = _load(previous / "frozen-cutoffs.json")
    if (receipt["engine_commit"] != BASELINE or comparison_hash != receipt["comparison_sha256"]
            or prior_hash != comparison["frozen_cutoffs_sha256"] or prior_hash != receipt["frozen_cutoffs_sha256"]):
        raise ValueError("The previous comparison and calibration must bind to the verified baseline")
    records, previous_rosters = [], {}
    for pair in PAIRS:
        cases, bound = fresh_cases(data, pair)
        saved, digest = _load(previous / pair / "masked-roster.json")
        bound["frozen_cutoffs_sha256"] = prior_hash
        if bound != saved or digest != receipt["pairs"][pair]["mask_roster_sha256"]:
            raise ValueError("The calibration roster cannot be reproduced")
        previous_rosters[pair] = digest
        for name, reading in shapes_for(cases):
            case = cases[name]
            records.append((measure(case).cohort, case.macd_intent is not None, reading))
    seen = [reading for _, _, reading in records if reading is not None]
    if not seen:
        raise ValueError("Empty calibration shape support")
    reference = {field: sorted(getattr(reading, field) for reading in seen) for field in FEATURES}
    budget = Counter(kind for kind, hard, _ in records if hard)
    measured = [(kind, shape_scores(reading, reference)) for kind, _, reading in records if reading is not None]
    cutoffs = {}
    for kind in COHORTS:
        scores = [values for cohort, values in measured if cohort == kind]
        cutoffs[kind] = {
            name: {**cut_for_budget([values[i] for values in scores], min(budget[kind], len(scores))),
                   "hard_intents": budget[kind]}
            for i, name in enumerate(SHAPES)
        }
    out.mkdir(parents=True)
    record = {"commit": _engine_commit(), "sources": _sources(), "weeks": list(DRIVE_WINDOWS),
              "prior_verification_sha256": receipt_hash, "prior_rosters": previous_rosters,
              "prior_cutoffs_sha256": prior_hash, "prior_cutoffs": prior["cutoffs"],
              "reference": reference, "cutoffs": cutoffs, "shape_support": len(seen), "calibration_cases": len(records)}
    _json(out / "frozen-settings.json", record)
    print(json.dumps(cutoffs), flush=True)


def frozen(out):
    spec, digest = _load(out / "frozen-settings.json")
    if (spec["sources"] != _sources() or spec["weeks"] != list(DRIVE_WINDOWS)):
        raise ValueError("Comparison scope or source bytes changed after calibration")
    return spec, digest


def mask(data, out):
    _, digest = frozen(out)
    for pair in PAIRS:
        cases, bound = fresh_cases(data, pair, weeks=DRIVE_WINDOWS)
        folder = out / pair
        charts = folder / "masked"
        charts.mkdir(parents=True, exist_ok=False)
        for name, case in cases.items():
            draw(charts / f"{name}.png", name, case)
        contact_sheets(charts, list(cases))
        _json(folder / "masked-roster.json", {**bound, "frozen_settings_sha256": digest})
        _json(folder / "label-template.json", dict.fromkeys(cases, ""))


def _stamp(ticks, row):
    return timestamp(ticks[row, 0]).isoformat(timespec="milliseconds") if row is not None else None


def evaluate(cases, labels, spec):
    rows = []
    for name, shape in shapes_for(cases):
        case = cases[name]
        e, ticks, first = case.episode, case.tape.ticks, case.price_intent
        earlier = measure(case)
        kind = earlier.cohort
        reference = spec["reference"]
        price, full = shape_scores(shape, reference)
        cuts = spec["cutoffs"][kind]
        price_pass = accepts(price, cuts["price_shape"]["cutoff"])
        full_pass = accepts(full, cuts["full_shape"]["cutoff"])
        prior_pass = accepts(earlier.score, spec["prior_cutoffs"][kind]["cutoff"])
        turn = next_sustained_turn(case) if full_pass else None
        intents = (first, case.macd_intent, first if prior_pass else None, first if price_pass else None,
                   first if full_pass else None, None if turn is None else turn.intent)
        common = {"case": name, "week": case.week, "side": e.side, "session": case.session,
                  "cohort": kind, "label": labels[name], "a": e.a / UNIT, "b": e.b / UNIT,
                  "c": first.c_price / UNIT, "protection": e.stop / UNIT, "first_index": first.quote,
                  "first_utc": _stamp(ticks, first.quote), "first_bid": first.price / UNIT,
                  "hard_reason": case.macd_reason, "price_shape": price, "full_shape": full,
                  "prior_score": earlier.score, "shape": None if shape is None else asdict(shape),
                  "turn_reason": None if turn is None else turn.reason,
                  "turn_index": None if turn is None else turn.confirmed_quote,
                  "turn_utc": None if turn is None else _stamp(ticks, turn.confirmed_quote)}
        for arm, intent in zip(POLICIES, intents, strict=True):
            k = None if intent is None else intent.quote
            for delay in LATENCIES:
                quote = execute(ticks, e, intent, delay)
                response, response_index = response_to_reference(ticks, e, quote)
                q = quote.quote
                rows.append({
                    **common, "policy": arm, "latency_ms": delay, "status": quote.status,
                    "decision_index": k, "decision_utc": _stamp(ticks, k),
                    "decision_price": None if intent is None else intent.price / UNIT,
                    "decision_macd": None if intent is None else intent.main,
                    "quote_index": q, "quote_utc": _stamp(ticks, q),
                    "quote_price": None if q is None else quote.price / UNIT,
                    "quote_bid": None if q is None else quote.bid / UNIT,
                    "quote_ask": None if q is None else quote.ask / UNIT,
                    "response": response, "response_index": response_index, "response_utc": _stamp(ticks, response_index),
                })
    return rows


def counts(rows, delay):
    result = {}
    for arm in POLICIES:
        group = [r for r in rows if r["latency_ms"] == delay and r["policy"] == arm]
        eligible = [r for r in group if r["status"] == "ELIGIBLE_QUOTE"]
        result[arm] = {
            "intents": sum(r["decision_index"] is not None for r in group),
            "eligible": len(eligible), "pre_zero": sum(r["decision_macd"] < 0 for r in eligible),
            "visual_labels": {label: sum(r["label"] == label for r in eligible) for label in LABELS},
            "by_cohort": {kind: dict(Counter(r["label"] for r in eligible if r["cohort"] == kind))
                          for kind in COHORTS},
            "statuses": dict(Counter(r["status"] for r in group)),
            "response": dict(Counter(r["response"] for r in eligible)),
        }
    return result


def timing_summary(rows, delay):
    first = {r["case"]: r for r in rows if r["policy"] == "full_shape" and r["latency_ms"] == delay
             and r["decision_index"] is not None}
    wait = {r["case"]: r for r in rows if r["policy"] == "sustained_turn" and r["latency_ms"] == delay
            and r["case"] in first}
    seen_first = {key for key, r in first.items() if r["status"] == "ELIGIBLE_QUOTE"}
    seen_wait = {key for key, r in wait.items() if r["status"] == "ELIGIBLE_QUOTE"}
    both = []
    for name in sorted(seen_first & seen_wait):
        a, b = first[name], wait[name]
        delta = a["side"] * (round(b["quote_price"] * UNIT) - round(a["quote_price"] * UNIT))
        both.append({"case": name, "label": a["label"], "cohort": a["cohort"], "side": a["side"],
                     "entry_cost_change_pips": delta / PIP, "first_response": a["response"],
                     "sustained_response": b["response"]})
    return {
        "comparison_members": len(first), "first_eligible": len(seen_first), "sustained_eligible": len(seen_wait),
        "both_eligible": len(both), "first_only": len(seen_first - seen_wait), "sustained_only": len(seen_wait - seen_first),
        "neither_eligible": len(first.keys() - (seen_first | seen_wait)), "paired": both,
        "median_paired_entry_cost_change_pips": median([r["entry_cost_change_pips"] for r in both]) if both else None,
        "waiting_dispositions": dict(Counter(r["turn_reason"] for r in wait.values())),
    }


def _gallery(folder, cases, rows):
    chart_folder = folder / "scored"
    chart_folder.mkdir()
    details = []
    for name, case in cases.items():
        display = {r["policy"]: r for r in rows if r["case"] == name and r["latency_ms"] == 250}
        chart = []
        for arm in ("hard_macd", "full_shape", "sustained_turn"):
            chart.append(display[arm])
        draw(chart_folder / f"{name}.png", name, case, chart)
        baseline = display["price_only"]
        table = "".join(f"<tr><th>{r['policy'].replace('_', ' ')}</th><td>{r['decision_utc'] or '—'}</td>"
                        f"<td>{r['quote_utc'] or '—'}</td><td>{r['quote_price'] or '—'}</td><td>{r['status']}</td>"
                        f"<td>{r['response'] or '—'}</td></tr>" for r in display.values())
        note = baseline["turn_reason"]
        clock = baseline["turn_utc"] or ""
        details.append(f'<details><summary>{name} · {baseline["label"]} · {baseline["cohort"].replace("_", " ")}</summary>'
                       f'<p><a href="masked/{name}.png">Masked chart</a></p><a href="scored/{name}.png">'
                       f'<img loading="lazy" src="scored/{name}.png" alt="{name} decision chart"></a>'
                       f"<p>Waiting result {note or 'outside full-shape membership'} {clock}</p>"
                       f"<table><tr><th>Rule</th><th>Decision UTC</th><th>Later quote UTC</th><th>Price</th>"
                       f"<th>Quote result</th><th>Price response</th></tr>{table}</table></details>")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{folder.name} Shopster drive and timing</title><style>
:root{{color-scheme:dark;background:#0b111b;color:#edf4ff;font:16px/1.55 system-ui}}
main{{max-width:1240px;margin:auto;padding:24px}} a{{color:#8dcaff}} img{{width:100%;height:auto}}
details{{padding:.55em 0;border-bottom:1px solid #344358}} summary{{cursor:pointer}}
table{{border-collapse:collapse;width:100%;overflow-wrap:anywhere}} th,td{{text-align:left;padding:.4em .65em;border-bottom:1px solid #344358}}
</style><main><h1>{folder.name} Shopster drive and timing</h1>
<p>Chart markers show hard MACD, full shape at the first turn and full shape after waiting. The table shows all six rules at 250 ms.</p>
<p><a href="outcomes.json">Decision and quote ledger</a> · <a href="summary.json">Counts and timing comparison</a></p>
{''.join(details)}</main></html>"""
    with (folder / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(page)


def score(data, out):
    spec, digest = frozen(out)
    inputs, hashes = {}, {}
    for pair in PAIRS:
        cases, bound = fresh_cases(data, pair, weeks=DRIVE_WINDOWS)
        folder = out / pair
        actual, _ = _load(folder / "masked-roster.json")
        if actual != {**bound, "frozen_settings_sha256": digest}:
            raise ValueError("Masked chart roster or source changed")
        labels, hashes[pair] = _load(folder / "blind-labels.json")
        if set(cases) != set(labels) or set(labels.values()) - set(LABELS):
            raise ValueError("Every case needs one valid blind label")
        inputs[pair] = cases, labels, folder
    matrices = {}
    for pair, (cases, labels, folder) in inputs.items():
        rows = evaluate(cases, labels, spec)
        tallies = {str(delay): counts(rows, delay) for delay in LATENCIES}
        timing = {str(delay): timing_summary(rows, delay) for delay in LATENCIES}
        matrices[pair] = {"counts": tallies, "timing": timing, "labels": dict(Counter(labels.values()))}
        _json(folder / "outcomes.json", rows)
        _json(folder / "summary.json", matrices[pair])
        _gallery(folder, cases, rows)
    tallies = {pair: result["counts"] for pair, result in matrices.items()}
    gate = progression(tallies, "full_shape")
    _json(out / "comparison.json", {"engine_commit": spec["commit"], "frozen_settings_sha256": digest,
                                    "label_hashes": hashes, "pairs": matrices, "progression": gate})
    print(json.dumps(gate), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "mask", "score"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"freeze": freeze, "mask": mask, "score": score}[args.stage](args.data, args.out)


if __name__ == "__main__":
    main()
