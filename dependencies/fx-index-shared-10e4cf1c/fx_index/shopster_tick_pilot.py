"""Create masked charts, then compare the Shopster entry policies."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import timedelta
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import numpy as np

from .shopster_pilot_charts import contact_sheets, draw
from .shopster_pilot_ticks import EPOCH, MILLISECOND, PIP, UNIT, WINDOWS, open_source, timestamp, utc
from .shopster_tick_entry import GAP_MS, LATENCIES, POLICIES, WARMUP, build_tape, case_for, episodes, execute


def _fingerprint(case):
    tape, episode = case.tape, case.episode
    a = tape.source_offset + tape.bars[episode.a_bar].quote
    b = tape.source_offset + tape.bars[episode.b_bar].quote
    row = f"{case.week}/{case.session}/{episode.side}/{a}/{b}/{episode.a_bar}/{episode.b_bar}"
    return f"{tape.detector.pair}/{row}"


def _key(case):
    return sha256(("shopster-entry-pilot-v1/" + _fingerprint(case)).encode()).hexdigest()


def roster(data: Path, pair: str):
    source = open_source(data, pair)
    chosen, receipts = [], []
    for week in WINDOWS:
        ticks, receipt = source.window(week)
        receipts.append(receipt)
        first_ms = (utc(week) + timedelta(days=1) - EPOCH) // MILLISECOND
        splits = [0, *np.flatnonzero(np.diff(ticks[:, 0]) > GAP_MS) + 1, len(ticks)]
        groups = defaultdict(list)
        for a, b in zip(splits, splits[1:]):
            if b-a < WARMUP:
                continue
            tape = build_tape(pair, ticks[a:b], int(a))
            seen = set()
            for watch in episodes(tape, first_ms):
                parent = watch.side, watch.a_bar
                if parent in seen:
                    continue
                case = case_for(tape, watch, week, first_ms)
                if case is not None:
                    seen.add(parent)
                    groups[(case.session, watch.side, case.snapshot.in_entry_band)].append(case)
        for session in ("London", "New York"):
            for side in (-1, 1):
                for in_band, count in ((True, 3), (False, 1)):
                    pool = groups[(session, side, in_band)]
                    if len(pool) < count:
                        raise ValueError(f"Insufficient cases for {(week, session, side, in_band)}")
                    chosen.extend(sorted(pool, key=_key)[:count])
        print(f"{pair} {week}: verified {len(ticks):,} observed quotes", flush=True)
    cases = {f"C{index:02}": case for index, case in enumerate(sorted(chosen, key=_key), 1)}
    hashes = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in (
        "shopster_pilot_ticks.py", "shopster_tick_entry.py", "shopster_pilot_charts.py", "shopster_tick_pilot.py",
        "shopster.py",
    )}
    return cases, {"pair": pair, "migration_sha256": source.copy_sha256,
                   "development_prefix_sha256": source.prefix_sha256, "windows": receipts,
                   "source_modules": hashes, "case_order": {i: _fingerprint(c) for i, c in cases.items()}}


def _json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def mask(data: Path, out: Path, pair: str):
    if out.exists():
        raise FileExistsError(out)
    cases, bound = roster(data, pair)
    charts = out / "masked"
    charts.mkdir(parents=True)
    for case_id, case in cases.items():
        draw(charts / f"{case_id}.png", case_id, case)
    contact_sheets(charts, list(cases))
    _json(out / "masked-roster.json", bound)
    _json(out / "label-template.json", dict.fromkeys(cases, ""))
    print(f"{pair}: {len(cases)} masked cases written to {out}", flush=True)


def _outcomes(cases, labels):
    result = []
    for case_id, case in cases.items():
        tape, watch = case.tape, case.episode
        intents = (watch.strict, case.price_intent, case.macd_intent)
        for name, intent in zip(POLICIES, intents, strict=True):
            for delay in LATENCIES:
                quote = execute(tape.ticks, watch, intent, delay)
                decision = None if intent is None else intent.quote
                at = None if decision is None else timestamp(tape.ticks[decision, 0]).isoformat(timespec="milliseconds")
                quote_at = None if quote.quote is None else timestamp(tape.ticks[quote.quote, 0]).isoformat(timespec="milliseconds")
                result.append({
                    "case": case_id, "week": case.week, "session": case.session, "label": labels[case_id],
                    "side": watch.side, "policy": name, "latency_ms": delay, "status": quote.status,
                    "decision_index": decision, "decision_utc": at, "decision_price": None if intent is None else intent.price / UNIT,
                    "quote_index": quote.quote, "quote_utc": quote_at, "quote_price": None if quote.price is None else quote.price / UNIT,
                    "quote_bid": None if quote.bid is None else quote.bid / UNIT, "quote_ask": None if quote.ask is None else quote.ask / UNIT,
                    "spread_pips": None if quote.bid is None else (quote.ask - quote.bid) / PIP,
                    "initial_stop": watch.stop / UNIT,
                    "risk_pips": None if quote.status != "ELIGIBLE_QUOTE" else watch.side * (quote.price - watch.stop) / PIP,
                    "c_utc": None if intent is None else timestamp(tape.ticks[intent.c_quote, 0]).isoformat(timespec="milliseconds"),
                    "c_price": None if intent is None else intent.c_price / UNIT,
                    "p_to_a_signed_macd": watch.incoming,
                    "signed_macd_at_c": None if intent is None else intent.c_macd,
                    "signed_decision_macd": None if intent is None else intent.main,
                    "a_known_at": timestamp(tape.ticks[watch.a_known, 0]).isoformat(timespec="milliseconds"),
                    "b_known_at": timestamp(tape.ticks[watch.b_known, 0]).isoformat(timespec="milliseconds"),
                    "macd_diagnostic": case.macd_reason if name == "earlier_macd" else None,
                })
    return result


def summarize(rows, labels):
    counts, ids = {}, {}
    for delay in LATENCIES:
        counts[str(delay)], ids[delay] = {}, {}
        for policy in POLICIES:
            subset = [row for row in rows if row["policy"] == policy and row["latency_ms"] == delay]
            fills = [row for row in subset if row["status"] == "ELIGIBLE_QUOTE"]
            counts[str(delay)][policy] = {
                "intent": sum(row["decision_index"] is not None for row in subset), "eligible_quotes": len(fills),
                "by_label": {key: sum(row["label"] == key for row in fills) for key in ("clear", "chop", "ambiguous")},
                "by_side": {str(key): sum(row["side"] == key for row in fills) for key in (-1, 1)},
                "status": dict(Counter(row["status"] for row in subset)),
            }
            ids[delay][policy] = {row["case"] for row in fills if row["label"] == "clear"}
    tests = {}
    for delay in (0, 250):
        c = counts[str(delay)]
        tests[str(delay)] = {
            "retains_all_price_only_clear": ids[delay]["earlier_price"] <= ids[delay]["earlier_macd"],
            "reduces_chop": c["earlier_macd"]["by_label"]["chop"] < c["earlier_price"]["by_label"]["chop"],
            "adds_clear_versus_strict": len(ids[delay]["earlier_macd"]) > len(ids[delay]["strict"]),
        }
    supported = len(ids[250]["earlier_price"]) >= 4
    return {
        "labels": dict(Counter(labels.values())), "counts": counts, "gate_checks": tests,
        "at_least_four_clear_price_only_at_250ms": supported,
        "advance": supported and all(all(row.values()) for row in tests.values()),
    }


def report(out, pair, cases, labels, rows, summary):
    sections = []
    for delay in LATENCIES:
        tr = []
        for policy, row in summary["counts"][str(delay)].items():
            clear, chop, ambiguous = (row["by_label"][kind] for kind in ("clear", "chop", "ambiguous"))
            tr.append(f"<tr><th>{policy.replace('_', ' ')}</th><td>{row['intent']}</td><td>{row['eligible_quotes']}</td>"
                      f"<td>{clear}</td><td>{chop}</td><td>{ambiguous}</td></tr>")
        sections.append(f"<h3>{delay} ms</h3><table><tr><th>Rule</th><th>Intents</th><th>Eligible quotes</th>"
                        f"<th>Clear</th><th>Chop</th><th>Ambiguous</th></tr>{''.join(tr)}</table>")
    scored = out / "scored"
    scored.mkdir()
    galleries = []
    for case_id, case in cases.items():
        found = [row for row in rows if row["case"] == case_id and row["latency_ms"] == 250]
        draw(scored / f"{case_id}.png", case_id, case, found)
        table = "".join(f"<tr><th>{row['policy'].replace('_', ' ')}</th><td>{row['decision_utc'] or '—'}</td>"
                        f"<td>{row['quote_utc'] or '—'}</td><td>{row['quote_price'] or '—'}</td>"
                        f"<td>{row['status'].replace('_', ' ').lower()}</td></tr>" for row in found)
        galleries.append(f'<details><summary>{case_id} · {labels[case_id]} · {"Long" if case.episode.side == 1 else "Short"}'
                         f'</summary><p><a href="masked/{case_id}.png">Masked review chart</a></p>'
                         f'<a href="scored/{case_id}.png"><img src="scored/{case_id}.png" loading="lazy" alt="{case_id} decisions"></a>'
                         f"<table><tr><th>Rule</th><th>Decision UTC</th><th>Later quote UTC</th><th>Price</th><th>Result</th></tr>{table}</table></details>")
    verdict = "Meets the pilot progression criteria" if summary["advance"] else "Falls short of the pilot progression criteria"
    labels_summary = ", ".join(f"{summary['labels'].get(kind, 0)} {kind}" for kind in ("clear", "chop", "ambiguous"))
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{pair} Shopster entry pilot</title><style>
:root{{color-scheme:dark;background:#0b111b;color:#edf4ff;font:16px/1.55 system-ui}}
main{{max-width:1220px;margin:auto;padding:22px 25px 60px}} a{{color:#83c9ff}} table{{border-collapse:collapse;text-align:left}}
th,td{{padding:.42em .9em;border-bottom:1px solid #344358}} details{{border-bottom:1px solid #344358;padding:.54em 0}}
summary{{cursor:pointer}} img{{width:100%;height:auto;border:1px solid #344358;border-radius:5px}}
</style><main><h1>{pair} Shopster entry pilot</h1><p>{labels_summary} across 48 masked development cases.</p>
<p><strong>{escape(verdict)}.</strong> Counts describe observed quote availability at the modeled latency.</p>
<p><a href="summary.json">Checks and counts</a> · <a href="outcomes.json">Decision and quote trace</a></p>
{''.join(sections)}<h2>Review the cases at 250 ms</h2>
<p>Diamonds mark decisions. Circles mark eligible observed quotes. Crosses mark quotes that failed the entry checks.</p>
{''.join(galleries)}</main></html>"""
    with (out / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(page)


def score(data: Path, out: Path, pair: str, label_file: Path):
    if (out / "summary.json").exists() or (out / "scored").exists():
        raise FileExistsError("The masked packet was already scored")
    label_raw = label_file.read_bytes()
    labels = json.loads(label_raw)
    cases, bound = roster(data, pair)
    if json.loads((out / "masked-roster.json").read_bytes()) != bound:
        raise ValueError("The masked roster or its bound sources changed")
    if set(cases) != set(labels) or set(labels.values()) - {"clear", "chop", "ambiguous"}:
        raise ValueError("The label file must classify every masked chart")
    rows = _outcomes(cases, labels)
    results = summarize(rows, labels)
    results["labels_sha256"] = sha256(label_raw).hexdigest()
    _json(out / "outcomes.json", rows)
    _json(out / "summary.json", results)
    report(out, pair, cases, labels, rows, results)
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mask", "score"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", choices=("GBPUSD", "EURUSD"), required=True)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if args.stage == "mask":
        mask(args.data, args.out, args.pair)
    elif args.labels:
        score(args.data, args.out, args.pair, args.labels)
    else:
        parser.error("scoring requires a completed label file")


if __name__ == "__main__":
    main()
