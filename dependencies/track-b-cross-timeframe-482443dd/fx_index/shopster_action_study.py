"""Construct paired Shopster entry and exit targets on the six development weeks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
import gzip
import json
from pathlib import Path

from . import cfd_quotes
from .sessions import LONDON_NEW_YORK
from .shopster import expansion, playbook, replay
from .shopster_action_replay import ActionReplay, unsupported
from .shopster_action_states import (
    FLAT_FEATURES, HELD_FEATURES, Branch, action_view, flat_features, flat_plans,
    held_features, roster, state_metadata,
)
from .shopster_anchor_parity import archive_receipts
from .shopster_context_check import study_segments
from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _digest, _write
from .shopster_drive_minutes import CALIBRATION, EVALUATION, _history, _sources_minutes
from .shopster_multiframe import ANCHOR_FEATURES, CONTEXT_FEATURES, ContextBook
from .shopster_outcomes import _settings
from .shopster_pilot_ticks import utc
from .shopster_positions import STARTING_UNITS
from .shopster_tick_pilot import _json


FLAT_CONTRASTS = {"enter_skip": ("enter", "skip"), "wait_skip": ("wait", "skip"),
                  "enter_wait": ("enter", "wait")}
HELD_CONTRASTS = {"reduce_hold": ("reduce", "hold"), "close_hold": ("close", "hold")}
ENGINE = "shopster_paired_actions_v1"


def contrasts(actions, pairs):
    result = {}
    for name, (left, right) in pairs.items():
        a, b = actions[left], actions[right]
        supported = all(view["feasible"] and view["mature_at"] and view["net_r"] is not None for view in (a, b))
        result[name] = {
            "net_r": a["net_r"] - b["net_r"] if supported else None,
            "mature_at": max(a["mature_at"], b["mature_at"]) if supported else None,
        }
    return result


def _record(stream, stats, row, pairs):
    for name, block in row["blocks"].items():
        if block["status"] == "complete" and not block["known_at"] <= block["expected_end"] <= row["decision"]:
            raise ValueError(f"Unavailable context at {name}m")
    row["contrasts"] = contrasts(row["actions"], pairs)
    stats["states"] += 1
    for name, action in row["actions"].items():
        stats[f"{name}_feasible"] += int(action["feasible"])
        stats[f"{name}_resolved"] += int(action["net_r"] is not None)
        stats[f"{name}_opened"] += int(action["opened"])
    for name, contrast in row["contrasts"].items():
        stats[name] += int(contrast["net_r"] is not None)
    for name, value in row["features"].items():
        stats[f"feature/{name}"] += int(value is not None)
    _write(stream, row)


def _parent_rows(parent, engine, book, points, approaches, identity, flat, held, counts):
    plans, reference = flat_plans(parent, engine)
    execution = engine.execution
    counts["flat"]["parents"] += 1
    for plan in plans:
        row = plan.row
        resolved = plan.constraint is None
        data = state_metadata(parent, row.signal.decision, book)
        retest = row.signal.retest
        data.update({
            **identity, "state": "active" if resolved else plan.constraint.reason,
            "c_close": retest.bar.end,
            "c_price": row.signal.side * playbook._adverse(retest, row.signal.side),
            "native_strict_route": row.strict_route,
            "gate": row.gate,
            "features": flat_features(parent, row, points, approaches, execution),
            "actions": {name: action_view(branch, parent.risk, feasible, execution=execution)
                        for name, branch, feasible in (
                            ("enter", plan.enter, resolved and row.eligible),
                            ("wait", plan.wait, resolved),
                            ("skip", plan.skip, resolved),
                        )},
        })
        _record(flat, counts["flat"], data, FLAT_CONTRASTS)

    if reference is None:
        return
    counts["held"]["reference_intents"] += 1
    trade = reference.trace.trade
    if not trade.outcome.opened:
        return
    counts["held"]["parents"] += 1
    hold = action_view(reference, parent.risk, True, execution=execution)
    for state, features in held_features(parent, reference):
        data = state_metadata(parent, state.point, book)
        clock = data["decision"]
        actions = {"hold": hold}
        for name, feasible in (("reduce", state.units == STARTING_UNITS), ("close", True)):
            if feasible:
                trace = engine.value_path(reference.order, intervention=(clock, name.upper()))
                if trace.trade.entry != trade.entry:
                    raise ValueError("A held action changed the frozen entry")
                branch = Branch(trace.trade.outcome, reference.order, trace)
            else:
                branch = Branch(unsupported("ALREADY_REDUCED"))
            actions[name] = action_view(branch, parent.risk, feasible, execution=execution)
        data.update({
            **identity, "entry_decision": reference.order.decision,
            "reference_pending": state.reference_pending, "partial_extrema": state.partial_extrema,
            "features": features, "actions": actions,
        })
        _record(held, counts["held"], data, HELD_CONTRASTS)


def source_files():
    files = _sources_minutes()
    root = Path(__file__).resolve().parents[1]
    new = (
        "fx_index/adx.py", "fx_index/shopster_anchor_parity.py", "fx_index/shopster_multiframe.py",
        "fx_index/shopster_context_check.py", "fx_index/shopster_action_replay.py",
        "fx_index/shopster_action_states.py", "fx_index/shopster_action_study.py",
        "docs/SHOPSTER_LEARNED_FEATURE_DESIGN.md", "docs/SHOPSTER_LEARNED_FEATURE_REGISTER.md",
    )
    return {**files, **{name: _digest(root / name) for name in new}}


def run(data, context, out):
    proof_path = context / "CONTEXT_CHECK.json"
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if (proof["clock_checks"] != len(SIGNAL_FRAMES) * proof["rows"]
            or _digest(context / "anchor-context.jsonl.gz") != proof["ledger_sha256"]):
        raise ValueError("Paired outcomes need verified context evidence")
    sources, archives = source_files(), archive_receipts(data)
    if any(sources[f"fx_index/{name}"] != digest for name, digest in proof["source_files"].items()):
        raise ValueError("Context reader changed since its clock verification")
    out.mkdir(parents=True, exist_ok=False)
    files = {name: out / f"{name}.jsonl.gz" for name in ("flat", "held")}
    coverage = {}
    counts = defaultdict(lambda: {"flat": Counter(), "held": Counter()})
    last = None
    with ExitStack() as stack:
        streams = {name: stack.enter_context(gzip.open(path, "wt", encoding="utf-8", compresslevel=3))
                   for name, path in files.items()}
        for pair, week, minutes, derive in study_segments(data, (*CALIBRATION, *EVALUATION), coverage):
            if last != (pair, week):
                print(f"Building paired actions for {pair} {week}", flush=True)
                last = pair, week
            book = ContextBook(minutes)
            first_score = utc(week) + timedelta(days=1)
            cfd = pair in cfd_quotes.PROXIES
            pip, tick = (cfd_quotes.POINT, cfd_quotes.TICK) if cfd else (.0001, .00001)
            settings = _settings(pair, stress=True)
            for frame in SIGNAL_FRAMES:
                candles = derive(minutes, frame)
                points, approaches = _history(candles)
                engines = {scenario: ActionReplay(minutes, candles, execution, tick=tick)
                           for scenario, execution in settings.items()}
                for parent in roster(engines["base"], candles, pip, tick, points, score_from=first_score):
                    for scenario, engine in engines.items():
                        identity = {
                            "pair": pair, "week": week, "frame": frame, "scenario": scenario,
                            "segment_start": minutes.slots[0].start,
                        }
                        _parent_rows(parent, engine, book, points, approaches, identity, **streams,
                                     counts=counts[f"{pair}/{frame}/{scenario}"])
    if sources != source_files() or archives != archive_receipts(data):
        raise ValueError("Action sources changed during the study")
    if any(not counts[f"{pair}/{frame}/base"]["flat"]["states"] for pair in SYMBOLS for frame in SIGNAL_FRAMES):
        raise ValueError("An expected base-cost cell has no states")
    record = {
        "engine": ENGINE, "context_sha256": _digest(proof_path),
        "sources": sources, "archives": archives,
        "fit_weeks": CALIBRATION, "forward_weeks": EVALUATION,
        "warmup": "Monday within each week, decisions Tuesday through Friday",
        "frames": SIGNAL_FRAMES,
        "model_blocks": {"anchor": ANCHOR_FEATURES, "context": CONTEXT_FEATURES, "flat": FLAT_FEATURES,
                         "held": HELD_FEATURES, "session": "categorical"},
        "files": {name: {"sha256": _digest(path), "rows": sum(value[name]["states"] for value in counts.values())}
                  for name, path in files.items()},
        "entry_windows": [asdict(window) for window in LONDON_NEW_YORK],
        "costs": {pair: {name: setting.assumptions() if setting else {"fx_fee_rate": replay.FEE_RATE}
                         for name, setting in _settings(pair, stress=True).items()} for pair in SYMBOLS},
        "fib_ratios": expansion.RATIOS, "counts": counts, "coverage": coverage,
    }
    # The shared serializer accepts datetimes, while session windows carry wall times.
    record["entry_windows"] = [{key: value.isoformat() if key in ("opens", "closes") else value
                                for key, value in row.items()} for row in record["entry_windows"]]
    _json(out / "ACTIONS.json", record)
    print(f"Saved {record['files']['flat']['rows']:,} flat and {record['files']['held']['rows']:,} held rows", flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--context", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.context, args.out)


if __name__ == "__main__":
    main()
