"""Reconstruct decision-time features on the sealed Shopster response roster."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
import gzip
import json
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

from . import cfd_quotes
from .adx import AdxTemaBands
from .shopster import playbook, replay
from .shopster_development import MINUTE, SIGNAL_FRAMES, SYMBOLS, _binding, _clock, _digest, _write
from .shopster_drive_minutes import _archive, _history
from .shopster_market_development import ENGINE as BASELINE_ENGINE, source_files as baseline_sources
from .shopster_market_tapes import load_market_quotes, observed_minutes, signal_candles
from .shopster_multiframe import SESSIONS, session_at
from .shopster_nq_development import read_rows, scope
from .shopster_nq_geometry import MOMENTUM_FEATURES, PRICE_FEATURES, entry_geometry
from .shopster_outcomes import _settings
from .shopster_tick_pilot import _json


COHORT = "london_or_new_york"
EXTRA = ("bars_since_activation", "round_trip_cost_over_risk", "sweep", "side", "macd_level",
         "macd_change", "body_over_tr20", "compression", "spread_over_tr20", "ema89_distance",
         "ema174_distance", "ema729_distance", "adx14")
COLUMNS = (*PRICE_FEATURES, *MOMENTUM_FEATURES, *EXTRA, *(f"session_{name}" for name in SESSIONS))
FEATURE_ENGINE = "shopster_pooling_features_v1"
SINK = "features.jsonl.gz"


def feature_sources():
    names = ("shopster_pooling_features.py", "adx.py")
    return {**baseline_sources(), **{f"fx_index/{name}": _digest(Path(__file__).with_name(name)) for name in names}}


def baseline_cell(baseline, pair, frame, *, smoke=False, check_files=("parents.jsonl.gz", "signals.jsonl.gz")):
    cell = baseline / ("smoke-v2" if smoke else "full") / pair / f"{frame}m"
    source = cell / "DEVELOPMENT.json"
    digest = _digest(source)
    if not smoke:
        integration = json.loads((baseline / "INTEGRATION.json").read_bytes())
        if integration["development_receipts_sha256"][source.relative_to(baseline).as_posix()] != digest:
            raise ValueError("The four-market source receipt differs from its integrated audit")
    receipt = json.loads(source.read_bytes())
    start, end = scope(smoke)
    if (receipt["engine"] != BASELINE_ENGINE or receipt["pair"] != pair or receipt["frame"] != frame
            or receipt["smoke"] != smoke or receipt["start_inclusive"] != start.isoformat()
            or receipt["availability_cutoff_exclusive"] != end.isoformat()):
        raise ValueError("Wrong four-market source scope")
    for filename in check_files:
        if _digest(cell / filename) != receipt["file_sha256"][filename]:
            raise ValueError(f"The bound {pair} {frame}m {filename} changed")
    return cell, receipt, digest


def _open_signals(cell, receipt):
    candidates = {}
    for row in read_rows(cell / "signals.jsonl.gz"):
        if COHORT not in row["cohorts"]:
            continue
        key = row["parent"]
        if key in candidates:
            raise ValueError("The union cohort has more than one response per parent")
        # Only decision-time fields enter feature extraction.
        fields = ("side", "segment_ms", "decision", "initial_stop", "risk_usd", "decision_bid",
                  "decision_macd", "decision_signal", "decision_depth", "sweep", "pivots")
        candidates[key] = {field: row[field] for field in fields}
    groups = defaultdict(list)
    for row in read_rows(cell / "parents.jsonl.gz"):
        key = row["parent"]
        if key not in candidates:
            continue
        choice = candidates.pop(key)
        if (row["responses"].get(COHORT) != choice["decision"]
                or any(row[name] != choice[name] for name in ("side", "initial_stop", "risk_usd", "segment_ms"))):
            raise ValueError("The response and parent records disagree")
        groups[choice["segment_ms"]].append((row, choice))
    expected = receipt["counts"]["by_cohort"][COHORT]["price_response"]
    if candidates or sum(map(len, groups.values())) != expected:
        raise ValueError("The feature roster is incomplete")
    return groups


def _feature_row(pair, frame, parent, row, history, approaches, starts, ends, adx, costs):
    clock = datetime.fromisoformat(row["decision"])
    activation = datetime.fromisoformat(parent["activation"])
    a_known = datetime.fromisoformat(parent["a_known_at"])
    b_known = datetime.fromisoformat(parent["b_known_at"])
    side = row["side"]
    a, b, c = (starts[row["pivots"][name]["time"]] for name in ("A", "B", "C"))
    t, active = ends[row["decision"]], ends[parent["activation"]]
    stop = row["initial_stop"]
    if (side not in (-1, 1) or not a_known <= b_known <= activation <= clock
            or not all(point.bar.known_at <= clock for point in (a, b, c, t, active))
            or t.bar.end != clock or t.bar.bid.close != row["decision_bid"]
            or t.macd != row["decision_macd"] or t.signal != row["decision_signal"]
            or not a.ordinal < b.ordinal < c.ordinal < t.ordinal):
        raise ValueError("A saved decision does not match its complete source history")
    edges = (side * playbook._adverse(a, side), side * playbook._favorable(b, side),
             side * playbook._adverse(c, side))
    if edges != tuple(row["pivots"][name]["price"] for name in ("A", "B", "C")):
        raise ValueError("The saved retest operands did not reconstruct")
    anchor = SimpleNamespace(signal=SimpleNamespace(first=a, bounce=b, side=side, stop=stop),
                             episode=parent["parent"], decision=activation, a_available=a_known, b_available=b_known)
    response = SimpleNamespace(signal=SimpleNamespace(retest=c, decision=t, side=side),
                               episode=parent["parent"], decision=clock)
    values = entry_geometry(SimpleNamespace(activation=anchor), response, history, approaches)
    if values["decision_depth"] != row["decision_depth"]:
        raise ValueError("The response geometry differs from the original decision")
    bid, ask, scale = t.bar.bid.close, t.bar.ask.close, t.tr20
    risk = row["risk_usd"]
    if risk <= 0 or ask < bid:
        raise ValueError("The decision lacks usable risk and quote inputs")
    usd_per_price = replay.INTENDED_USD / active.bar.bid.close
    crossing_cost = costs if costs is not None else (ask - bid + 2 * replay.FEE_RATE * bid) * usd_per_price
    prior = history[t.ordinal - 1]
    values.update(
        bars_since_activation=(clock - activation) / (frame * MINUTE),
        round_trip_cost_over_risk=crossing_cost / risk,
        sweep=float(row["sweep"]),
        side=float(side),
        macd_level=side * t.macd / scale if scale else None,
        macd_change=side * (t.macd - prior.macd) / scale if scale else None,
        body_over_tr20=side * (bid - t.bar.bid.open) / scale if scale else None,
        compression=t.compression,
        spread_over_tr20=(ask - bid) / scale if scale else None,
        ema89_distance=side * (bid - t.ema89) / scale if scale and t.ema89 is not None else None,
        ema174_distance=side * (bid - t.ema174) / scale if scale and t.ordinal >= 174 else None,
        ema729_distance=side * (bid - t.ema729) / scale if scale and t.ema729 is not None else None,
        adx14=adx,
    )
    session = session_at(clock)
    values.update({f"session_{name}": float(session == name) for name in SESSIONS})
    if tuple(values) != COLUMNS or not all(value is None or isfinite(value) for value in values.values()):
        raise ValueError("Unexpected decision feature schema or nonfinite input")
    return {"pair": pair, "frame": frame, "parent": parent["parent"], "activation": parent["activation"],
            "decision": row["decision"], "available": t.bar.known_at, "features": list(values.values())}


def _span_features(pair, frame, candles, inputs, costs):
    points, approaches = _history(candles)
    starts = {point.bar.start.isoformat(): point for point in points.values()}
    ends = {point.bar.end.isoformat(): point for point in points.values()}
    desired = {ends[row["decision"]].ordinal for _, row in inputs}
    last_needed = max(desired)
    adx, supported, levels = AdxTemaBands(), Counter(), {}
    for ordinal, point in points.items():
        if ordinal > last_needed:
            break
        bid = point.bar.bid
        current = adx.update(bid.high, bid.low, bid.close)
        if ordinal in desired:
            levels[ordinal] = current.adx14
            supported["adx_tema789_available_decisions"] += current.adx_position is not None
    rows = [_feature_row(pair, frame, parent, signal, points, approaches, starts, ends,
                         levels[ends[signal["decision"]].ordinal], costs) for parent, signal in inputs]
    return rows, supported


def run(data, baseline, pair, out, *, smoke=False):
    start, end = scope(smoke)
    sources = feature_sources()
    cells = {frame: baseline_cell(baseline, pair, frame, smoke=smoke) for frame in SIGNAL_FRAMES}
    groups = {frame: _open_signals(cell, receipt) for frame, (cell, receipt, _) in cells.items()}
    archive = _archive(data, pair)
    bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
    binding = bind(pair, archive)
    if any(receipt["source_binding"] != binding or receipt["source_files"] != baseline_sources()
           for _, receipt, _ in cells.values()):
        raise ValueError("Baseline source custody differs from feature extraction")
    quotes, _ = load_market_quotes(pair, archive, start, end)
    execution = _settings(pair, stress=False)["base"]
    costs = 2 * execution.round_trip_usd if execution is not None else None
    out.mkdir(parents=True, exist_ok=False)
    counts, coverage = defaultdict(Counter), defaultdict(Counter)
    with ExitStack() as stack:
        writers = {}
        for frame in SIGNAL_FRAMES:
            destination = out / f"{frame}m"
            destination.mkdir()
            writers[frame] = stack.enter_context(gzip.open(destination / SINK, "wt", encoding="utf-8", compresslevel=3))
        announced = None
        for segment, minutes in observed_minutes(pair, quotes, end):
            stamp = _clock(segment)
            quarter = (stamp.year, (stamp.month - 1) // 3 + 1)
            if quarter != announced:
                print(f"{pair} {quarter[0]} Q{quarter[1]}, {sum(c['rows'] for c in counts.values()):,} features", flush=True)
                announced = quarter
            for frame in SIGNAL_FRAMES:
                inputs = groups[frame].pop(segment, None)
                if not inputs:
                    continue
                rows, supported = _span_features(pair, frame, signal_candles(minutes, frame), inputs, costs)
                counts[frame].update(supported)
                for row in rows:
                    _write(writers[frame], row)
                    counts[frame]["rows"] += 1
                    coverage[frame].update(name for name, value in zip(COLUMNS, row["features"], strict=True)
                                           if value is not None)
    if any(groups.values()) or feature_sources() != sources or bind(pair, archive) != binding:
        raise ValueError("Unmatched signals or changed feature sources")
    for frame, (cell, original, digest) in cells.items():
        destination = out / f"{frame}m"
        if (counts[frame]["rows"] != original["counts"]["by_cohort"][COHORT]["price_response"]
                or _digest(cell / "DEVELOPMENT.json") != digest):
            raise ValueError("Feature rows and their original decision roster changed")
        _json(destination / "FEATURES.json", {
            "engine": FEATURE_ENGINE, "pair": pair, "frame": frame, "cohort": COHORT, "smoke": smoke,
            "development_receipt_sha256": digest, "feature_sha256": _digest(destination / SINK),
            "source_files": sources, "source_binding": binding, "columns": COLUMNS, "counts": dict(counts[frame]),
            "feature_support": {name: coverage[frame][name] for name in COLUMNS},
        })
        print(f"{pair} {frame}m, {counts[frame]['rows']:,} decision features", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--pair", required=True, choices=SYMBOLS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.data, args.baseline, args.pair, args.out, smoke=args.smoke)


if __name__ == "__main__":
    main()
