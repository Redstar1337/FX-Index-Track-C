"""Reuse sealed Shopster features and reconstruct earlier all-hours decisions."""

import argparse
from collections import defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path

from . import cfd_quotes
from .shopster_development import BEGIN, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _binding, _digest, _write
from .shopster_drive_minutes import _archive
from .shopster_market_development import source_files as baseline_sources
from .shopster_market_tapes import load_market_quotes, observed_minutes, signal_candles
from .shopster_nq_development import read_rows
from .shopster_outcomes import _settings
from .shopster_pooling_features import COHORT, COLUMNS, SINK, _span_features, baseline_cell, feature_sources
from .shopster_tick_pilot import _json


ALL_HOURS = "all_hours"
FIELDS = ("side", "segment_ms", "decision", "initial_stop", "risk_usd", "decision_bid",
          "decision_macd", "decision_signal", "decision_depth", "sweep", "pivots")


def sealed_json(path, expected):
    if _digest(path) != expected:
        raise ValueError(f"Sealed receipt changed: {path}")
    return json.loads(path.read_bytes())


def _job(baseline, pool, published, pair, frame):
    cell, original, digest = baseline_cell(baseline, pair, frame)
    folder = pool / "features" / pair / f"{frame}m"
    receipt = folder / "FEATURES.json"
    old = sealed_json(receipt, published["feature_manifest_hashes"][receipt.relative_to(pool).as_posix()])
    if (old["source_files"] != feature_sources() or old["development_receipt_sha256"] != digest
            or old["source_binding"] != original["source_binding"] or old["columns"] != list(COLUMNS)
            or old["cohort"] != COHORT or _digest(folder / SINK) != old["feature_sha256"]):
        raise ValueError("Saved union features do not match their source")
    seen = {(row["parent"], row["decision"]): row for row in read_rows(folder / SINK)}
    if len(seen) != original["counts"]["by_cohort"][COHORT]["price_response"]:
        raise ValueError("Incomplete union feature roster")

    roster, reuse = {}, []
    for row in read_rows(cell / "signals.jsonl.gz"):
        if ALL_HOURS not in row["cohorts"]:
            continue
        parent, decision = row["parent"], row["decision"]
        if parent in roster:
            raise ValueError("Repeated all-hours parent")
        roster[parent] = {field: row[field] for field in FIELDS}
    if len(roster) != original["counts"]["by_cohort"][ALL_HOURS]["price_response"]:
        raise ValueError("Incomplete all-hours response roster")

    groups = defaultdict(list)
    for row in read_rows(cell / "parents.jsonl.gz"):
        signal = roster.pop(row["parent"], None)
        if signal is None:
            continue
        if (row["responses"][ALL_HOURS] != signal["decision"]
                or any(row[name] != signal[name] for name in ("side", "initial_stop", "risk_usd", "segment_ms"))):
            raise ValueError("Saved decision and parent operands disagree")
        common = seen.get((row["parent"], signal["decision"]))
        if common is None:
            groups[signal["segment_ms"]].append((row, signal))
        else:
            if common["activation"] != row["activation"]:
                raise ValueError("The shared pricing decision has a different activation")
            reuse.append(common)
    if roster:
        raise ValueError("All-hours responses have unmatched parents")
    return groups, reuse, original, digest, old["feature_sha256"]


def run(data, baseline, pool, pair, out):
    published = json.loads((pool / "INTEGRATION.json").read_bytes())
    jobs = {frame: _job(baseline, pool, published, pair, frame) for frame in SIGNAL_FRAMES}
    archive = _archive(data, pair)
    bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
    binding = bind(pair, archive)
    sources = baseline_sources()
    if any(job[2]["source_binding"] != binding or job[2]["source_files"] != sources for job in jobs.values()):
        raise ValueError("All-hours feature reconstruction input changed")
    quotes, _ = load_market_quotes(pair, archive, BEGIN, VALIDATION)
    execution = _settings(pair, stress=False)["base"]
    costs = 2 * execution.round_trip_usd if execution is not None else None
    rebuilt = {frame: [] for frame in SIGNAL_FRAMES}
    announced = None
    for segment, minutes in observed_minutes(pair, quotes, VALIDATION):
        year = datetime.fromtimestamp(segment / 1_000, tz=BEGIN.tzinfo).year
        if year != announced:
            print(f"{pair}: reconstructing {year}; {sum(map(len, rebuilt.values())):,} new rows", flush=True)
            announced = year
        for frame, (groups, _, _, _, _) in jobs.items():
            inputs = groups.pop(segment, None)
            if inputs:
                rows, _ = _span_features(pair, frame, signal_candles(minutes, frame), inputs, costs)
                rebuilt[frame].extend(rows)
    if any(job[0] for job in jobs.values()) or bind(pair, archive) != binding or baseline_sources() != sources:
        raise ValueError("An all-hours feature span is missing or its source changed")

    out.mkdir(parents=True, exist_ok=False)
    for frame, (_, old, original, digest, old_hash) in jobs.items():
        folder = out / f"{frame}m"
        folder.mkdir()
        rows = sorted(old + rebuilt[frame], key=lambda row: (row["decision"], row["parent"]))
        expected = original["counts"]["by_cohort"][ALL_HOURS]["price_response"]
        if len(rows) != expected or len({row["parent"] for row in rows}) != expected:
            raise ValueError("The all-hours feature rows are incomplete")
        sink = folder / SINK
        with gzip.open(sink, "wt", encoding="utf-8", compresslevel=3) as stream:
            for row in rows:
                _write(stream, row)
        _json(folder / "FEATURES.json", {
            "pair": pair, "frame": frame, "cohort": ALL_HOURS, "columns": COLUMNS,
            "development_receipt_sha256": digest, "union_feature_sha256": old_hash,
            "feature_sha256": _digest(sink), "source_binding": binding, "source_files": feature_sources(),
            "reconstruction_sha256": _digest(Path(__file__)), "rows": len(rows),
            "reused": len(old), "reconstructed": len(rebuilt[frame]),
        })
        print(f"{pair} {frame}m: {len(rows):,} features ({len(old):,} reused)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "pool", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pair", choices=SYMBOLS, required=True)
    args = parser.parse_args()
    run(args.data, args.baseline, args.pool, args.pair, args.out)


if __name__ == "__main__":
    main()
