"""Reproduce the pinned minute comparator and verify its recorded payload."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

from . import cfd_quotes, shopster_drive_minutes as original
from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _binding, _digest
from .shopster_tick_pilot import _json


PIN = "859ac6a5d200fed74a2065335893358752fac2a8"
RUN_SHA256 = "435864c5c94d8905faa30ad57961c225da9c2bd7e6f4ef2f3128c084ab644b58"
FROZEN = Path("derived/shopster/drive-timing-pilot-20261123/minute-transfer-native-warmup")


def archive_receipts(data):
    return {
        pair: (cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding)(pair, original._archive(data, pair))
        for pair in SYMBOLS
    }


def _equal(actual, expected, evidence):
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Frozen anchor comparator differs in {evidence}")


def _compare_rows(path, frozen):
    checks = fills = 0
    cells = {}
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as actual, gzip.open(frozen, "rb") as expected:
        for number, (left, right) in enumerate(zip_longest(actual, expected), 1):
            if left != right:
                raise ValueError(f"Frozen anchor row differs at row {number}")
            checks += 1
            digest.update(left)
            row = json.loads(left)
            key = f"{row['pair']}/{row['frame']}/{row['scenario']}"
            cells[key] = cells.get(key, 0) + 1
            fills += int(row["paired_result"]["entry"] is not None)
    return checks, fills, cells, digest.hexdigest()


def reproduce(data, out):
    frozen = data / FROZEN
    run_path = frozen / "RUN.json"
    _equal(_digest(run_path), RUN_SHA256, "RUN hash")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    _equal(run["engine_commit"], PIN, "engine pin")
    _equal(run["sources"], original._sources_minutes(), "source hashes")
    _equal(run["archive_receipts"], archive_receipts(data), "archive receipts")
    _equal(run["frames"], SIGNAL_FRAMES, "cadences")
    _equal(run["weeks"], original.EVALUATION, "forward weeks")
    calibration = frozen / "calibration.json"
    old_ledger = frozen / "episodes.jsonl.gz"
    _equal(_digest(calibration), run["calibration_sha256"], "frozen calibration hash")
    _equal(_digest(old_ledger), run["ledger_sha256"], "frozen ledger hash")

    coverage = {}
    fit = original._fit(data, coverage)
    calibration_record = {
        "engine_commit": PIN, "weeks": original.CALIBRATION, "coverage": coverage, **fit
    }
    _equal(calibration_record, json.loads(calibration.read_text(encoding="utf-8")), "calibration")
    _json(out / "anchor-calibration.json", calibration_record)
    print("Reproduced frozen calibration", flush=True)

    new_ledger = out / "anchor-episodes.jsonl.gz"
    coverage = {}
    counts, rows = original._evaluate(data, fit, new_ledger, coverage)
    _equal(coverage, run["coverage"], "forward coverage")
    _equal(counts, run["counts"], "replay counters")
    _equal(rows, run["ledger_rows"], "total rows")
    checked, fills, cells, row_digest = _compare_rows(new_ledger, old_ledger)
    _equal(rows, checked, "checked rows")
    _equal(sorted(key for key in cells if key.endswith("/base")),
           sorted(f"{pair}/{frame}/base" for pair in SYMBOLS for frame in SIGNAL_FRAMES), "base cells")
    _equal(run["sources"], original._sources_minutes(), "post-run sources")
    _equal(run["archive_receipts"], archive_receipts(data), "post-run archive receipts")
    proof = {
        "frozen_engine_pin": PIN, "frozen_run_sha256": RUN_SHA256,
        "reproduced_ledger_sha256": _digest(new_ledger), "decompressed_ledger_sha256": row_digest,
        "rows": rows, "opening_clocks": fills, "cells": cells,
        "sources": run["sources"], "archive_receipts": run["archive_receipts"],
    }
    _json(out / "ANCHOR_PARITY.json", proof)
    return proof


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    proof = reproduce(args.data, args.out)
    print(f"Matched {proof['rows']} frozen rows and {proof['opening_clocks']} opening clocks", flush=True)


if __name__ == "__main__":
    main()
