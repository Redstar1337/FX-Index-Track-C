"""Attach completed-bar context to the verified Shopster comparator."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import cfd_quotes, shopster_cfd
from .shopster import indicators, market
from .shopster_anchor_parity import PIN, RUN_SHA256, archive_receipts
from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _digest, _ms, _schedule, _write
from .shopster_drive_minutes import EVALUATION, _archive, _minute_tapes, _sources_minutes
from .shopster_multiframe import ContextBook
from .shopster_pilot_ticks import utc
from .shopster_tick_pilot import _json


def study_segments(data, weeks, coverage):
    calendar = _schedule(utc(weeks[-1]) + timedelta(days=5), np)
    for pair in SYMBOLS:
        cfd = pair in cfd_quotes.PROXIES
        derive = shopster_cfd.derive if cfd else market.derive
        for week in weeks:
            start, end = _ms(utc(week)), _ms(utc(week) + timedelta(days=5))
            scope = calendar[calendar.searchsorted(start):calendar.searchsorted(end)]
            for minutes in _minute_tapes(pair, _archive(data, pair), week, scope, coverage.setdefault(pair, {})):
                yield pair, week, minutes, derive


def _read_parity(parity):
    path = parity / "ANCHOR_PARITY.json"
    proof = json.loads(path.read_text(encoding="utf-8"))
    ledger = parity / "anchor-episodes.jsonl.gz"
    if (proof["frozen_engine_pin"] != PIN or proof["frozen_run_sha256"] != RUN_SHA256
            or proof["reproduced_ledger_sha256"] != _digest(ledger)):
        raise ValueError("Context coverage needs a verified anchor comparison")
    rows = defaultdict(lambda: defaultdict(list))
    identities = set()
    with gzip.open(ledger, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["pair"], row["week"], row["frame"]
            clock = datetime.fromisoformat(row["decision"])
            identity = (*key, clock, row["episode"], row["scenario"])
            if identity in identities:
                raise ValueError("Duplicate frozen comparator identity")
            identities.add(identity)
            rows[key][clock].append((row, sha256(line).hexdigest()))
    if len(identities) != proof["rows"]:
        raise ValueError("Anchor row count mismatch")
    return proof, rows


def _check_block(minutes_by_start, frame, clock, block):
    epoch_minute = int(clock.timestamp()) // 60
    expected = datetime.fromtimestamp((epoch_minute // frame) * frame * 60, clock.tzinfo)
    if block["expected_end"] != expected:
        raise ValueError("Context selected the wrong scheduled close")
    members = [minutes_by_start.get(expected - timedelta(minutes=index)) for index in range(frame, 0, -1)]
    if None in members:
        if block["status"] == "complete":
            raise ValueError("Context used an incomplete minute bucket")
        return
    known = max(bar.known_at for bar in members)
    if (block["known_at"] != known or block["source_end"] != expected
            or (block["status"] == "complete") != (known <= expected <= clock)):
        raise ValueError("Context bucket does not match its source clock")


def run(data, parity, out):
    proof, rows = _read_parity(parity)
    if proof["sources"] != _sources_minutes() or proof["archive_receipts"] != archive_receipts(data):
        raise ValueError("Anchor source changed before the join")
    out.mkdir(parents=True, exist_ok=False)
    coverage = {}
    counts = defaultdict(Counter)
    destination = out / "anchor-context.jsonl.gz"
    matched = checks = 0
    with gzip.open(destination, "wt", encoding="utf-8", compresslevel=3) as stream:
        for pair, week, minutes, derive in study_segments(data, EVALUATION, coverage):
            native = ContextBook(minutes)
            minute_bars = {slot.start: slot.bar for slot in minutes.slots}
            for frame in SIGNAL_FRAMES:
                pending = rows[(pair, week, frame)]
                if not pending:
                    continue
                candles = derive(minutes, frame)
                for snapshot in indicators.snapshots(candles.slots, frame):
                    if snapshot.decision not in pending or snapshot.point is None:
                        continue
                    native.require_anchor(frame, snapshot.point)
                    for row, digest in pending.pop(snapshot.decision):
                        blocks = native.blocks(frame, snapshot.decision, row["side"])
                        matched += 1
                        for key, block in blocks.items():
                            _check_block(minute_bars, int(key), snapshot.decision, block)
                            checks += 1
                            if row["scenario"] == "base":
                                count = counts[f"{pair}/{frame}/{key}"]
                                count["rows"] += 1
                                count[block["status"]] += 1
                                count.update(name for name, value in block["values"].items() if value is not None)
                        _write(stream, {
                            "pair": pair, "week": week, "frame": frame, "scenario": row["scenario"],
                            "episode": row["episode"], "decision": row["decision"], "anchor_row_sha256": digest,
                            "blocks": blocks,
                        })
    if any(rows.values()) or matched != proof["rows"]:
        raise ValueError("Context join lost an original anchor decision")
    record = {
        "parity_sha256": _digest(parity / "ANCHOR_PARITY.json"),
        "ledger_sha256": _digest(destination), "rows": matched, "clock_checks": checks,
        "coverage": coverage, "blocks": counts,
        "clock_convention": "archived M1 publications at minute close, complete due buckets before decision",
        "source_files": {name: _digest(Path(__file__).with_name(name))
                         for name in ("shopster_multiframe.py", "shopster_context_check.py", "adx.py")},
    }
    _json(out / "CONTEXT_CHECK.json", record)
    print(f"Joined {matched} frozen decisions and independently checked {checks} bucket clocks", flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--parity", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.data, args.parity, args.out)


if __name__ == "__main__":
    main()
