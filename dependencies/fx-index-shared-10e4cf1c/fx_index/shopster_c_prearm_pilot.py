"""Freeze a blinded Shopster C pre-arm review sample without scoring outcomes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil

import numpy as np

from .shopster_pilot_charts import contact_sheets, draw
from .shopster_pilot_ticks import (
    EPOCH, HEADER, MILLISECOND, UNIT, _clock_key, price, timestamp, utc,
)
from .shopster_retest_scores import ORDINARY, SWEEP
from .shopster_c_prearm_entry import c_prearm_intent
from .shopster_tick_entry import (
    GAP_MS, WARMUP, Episode, RangeTape, Response, _allowed, build_tape,
    case_for, episodes, execute, in_band,
)


PAIRS = ("GBPUSD", "EURUSD")
FRESH_WINDOWS = ("2015-09-14", "2017-09-11", "2019-09-09")
ANCHOR_WEEK = "2020-05-11"
SAMPLE_PER_STRATUM = 2
LABELS = ("clear", "chop", "ambiguous")


@dataclass(frozen=True, slots=True)
class SourceBound:
    path: Path
    pair: str
    copy_sha256: str
    file_size: int
    mtime_ns: int
    prefix_sha256: str
    prefix_end: int
    quote_proof_sha256: str
    anchor: dict


@dataclass(frozen=True, slots=True)
class MaskedCase:
    case_id: str
    pair: str
    week: str
    session: str
    identity: str
    tape: RangeTape
    episode: Episode
    snapshot: Response
    cohort: str
    reclaim_by_mask: bool
    review_stratum: str
    response_status: str


def _json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _read_exact(path: Path, start: int, end: int) -> bytes:
    if start < 0 or end <= start:
        raise ValueError("Invalid byte window")
    before = path.stat()
    with path.open("rb") as stream:
        stream.seek(start)
        first = stream.read(end - start)
        stream.seek(start)
        second = stream.read(end - start)
    after = path.stat()
    if (len(first) != end - start or first != second
            or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
        raise ValueError("Bounded source bytes changed during the read")
    return first


def _decode_window(raw: bytes, week: str) -> tuple[np.ndarray, dict]:
    start = utc(week)
    end = start + timedelta(days=5)
    rows = []
    for line in raw.splitlines():
        if not line:
            continue
        fields = line.split(b",")
        if len(fields) != 5:
            raise ValueError("Unexpected paired tick row")
        at = utc(fields[0].decode("ascii"))
        stamp = (at - EPOCH) // MILLISECOND
        ask, bid = price(fields[1]), price(fields[2])
        rows.append((stamp, bid, ask))
    ticks = np.asarray(rows, dtype=np.int64)
    if ticks.ndim != 2 or ticks.shape[1] != 3 or not len(ticks):
        raise ValueError("Empty paired quote window")
    clocks = ticks[:, 0]
    start_ms = (start - EPOCH) // MILLISECOND
    end_ms = (end - EPOCH) // MILLISECOND
    if (clocks[0] < start_ms or clocks[-1] >= end_ms
            or np.any(np.diff(clocks) <= 0)
            or np.any(ticks[:, 1] <= 0)
            or np.any(ticks[:, 2] < ticks[:, 1])):
        raise ValueError("Window failed UTC order or paired price checks")
    receipt = {
        "week": week,
        "byte_length": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "quotes": int(len(ticks)),
        "first_utc": timestamp(int(clocks[0])).isoformat(),
        "last_utc": timestamp(int(clocks[-1])).isoformat(),
        "strictly_increasing_utc": True,
        "uncrossed_bid_ask": True,
    }
    return ticks, receipt


def _quote_receipt(data: Path, pair: str) -> tuple[Path, dict]:
    name = f"{pair}_Ticks_2013.01.01_2025.12.31.csv"
    path = (data / "raw/jforex-ticks" / name).resolve()
    raw_receipt = data / "_custody/raw-exports.receipt.jsonl"
    rows = [json.loads(line) for line in raw_receipt.read_text(encoding="utf-8-sig").splitlines()
            if name in line]
    exact = [row for row in rows if row.get("status") == "verified_copy"
             and Path(row["destination"]).resolve() == path]
    if len(exact) != 1:
        raise ValueError(f"Expected one verified-copy custody receipt for {pair}")
    return path, exact[0]


def _source_bound(data: Path, pair: str) -> SourceBound:
    path, custody = _quote_receipt(data, pair)
    prior = data / "derived/shopster/retest-pilot-20261123" / pair / "masked-roster.json"
    prior_raw = prior.read_bytes()
    prior_roster = json.loads(prior_raw)
    manifest_path = data / "derived/shopster/shopster-paired-m1-development-20261122" / f"manifest-{pair}.json"
    manifest = json.loads(manifest_path.read_bytes())
    source_manifest = manifest["source"]

    current = path.stat()
    if (current.st_size != custody["bytes"]
            or current.st_size != source_manifest["file_size_bytes"]
            or current.st_mtime_ns != source_manifest["mtime_ns"]):
        raise ValueError(f"{pair} source metadata differs from its verified receipts")
    copy_hash = custody["sha256"].lower()
    if (custody["status"] != "verified_copy"
            or prior_roster.get("migration_sha256", "").lower() != copy_hash
            or prior_roster.get("development_prefix_sha256", "").lower()
            != source_manifest["prefix_sha256"].lower()
            or source_manifest["utc_cutoff_exclusive"] != "2023-01-01T00:00:00+00:00"):
        raise ValueError(f"{pair} quote-clock chain does not bind the current copied source")
    anchors = [row for row in prior_roster.get("windows", []) if row.get("week") == ANCHOR_WEEK]
    if len(anchors) != 1:
        raise ValueError(f"{pair} lacks one exact {ANCHOR_WEEK} byte-window anchor")
    anchor = anchors[0]
    if (anchor["byte_start"] <= 0 or anchor["byte_end_exclusive"] <= anchor["byte_start"]
            or anchor["byte_end_exclusive"] > source_manifest["byte_end_exclusive"]):
        raise ValueError(f"{pair} 2020 anchor falls outside its verified development prefix")
    return SourceBound(
        path, pair, copy_hash, current.st_size, current.st_mtime_ns,
        source_manifest["prefix_sha256"].lower(), source_manifest["byte_end_exclusive"],
        sha256(prior_raw).hexdigest(), anchor,
    )


def _verify_anchor(bound: SourceBound) -> tuple[np.ndarray, dict]:
    raw = _read_exact(bound.path, bound.anchor["byte_start"], bound.anchor["byte_end_exclusive"])
    if sha256(raw).hexdigest() != bound.anchor["sha256"].lower():
        raise ValueError(f"{bound.pair} verified 2020 anchor bytes changed")
    ticks, receipt = _decode_window(raw, ANCHOR_WEEK)
    if (receipt["quotes"] != bound.anchor["quotes"]
            or receipt["first_utc"] != bound.anchor["first_utc"]
            or receipt["last_utc"] != bound.anchor["last_utc"]):
        raise ValueError(f"{bound.pair} 2020 anchor clock differs from its sealed receipt")
    receipt["byte_start"] = bound.anchor["byte_start"]
    receipt["byte_end_exclusive"] = bound.anchor["byte_end_exclusive"]
    return ticks, receipt


def _seek_before_anchor(stream, start: int, end: int, target: bytes, ceiling: int) -> tuple[int, int]:
    """Find a timestamp row while proving every probe stays below the 2020 anchor."""
    max_read_end = start
    while end - start > 65_536:
        middle = (start + end) // 2
        stream.seek(middle - 1)
        stream.readline()
        max_read_end = max(max_read_end, stream.tell())
        if stream.tell() > ceiling:
            raise ValueError("Row-boundary probe crossed the 2020 anchor")
        row_start = stream.tell()
        if row_start >= ceiling:
            raise ValueError("Binary-search probe reached the 2020 anchor row")
        row = stream.readline()
        max_read_end = max(max_read_end, stream.tell())
        if stream.tell() > ceiling:
            raise ValueError("Binary-search probe crossed the 2020 anchor")
        if not row:
            raise ValueError("Unexpected end while searching the verified older prefix")
        if row[:23] < target:
            start = stream.tell()
        else:
            end = row_start
    stream.seek(start)
    while stream.tell() < end:
        row_start = stream.tell()
        row = stream.readline()
        row_end = stream.tell()
        max_read_end = max(max_read_end, row_end)
        if row_end > ceiling:
            raise ValueError("Final row probe crossed the 2020 anchor")
        if not row:
            break
        if row[:23] >= target:
            return row_start, max_read_end
    return end, max_read_end


def _fresh_window(bound: SourceBound, week: str) -> tuple[np.ndarray, dict]:
    start = utc(week)
    end = start + timedelta(days=5)
    anchor_start = utc(ANCHOR_WEEK)
    if end > anchor_start:
        raise ValueError("Fresh windows must end before the verified 2020 anchor")
    before = bound.path.stat()
    with bound.path.open("rb") as stream:
        if stream.readline().rstrip(b"\r\n") != HEADER:
            raise ValueError("Unexpected paired tick header")
        first_row = stream.tell()
        lower, lower_max = _seek_before_anchor(
            stream, first_row, bound.anchor["byte_start"], _clock_key(start), bound.anchor["byte_start"]
        )
        upper, upper_max = _seek_before_anchor(
            stream, lower, bound.anchor["byte_start"], _clock_key(end), bound.anchor["byte_start"]
        )
        if upper <= lower:
            raise ValueError(f"No source rows in fresh week {week}")
        raw_first = _read_stream_range(stream, lower, upper)
        raw_second = _read_stream_range(stream, lower, upper)
    after = bound.path.stat()
    if (raw_first != raw_second
            or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
            or (after.st_size, after.st_mtime_ns) != (bound.file_size, bound.mtime_ns)):
        raise ValueError("Fresh source slice changed while the bounded read was open")
    ticks, receipt = _decode_window(raw_first, week)
    max_read_end = max(lower_max, upper_max, upper)
    if max_read_end > bound.anchor["byte_start"]:
        raise ValueError("Fresh-week search read beyond the 2020 anchor")
    receipt.update({
        "byte_start": lower,
        "byte_end_exclusive": upper,
        "search_max_read_end_exclusive": max_read_end,
        "search_ceiling_exclusive": bound.anchor["byte_start"],
    })
    return ticks, receipt


def _read_stream_range(stream, start: int, end: int) -> bytes:
    stream.seek(start)
    return stream.read(end - start)


def _first_c(tape: RangeTape, episode: Episode) -> int:
    after_b = min(episode.b_known, tape.bars[episode.b_bar].quote + 1)
    return after_b + int(np.argmin(episode.side * tape.ticks[after_b:episode.b_known + 1, 1]))


def _c_at(tape: RangeTape, episode: Episode, through: int) -> int:
    bids = tape.ticks[:, 1]
    c = _first_c(tape, episode)
    adverse = episode.side * int(bids[c])
    previous = episode.side * int(bids[episode.b_known])
    for quote in range(episode.b_known + 1, min(through, episode.end - 1) + 1):
        current = episode.side * int(bids[quote])
        if current < adverse or (current == adverse and previous > adverse):
            c, adverse = quote, current
        previous = current
    return c


def _reclaimed_after_c(tape: RangeTape, episode: Episode, c: int, through: int) -> bool:
    side, a, bids = episode.side, episode.a, tape.ticks[:, 1]
    return any(side * (int(bids[index]) - a) > 0 for index in range(c + 1, through + 1))


def _mask_case(tape: RangeTape, episode: Episode, week: str, first_ms: int,
               source_offset: int) -> MaskedCase | None:
    control = case_for(tape, episode, week, first_ms)
    if control is not None:
        mask_quote, c_quote = control.snapshot.quote, control.snapshot.c
        response_status = "PRICE_RESPONSE_SNAPSHOT"
    else:
        allowed = [quote for quote in range(episode.b_known + 1, episode.end)
                   if _allowed(tape, quote, first_ms) is not None]
        if not allowed:
            return None
        mask_quote = allowed[-1]
        c_quote = _c_at(tape, episode, mask_quote)
        response_status = "NO_FAVORABLE_RESPONSE_BY_WATCH_END"

    session = _allowed(tape, mask_quote, first_ms)
    if session is None:
        return None
    c_price = int(tape.ticks[c_quote, 1])
    side = episode.side
    span = side * (episode.b - episode.a)
    if span <= 0 or 5 * (side * episode.b - side * c_price) < 2 * span:
        return None
    cohort = SWEEP if side * (c_price - episode.a) < 0 else ORDINARY
    reclaimed = cohort == SWEEP and _reclaimed_after_c(tape, episode, c_quote, mask_quote)
    review_stratum = "sweep_reclaim" if cohort == SWEEP and reclaimed else (
        "sweep_unreclaimed" if cohort == SWEEP else ORDINARY
    )
    entry = int(tape.ticks[mask_quote, 2] if side == 1 else tape.ticks[mask_quote, 1])
    snapshot = Response(mask_quote, c_quote, in_band(side, entry, episode.a, episode.b))
    a_quote = source_offset + tape.bars[episode.a_bar].quote
    b_quote = source_offset + tape.bars[episode.b_bar].quote
    identity = f"{tape.detector.pair}/{week}/{session}/{side}/{a_quote}/{b_quote}/{episode.a_bar}/{episode.b_bar}"
    return MaskedCase("", tape.detector.pair, week, session, identity, tape, episode,
                      snapshot, cohort, reclaimed, review_stratum, response_status)


def _rank(case: MaskedCase) -> str:
    return sha256(("shopster-c-prearm-fresh-roster-v1/" + case.identity).encode()).hexdigest()


def _select_two(pool: list[MaskedCase]) -> list[MaskedCase]:
    """Keep one no-response case when available, then fill by fixed identity rank."""
    ranked = sorted(pool, key=_rank)
    no_response = [row for row in ranked
                   if row.response_status == "NO_FAVORABLE_RESPONSE_BY_WATCH_END"]
    selected = no_response[:1]
    selected_ids = {row.identity for row in selected}
    for row in ranked:
        if row.identity not in selected_ids:
            selected.append(row)
            selected_ids.add(row.identity)
        if len(selected) == SAMPLE_PER_STRATUM:
            break
    return selected


def _case_record(case: MaskedCase) -> dict:
    tape, episode, snapshot = case.tape, case.episode, case.snapshot
    at = lambda quote: timestamp(int(tape.ticks[quote, 0])).isoformat(timespec="milliseconds")
    c_price = int(tape.ticks[snapshot.c, 1])
    return {
        "case": case.case_id,
        "identity": case.identity,
        "pair": case.pair,
        "week": case.week,
        "session": case.session,
        "side": episode.side,
        "a": episode.a / UNIT,
        "b": episode.b / UNIT,
        "c": c_price / UNIT,
        "a_bar_utc": at(tape.bars[episode.a_bar].quote),
        "b_bar_utc": at(tape.bars[episode.b_bar].quote),
        "c_utc": at(snapshot.c),
        "mask_utc": at(snapshot.quote),
        "review_stratum": case.review_stratum,
        "reclaim_by_mask_clock": case.reclaim_by_mask,
        "common_mask_has_entry_band_quote": snapshot.in_entry_band,
        "response_status": case.response_status,
    }


def fresh_cases(data: Path, pair: str, weeks: tuple[str, ...] = FRESH_WINDOWS):
    bound = _source_bound(data, pair)
    _, anchor_receipt = _verify_anchor(bound)
    selected_candidates = []
    all_candidates = []
    receipts = [anchor_receipt]
    for week in weeks:
        ticks, receipt = _fresh_window(bound, week)
        receipts.append(receipt)
        first_ms = (utc(week) + timedelta(days=1) - EPOCH) // MILLISECOND
        splits = [0, *np.flatnonzero(np.diff(ticks[:, 0]) > GAP_MS) + 1, len(ticks)]
        for start, end in zip(splits, splits[1:]):
            if end - start < WARMUP:
                continue
            tape = build_tape(pair, ticks[start:end], int(start))
            seen = set()
            for episode in episodes(tape, first_ms):
                parent = episode.side, episode.a_bar
                if parent in seen:
                    continue
                case = _mask_case(tape, episode, week, first_ms, int(start))
                if case is None:
                    continue
                seen.add(parent)
                all_candidates.append(case)
                if case.review_stratum in (ORDINARY, "sweep_reclaim"):
                    selected_candidates.append(case)
        print(f"{pair} {week}: {len(ticks):,} verified pre-anchor quotes", flush=True)

    groups = defaultdict(list)
    for case in selected_candidates:
        group = (case.week, case.session, case.episode.side, case.review_stratum)
        groups[group].append(case)
    chosen, missing = [], []
    for week in weeks:
        for session in ("London", "New York"):
            for side in (-1, 1):
                for stratum in (ORDINARY, "sweep_reclaim"):
                    group = (week, session, side, stratum)
                    pool = groups[group]
                    if len(pool) < SAMPLE_PER_STRATUM:
                        missing.append({"week": week, "session": session, "side": side,
                                        "stratum": stratum, "available": len(pool),
                                        "required": SAMPLE_PER_STRATUM})
                        continue
                    chosen.extend(_select_two(pool))
    chosen = sorted(chosen, key=_rank)
    chosen = [MaskedCase(f"C{index:02}", row.pair, row.week, row.session, row.identity,
                         row.tape, row.episode, row.snapshot, row.cohort, row.reclaim_by_mask,
                         row.review_stratum, row.response_status)
              for index, row in enumerate(chosen, 1)]
    module_dir = Path(__file__).parent
    module_names = (
        "shopster_tick_entry.py", "shopster_c_prearm_entry.py", "shopster_tick_pilot.py", "shopster_retest_pilot.py",
        "shopster_retest_scores.py", "shopster_pilot_ticks.py", "shopster_pilot_charts.py",
        "shopster_c_prearm_pilot.py", "shopster.py",
    )
    module_hashes = {name: _digest(module_dir / name) for name in module_names}
    proof = {
        "pair": pair,
        "source_path": str(bound.path),
        "source_copy_sha256_from_custody": bound.copy_sha256,
        "source_file_size_bytes": bound.file_size,
        "source_mtime_ns": bound.mtime_ns,
        "development_prefix_sha256_from_manifest": bound.prefix_sha256,
        "development_prefix_end_exclusive": bound.prefix_end,
        "prior_quote_clock_roster_sha256": bound.quote_proof_sha256,
        "anchor_week": ANCHOR_WEEK,
        "anchor": anchor_receipt,
        "fresh_windows": receipts[1:],
        "safe_search_ceiling_exclusive": bound.anchor["byte_start"],
        "fresh_week_search_reads_only_before_anchor": all(
            row["search_max_read_end_exclusive"] <= bound.anchor["byte_start"] for row in receipts[1:]
        ),
        "source_module_sha256": module_hashes,
    }
    return chosen, all_candidates, missing, proof


def mask(data: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    pair_summaries = {}
    for pair in PAIRS:
        cases, full, missing, proof = fresh_cases(data, pair)
        folder = out / pair
        folder.mkdir()
        _json(folder / "quote-clock-proof.json", proof)
        _json(folder / "full-roster.json", {
            "pair": pair,
            "windows": list(FRESH_WINDOWS),
            "full_case_count": len(full),
            "cases": [_case_record(row) for row in sorted(full, key=_rank)],
        })
        roster_ok = not missing and len(cases) == 48
        case_order = {row.case_id: row.identity for row in cases}
        roster = {
            "pair": pair,
            "status": "MASKED_48_CASE_BALANCED_ROSTER" if roster_ok else "HOLD_INSUFFICIENT_FRESH_WEEK_BALANCE",
            "fresh_windows": list(FRESH_WINDOWS),
            "case_count": len(cases),
            "required_case_count": 48,
            "cases_per_stratum": SAMPLE_PER_STRATUM,
            "balanced_strata": [ORDINARY, "sweep_reclaim"],
            "full_roster_case_count": len(full),
            "held_unreclaimed_sweep_count": sum(row.review_stratum == "sweep_unreclaimed" for row in full),
            "late_or_no_response_count": sum(row.response_status == "NO_FAVORABLE_RESPONSE_BY_WATCH_END" for row in cases),
            "full_roster_late_or_no_response_count": sum(
                row.response_status == "NO_FAVORABLE_RESPONSE_BY_WATCH_END" for row in full
            ),
            "missing_support": missing,
            "quote_clock_proof_sha256": _digest(folder / "quote-clock-proof.json"),
            "case_order": case_order,
        }
        _json(folder / "masked-roster.json", roster)
        _json(folder / "label-template.json", dict.fromkeys(case_order, ""))
        charts = folder / "masked"
        charts.mkdir()
        for case in cases:
            draw(charts / f"{case.case_id}.png", case.case_id, case)
        if cases:
            contact_sheets(charts, [case.case_id for case in cases])
        _review_page(folder, cases, missing, len(full))
        pair_summaries[pair] = {
            "status": roster["status"], "cases": len(cases), "full_roster": len(full),
            "held_unreclaimed_sweeps": roster["held_unreclaimed_sweep_count"],
            "late_or_no_response": roster["late_or_no_response_count"],
            "full_roster_late_or_no_response": roster["full_roster_late_or_no_response_count"],
            "missing_support": missing,
        }
    _json(out / "packet-status.json", {
        "status": "MASKED_FRESH_ROSTER_READY" if all(row["status"] == "MASKED_48_CASE_BALANCED_ROSTER"
                                                       for row in pair_summaries.values())
        else "HOLD_INSUFFICIENT_FRESH_WEEK_BALANCE",
        "pairs": pair_summaries,
        "outcomes_scored": False,
        "models_fitted": False,
        "source_bodies_2022_or_later_read": False,
    })


def _canonical_sha(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(raw).hexdigest()


def freeze_review(out: Path) -> None:
    """Freeze source, rules, and identities before handing off chart-only images."""
    if not out.is_dir():
        raise FileNotFoundError(out)
    freeze_path = out / "FREEZE.json"
    reviewer = out / "reviewer-charts"
    if freeze_path.exists() or reviewer.exists():
        raise FileExistsError("The review package is already frozen")
    reviewer.mkdir()

    review_map = []
    pair_receipts, roster_hashes, template_hashes, no_response = {}, {}, {}, {}
    module_hashes = None
    next_id = 1
    for pair in PAIRS:
        folder = out / pair
        roster_path = folder / "masked-roster.json"
        proof_path = folder / "quote-clock-proof.json"
        full_path = folder / "full-roster.json"
        template_path = folder / "label-template.json"
        roster = json.loads(roster_path.read_bytes())
        proof = json.loads(proof_path.read_bytes())
        full = json.loads(full_path.read_bytes())["cases"]
        template = json.loads(template_path.read_bytes())
        if (roster["status"] != "MASKED_48_CASE_BALANCED_ROSTER"
                or roster["case_count"] != 48 or len(roster["case_order"]) != 48
                or set(template) != set(roster["case_order"])
                or set(template.values()) != {""}):
            raise ValueError(f"{pair} is not an untouched blank-label 48-case roster")
        if (not proof["fresh_week_search_reads_only_before_anchor"]
                or any(row["search_max_read_end_exclusive"] > proof["safe_search_ceiling_exclusive"]
                       for row in proof["fresh_windows"])):
            raise ValueError(f"{pair} fresh quote search crossed its verified anchor")
        current_modules = {
            name: _digest(Path(__file__).parent / name)
            for name in proof["source_module_sha256"]
        }
        if current_modules != proof["source_module_sha256"]:
            raise ValueError(f"{pair} rule sources changed after the masked roster was created")
        if module_hashes is None:
            module_hashes = current_modules
        elif module_hashes != current_modules:
            raise ValueError("Pair packets bind different rule sources")

        selected = set(roster["case_order"].values())
        full_by_identity = {row["identity"]: row for row in full}
        if not selected <= set(full_by_identity):
            raise ValueError(f"{pair} selected identity is missing from its common C roster")
        selected_rows = [full_by_identity[identity] for identity in selected]
        counts = Counter((row["week"], row["session"], row["side"], row["review_stratum"])
                         for row in selected_rows)
        expected = {(week, session, side, stratum): SAMPLE_PER_STRATUM
                    for week in FRESH_WINDOWS for session in ("London", "New York")
                    for side in (-1, 1) for stratum in (ORDINARY, "sweep_reclaim")}
        if dict(counts) != expected:
            raise ValueError(f"{pair} selected sample is not balanced by its frozen strata")
        no_response[pair] = sum(
            row["response_status"] == "NO_FAVORABLE_RESPONSE_BY_WATCH_END" for row in selected_rows
        )
        if no_response[pair] != 1:
            raise ValueError(f"{pair} does not include its predeclared one no-response C case")

        for local_id in sorted(roster["case_order"]):
            source_chart = folder / "masked" / f"{local_id}.png"
            reviewer_id = f"Review-{next_id:03}"
            target = reviewer / f"{reviewer_id}.png"
            shutil.copyfile(source_chart, target)
            source_hash = _digest(source_chart)
            if _digest(target) != source_hash:
                raise ValueError("Chart-only copy differs from its frozen masked image")
            review_map.append({"review_id": reviewer_id, "pair": pair, "case": local_id,
                               "identity": roster["case_order"][local_id], "sha256": source_hash})
            next_id += 1

        pair_receipts[pair] = {
            "quote_clock_proof_sha256": _digest(proof_path),
            "masked_roster_sha256": _digest(roster_path),
            "full_roster_sha256": _digest(full_path),
            "blank_label_template_sha256": _digest(template_path),
            "selected_cases": len(selected_rows),
        }
        roster_hashes[pair] = roster["case_order"]
        template_hashes[pair] = _digest(template_path)

    index = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Masked chart review</title><style>
:root{color-scheme:dark;background:#0b111b;color:#edf4ff;font:16px/1.5 system-ui}
main{max-width:1200px;margin:auto;padding:20px}img{display:block;width:100%;height:auto;margin:18px 0;border:1px solid #344358;border-radius:5px}
</style><main><h1>Masked chart review</h1>
""" + "\n".join(
        f'<img src="Review-{index:03}.png" alt="Masked setup {index:03}">'
        for index in range(1, next_id)
    ) + "\n</main></html>\n"
    with (reviewer / "index.html").open("x", encoding="utf-8") as stream:
        stream.write(index)

    rules = {
        "pairs": list(PAIRS),
        "fresh_windows": list(FRESH_WINDOWS),
        "sample": {"cases_per_pair": 48, "per_week_session_side_stratum": SAMPLE_PER_STRATUM,
                   "balanced_strata": [ORDINARY, "sweep_reclaim"],
                   "unreclaimed_sweeps": "remain in the full roster as held cases"},
        "no_response_coverage": "include one no-favorable-response C case per pair when available, then fill by fixed identity rank",
        "selection_rank_domain": "shopster-c-prearm-fresh-roster-v1/",
        "mask_clock": "unchanged first observed response snapshot; absent response uses last allowed in-session watch quote",
        "c_prearm": {
            "incoming": "signed adverse trough and observed B recovery required",
            "c_macd": "signed provisional C MACD greater than incoming; sign unrestricted",
            "decision_entry_side": {"long": "Ask", "short": "Bid"},
            "decision_and_execution_band": "inclusive 61-100 percent",
            "sweep": "strict observed signed-Bid reclaim of A required before intent",
            "confirmation": "no favorable price-step or provisional-turn requirement",
            "attempts": 1,
        },
        "execution": {"later_source_row_even_at_zero_ms": True,
                      "primary_latency_ms": 250, "sensitivity_latency_ms": [0, 1000]},
        "controls": ["strict", "earlier_macd"],
        "review": {"labels": "blank", "outcomes_scored": False, "models_fitted": False,
                   "reviewer_folder_contains_only_masked_charts_and_index": True},
        "source_scope": {"fresh_windows_before_verified_2020_anchor": True,
                         "2022_or_later_bodies_read": False},
    }
    selection = {"pairs": roster_hashes, "review_id_map": review_map}
    chart_files = sorted(path for path in reviewer.iterdir() if path.suffix.lower() == ".png")
    if len(chart_files) != 96 or any(path.suffix.lower() != ".png" for path in reviewer.iterdir()
                                     if path.name != "index.html"):
        raise ValueError("Reviewer folder is not a 96-chart-only handoff")
    freeze = {
        "status": "FROZEN_BEFORE_REVIEW",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "rules_sha256": _canonical_sha(rules),
        "rules": rules,
        "selection_sha256": _canonical_sha(selection),
        "selection_case_count": len(review_map),
        "no_response_case_count_by_pair": no_response,
        "pair_evidence": pair_receipts,
        "source_module_sha256": module_hashes,
        "blank_label_template_sha256": template_hashes,
        "reviewer_chart_folder": str(reviewer),
        "reviewer_chart_hashes": [{"file": path.name, "sha256": _digest(path)} for path in chart_files],
        "reviewer_index_sha256": _digest(reviewer / "index.html"),
        "reviewer_id_map_sha256": _canonical_sha(review_map),
    }
    _json(freeze_path, freeze)


def _review_page(folder: Path, cases: list[MaskedCase], missing: list[dict], full_count: int) -> None:
    sections = []
    for case in cases:
        row = _case_record(case)
        chart = f"masked/{case.case_id}.png"
        sections.append(
            f'<details><summary>{case.case_id} · {case.session} · '
            f'{"Long" if case.episode.side == 1 else "Short"} · {case.review_stratum} · '
            f'{case.response_status.replace("_", " ").lower()}</summary>'
            f'<p>{row["week"]} · mask {row["mask_utc"]} · A {row["a"]:.5f} · '
            f'B {row["b"]:.5f} · C {row["c"]:.5f}</p>'
            f'<a href="{chart}"><img src="{chart}" loading="lazy" alt="Masked setup {case.case_id}"></a>'
            '</details>'
        )
    status = "Balanced 48-case roster ready" if not missing and len(cases) == 48 else "HOLD: fresh-week stratum support is incomplete"
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{folder.name} C pre-arm masked review</title><style>
:root{{color-scheme:dark;background:#0b111b;color:#edf4ff;font:16px/1.55 system-ui}}
main{{max-width:1220px;margin:auto;padding:22px 25px 60px}}a{{color:#83c9ff}}
img{{width:100%;height:auto;border:1px solid #344358;border-radius:5px}}
details{{border-bottom:1px solid #344358;padding:.54em 0}}summary{{cursor:pointer}}
</style><main><h1>{folder.name} C pre-arm masked review</h1>
<p><strong>{status}.</strong> {len(cases)} selected from {full_count} C-bearing watches.</p>
<p>Charts stop at the common observed response clock, or the last in-session watch quote when no favorable response arrived. No policy markers, outcomes, future bars, or labels are shown.</p>
<p>Unreclaimed sweeps stay in full-roster.json as unactionable at the review mask clock. They are not reclassified by later quotes.</p>
{''.join(sections)}</main></html>"""
    with (folder / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(body)


def _original_ticks(path: Path, expected_sha256: str) -> tuple[np.ndarray, dict]:
    raw = path.read_bytes()
    actual = sha256(raw).hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError("Original GBP/USD tick fixture differs from its saved verification hash")
    rows = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    ticks = np.asarray([
        ((utc(row["Time (UTC)"]) - EPOCH) // MILLISECOND,
         price(row["Bid"].encode("ascii")), price(row["Ask"].encode("ascii")))
        for row in rows
    ], dtype=np.int64)
    if (ticks.ndim != 2 or ticks.shape[1] != 3 or not len(ticks)
            or np.any(np.diff(ticks[:, 0]) <= 0) or np.any(ticks[:, 2] < ticks[:, 1])):
        raise ValueError("Original GBP/USD tick fixture failed source-order checks")
    return ticks, {"path": str(path), "sha256": actual, "bytes": len(raw), "quotes": int(len(ticks)),
                   "first_utc": timestamp(int(ticks[0, 0])).isoformat(),
                   "last_utc": timestamp(int(ticks[-1, 0])).isoformat(),
                   "strictly_increasing_utc": True, "uncrossed_bid_ask": True}


def reconcile_originals(data: Path, out: Path) -> None:
    project = data.parent
    fixture = data / "derived/shopster/gbpusd-range-reconstruction-20100916"
    verification_path = fixture / "verification.json"
    verification = json.loads(verification_path.read_bytes())
    source = verification["sources"]["Ticks"]
    source_path = Path(source["path"])
    ticks, source_receipt = _original_ticks(source_path, source["sha256"])
    if (source_receipt["quotes"] != source["rows"]
            or source_receipt["first_utc"] != source["first"]
            or source_receipt["last_utc"] != source["last"]):
        raise ValueError("Original fixture quote clock differs from the saved annotated fixture")
    tape = build_tape("GBPUSD", ticks)
    first_ms = (utc("2010-09-16") - EPOCH) // MILLISECOND
    watches = [row for row in episodes(tape, first_ms)
               if row.side == 1 and row.a == 155820 and row.b == 156025]
    if not watches:
        raise ValueError("Could not bind the annotated A/B setup in the original GBP/USD fixture")
    ref = verification["last_in_band_decision"]
    target_a = utc(ref["a_utc"])
    target_b = utc(ref["b_utc"])
    episode = min(watches, key=lambda row: (
        abs((timestamp(int(tape.ticks[tape.bars[row.a_bar].quote, 0])) - target_a).total_seconds())
        + abs((timestamp(int(tape.ticks[tape.bars[row.b_bar].quote, 0])) - target_b).total_seconds())
    ))
    attempt, reason = c_prearm_intent(tape, episode, first_ms)
    def qtime(index):
        return timestamp(int(tape.ticks[index, 0])).isoformat(timespec="milliseconds")
    executions = {}
    for delay in (0, 250, 1000):
        quote = execute(ticks, episode, attempt, delay)
        executions[str(delay)] = {
            "status": quote.status,
            "quote_utc": None if quote.quote is None else timestamp(int(ticks[quote.quote, 0])).isoformat(timespec="milliseconds"),
            "long_entry_ask": None if quote.price is None else quote.price / UNIT,
            "bid": None if quote.bid is None else quote.bid / UNIT,
            "ask": None if quote.ask is None else quote.ask / UNIT,
        }
    c_time = None if attempt is None else qtime(attempt.c_quote)
    result = {
        "fixture": "GBPUSD original post #1 three-pip range chart, 2010-09-16 UTC",
        "source_verification_sha256": _digest(verification_path),
        "source": source_receipt,
        "annotated_levels": verification["screenshot_levels"],
        "tick_swings": verification["tick_swings"],
        "tick_retest_depth": verification["tick_retest_depth"],
        "prior_fixed_control_reference": {
            "engine_commit": verification["engine_commit"],
            "last_in_band_decision": ref,
            "first_price_response_confirmation": verification["first_price_response_confirmation"],
            "comparison_boundary": "Saved completed-range-bar control clock is preserved as recorded; the tick C pre-arm below is a separate mechanics observation, not a matched-arm result.",
        },
        "selected_parent": {
            "side": episode.side,
            "a": episode.a / UNIT,
            "b": episode.b / UNIT,
            "a_bar_close_utc": qtime(tape.bars[episode.a_bar].quote),
            "b_bar_close_utc": qtime(tape.bars[episode.b_bar].quote),
            "a_known_utc": qtime(episode.a_known),
            "b_known_utc": qtime(episode.b_known),
        },
        "c_prearm": {
            "status": reason,
            "decision_utc": None if attempt is None else qtime(attempt.quote),
            "decision_price": None if attempt is None else attempt.price / UNIT,
            "entry_side": "Ask",
            "c_utc": c_time,
            "c_bid": None if attempt is None else attempt.c_price / UNIT,
            "signed_c_macd": None if attempt is None else attempt.c_macd,
            "signed_incoming_macd": episode.incoming,
            "observed_b_recovery_macd": episode.recovered,
            "c_macd_greater_than_incoming": None if attempt is None else attempt.c_macd > episode.incoming,
            "execution_sensitivity": executions,
        },
        "other_annotated_fixtures": [
            {"fixture": "EURUSD post #210, 2011-09-05 5m chart", "status": "CONTEXT_ONLY_NO_PAIRED_TICK_CLOCK",
             "source_evidence": "saved minute Bid/Ask window; cannot reconstruct within-minute C or 250 ms quotes"},
            {"fixture": "USDCAD post #429, 2011-12-09 5m chart", "status": "CONTEXT_ONLY_NO_PAIRED_TICK_CLOCK",
             "source_evidence": "saved minute Bid/Ask window; two prior next-minute quotes were outside the entry band"},
            {"fixture": "USDCAD post #471, 2012-01-04/05 5m chart", "status": "CONTEXT_ONLY_NO_PAIRED_TICK_CLOCK",
             "source_evidence": "saved minute Bid/Ask window; no exact tick C/reclaim order"},
            {"fixture": "EURUSD post #564, 2012-01-19 three-pip chart", "status": "HELD_NO_TICK_SOURCE",
             "source_evidence": "retained paired tick archive starts in 2013"},
        ],
        "interpretation": "Single annotated mechanics reconciliation only; not a performance estimate or promotion evidence.",
    }
    out.mkdir(parents=True, exist_ok=True)
    _json(out / "original-fixture-reconciliation.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("mask", "reconcile-originals", "freeze-review"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "mask":
        mask(args.data, args.out)
    elif args.stage == "reconcile-originals":
        reconcile_originals(args.data, args.out)
    else:
        freeze_review(args.out)


if __name__ == "__main__":
    main()
