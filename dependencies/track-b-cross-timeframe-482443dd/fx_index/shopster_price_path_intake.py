"""Join price-path research features to the sealed four-market response roster."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import cfd_quotes
from .shopster import playbook
from .shopster_development import BEGIN, MINUTE_MS, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _binding, _digest
from .shopster_drive_minutes import _archive
from .shopster_entry_compare import _code_head
from .shopster_geometry import candles, minute
from .shopster_market_development import source_files as baseline_sources
from .shopster_market_tapes import load_market_quotes
from .shopster_nq_development import read_rows, tape_boundaries
from .shopster_pooling_features import COHORT, SINK, _open_signals, baseline_cell, feature_sources
from .shopster_price_path import (EFFECTIVE_BARS, VR_BARS, ZONE_BARS, conditional_exit_time, effective_bars,
                                  retest_zone, variance_ratio, zone_count)
from .shopster_tick_pilot import _json


BASELINE = Path("derived/shopster/four-market-development-20261123")
POOL = Path("derived/shopster/pooling-comparison-20261123")
NUMERIC = ("vr_63_k5", "effective_bars_20", "retest_zone_closes_20")
REFERENCE = {
    "FEATURE_STUDY.md": "67fa5e465921a1477d1687844eb4410e55338a09a98092a9b42676ffc7db146a",
    "REFERENCE_CASES.json": "0ef3e5175258ff98cd8c25be60992e2d13fe52fe0fef54f105533d89c04e79f9",
    "NARROW_BARRIER_CASES.json": "02a03ae54edf59168c5dcbfeb365316a449ae2330f6039f1c164d14a655c205c",
}
SCHEMA = pa.schema([
    ("pair", pa.string()), ("frame", pa.int16()), ("parent", pa.string()), ("activation", pa.string()),
    ("decision", pa.string()), ("available", pa.string()), ("side", pa.int8()),
    ("setup_age_bars", pa.int16()), ("decision_depth", pa.float64()),
    ("vr_63_k5", pa.float64()), ("effective_bars_20", pa.float64()), ("retest_zone_closes_20", pa.int16()),
    *[(f"{name}_available", pa.bool_()) for name in NUMERIC],
    *[(f"{name}_status", pa.string()) for name in NUMERIC],
])


def verify_cases(root):
    if any(_digest(root / name) != pin for name, pin in REFERENCE.items()):
        raise ValueError("The comparative definitions or reference cases changed")
    general = json.loads((root / "REFERENCE_CASES.json").read_bytes())
    narrow = json.loads((root / "NARROW_BARRIER_CASES.json").read_bytes())
    evidence = []
    for kind, name in (("effective", "effective_bar_cases"), ("zone", "zone_occupation_cases"),
                       ("barrier", "conditional_exit_time_cases")):
        for case in general[name]:
            expect = case["expected"]
            if kind == "effective":
                value = effective_bars(case["closes"])
            elif kind == "zone":
                value = zone_count(case["closes"], case["lower"], case["upper"], case["visible_at_each_close"])
            else:
                value = conditional_exit_time(case["lower"], case["spot"], case["upper"], case["sd_per_sqrt_bar"],
                                              case["reference_horizon_bars"])
            if expect["state"] == "unavailable":
                assert value is None, case["case"]
            else:
                target = float(expect.get("value", expect.get("bars_divided_by_h")))
                np.testing.assert_allclose(value, target, rtol=2e-10, atol=0, err_msg=case["case"])
            evidence.append({"case": case["case"], "kind": kind, "value": value})
    for i, case in enumerate(narrow["cases"], 1):
        value = conditional_exit_time(*(case[k] for k in ("D", "S", "U", "sigma", "H")))
        expect = float(case["expected_normalized_from_binary64_operands"])
        assert value is not None and value > 0
        relative_error = abs(value - expect) / expect
        assert relative_error < 1e-12
        evidence.append({"case": f"narrow_{i}", "kind": "barrier", "value": value, "relative_error": relative_error})
    return {"reference_sha256": {**REFERENCE, **{name: _digest(root / name)
                                                for name in ("SHOPSTER_HANDOFF.md", "COMPARISON_REHEARSAL.json")}},
            "counts": dict(Counter(case["kind"] for case in evidence)), "checks": evidence}


def _window(grid, last, size):
    first = last - size + 1
    if (first < 0 or grid.block[first] != grid.block[last]
            or grid.starts[last] - grid.starts[first] != (size - 1) * grid.frame):
        return None
    return grid.close[first:last + 1]


def _clock_values(grid, slot):
    out = []
    for lookback, function in ((VR_BARS, variance_ratio), (EFFECTIVE_BARS, effective_bars)):
        path = _window(grid, slot, lookback + 1)
        if path is None:
            out.append((None, "insufficient_contiguous_history"))
            continue
        value = function(path)
        out.append((value, "observed" if value is not None else "degenerate_return_window"))
    return out


def _zone_value(grid, slot, active, a, b, side):
    bounds = retest_zone(a, b, side, playbook.MIN_ENTRY_DEPTH)
    if bounds is None:
        return None, "invalid_episode_zone"
    path = _window(grid, slot, ZONE_BARS)
    if path is None:
        return None, "insufficient_contiguous_history"
    first = slot - ZONE_BARS + 1
    known = grid.starts[first:slot + 1] + grid.frame >= active
    if not known.all():
        return None, "episode_not_yet_armed_on_all_bars"
    value = zone_count(path, np.full(ZONE_BARS, bounds[0]), np.full(ZONE_BARS, bounds[1]), known)
    return value, "observed" if value is not None else "invalid_episode_zone"


def _row(pair, grid, block_starts, parent, signal, existing):
    frame = grid.frame
    if (existing["pair"], existing["frame"], existing["activation"], existing["decision"], existing["available"]) != (
            pair, frame, parent["activation"], signal["decision"], signal["decision"]):
        raise ValueError("The new features must use the sealed decision and availability clocks")
    t, activation = minute(signal["decision"]), minute(parent["activation"])
    a_at, b_at = minute(parent["a_known_at"]), minute(parent["b_known_at"])
    d = grid.index(t - frame)
    a_slot, b_slot = (grid.index(minute(signal["pivots"][label]["time"])) for label in ("A", "B"))
    if not (
        0 <= a_slot < b_slot < d
        and grid.block[a_slot] == grid.block[b_slot] == grid.block[d]
        and int(block_starts[grid.block[d]]) == signal["segment_ms"]
        and grid.close[d] == signal["decision_bid"]
        and grid.starts[a_slot] + 4 * frame == a_at
        and grid.starts[b_slot] + 4 * frame == b_at
        and a_at <= b_at <= activation <= t
        and (t - activation) % frame == 0
    ):
        raise ValueError(f"Invalid observed Shopster parent clock {parent['parent']}")
    side = signal["side"]
    a = grid.low[a_slot] if side == 1 else grid.high[a_slot]
    b = grid.high[b_slot] if side == 1 else grid.low[b_slot]
    if (a, b) != tuple(signal["pivots"][label]["price"] for label in ("A", "B")):
        raise ValueError("Frozen A–B prices do not reproduce their underlying Bid candle")
    items = (*_clock_values(grid, d), _zone_value(grid, d, activation, a, b, side))
    out = {"pair": pair, "frame": frame, "parent": parent["parent"], "activation": parent["activation"],
           "decision": signal["decision"], "available": signal["decision"], "side": side,
           "setup_age_bars": (t - activation) // frame, "decision_depth": signal["decision_depth"]}
    for name, (value, status) in zip(NUMERIC, items, strict=True):
        out.update({name: value, f"{name}_available": value is not None, f"{name}_status": status})
    return out


def _inputs(data, pair, frame, pool_manifest, binding):
    cell, receipt, receipt_sha = baseline_cell(data / BASELINE, pair, frame)
    pool = data / POOL
    tag = f"features/{pair}/{frame}m/FEATURES.json"
    path = pool / tag
    if _digest(path) != pool_manifest["feature_manifest_hashes"][tag]:
        raise ValueError("The sealed feature manifest differs")
    old = json.loads(path.read_bytes())
    sealed_source = path.with_name(SINK)
    if (old["development_receipt_sha256"] != receipt_sha or old["source_binding"] != binding
            or old["source_files"] != feature_sources() or old["cohort"] != COHORT
            or receipt["source_binding"] != binding or receipt["source_files"] != baseline_sources()
            or _digest(sealed_source) != old["feature_sha256"]):
        raise ValueError("The sealed local data and features must bind the original archive")
    sealed = {row["parent"]: row for row in read_rows(sealed_source)}
    groups = _open_signals(cell, receipt)
    total = sum(map(len, groups.values()))
    if len(sealed) != total or total != old["counts"]["rows"]:
        raise ValueError("The sealed decision roster is incomplete")
    return groups, sealed, {"parent_sha256": receipt["file_sha256"]["parents.jsonl.gz"],
                           "signal_sha256": receipt["file_sha256"]["signals.jsonl.gz"],
                           "development_receipt_sha256": receipt_sha,
                           "baseline_features_sha256": old["feature_sha256"],
                           "baseline_manifest_sha256": pool_manifest["feature_manifest_hashes"][tag]}


def _coverage(rows):
    per_age = defaultdict(list)
    per_year = defaultdict(list)
    for row in rows:
        age = row["setup_age_bars"]
        per_age["0–4" if age < 5 else ("5–18" if age < 19 else "19+")].append(row)
        per_year[row["decision"][:4]].append(row)

    def counts(selected):
        return {"rows": len(selected), "status": {
            name: dict(Counter(row[f"{name}_status"] for row in selected)) for name in NUMERIC
        }, "all_three": sum(all(row[f"{key}_available"] for key in NUMERIC) for row in selected),
                "valid_zero_zone": sum(row["retest_zone_closes_20"] == 0 for row in selected)}

    return {"all": counts(rows), "by_setup_age": {age: counts(selected) for age, selected in per_age.items()},
            "by_year": {year: counts(selected) for year, selected in per_year.items()}}


def run(data, handoff, pair, out):
    head = _code_head()
    references = verify_cases(handoff)
    path = data / POOL / "INTEGRATION.json"
    pool = json.loads(path.read_bytes())
    pool_hash = _digest(path)
    archive = _archive(data, pair)
    bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
    binding = bind(pair, archive)
    quotes, quote_support = load_market_quotes(pair, archive, BEGIN, VALIDATION)
    boundaries = tape_boundaries(quotes)
    clocks = quotes["minute_ms"]
    source = SimpleNamespace(clock=clocks // MINUTE_MS, prices=quotes, boundaries=boundaries[1:])
    source_block_starts = clocks[boundaries[:-1]]
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for frame in SIGNAL_FRAMES:
        grid = candles(source, frame)
        groups, sealed, custody = _inputs(data, pair, frame, pool, binding)
        rows = [_row(pair, grid, source_block_starts, p, s, sealed.pop(p["parent"]))
                for segment in sorted(groups) for p, s in groups[segment]]
        if sealed or any(row["decision"] >= VALIDATION.isoformat() for row in rows):
            raise ValueError("An output escaped the matched development roster")
        target = out / f"{frame}m.parquet"
        with target.open("xb") as stream:
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), stream, compression="zstd")
        result[str(frame)] = {"source": custody, "feature_sha256": _digest(target), "coverage": _coverage(rows)}
        print(pair, frame, len(rows), "matched as-of decision rows", flush=True)
    if _code_head() != head or bind(pair, archive) != binding or _digest(path) != pool_hash:
        raise ValueError("Input custody or code changed during price-path extraction")
    _json(out / "RUN.json", {"head": head, "pair": pair, "cohort": COHORT, "price": "completed Bid close",
                            "window": [BEGIN.isoformat(), VALIDATION.isoformat()], "source_binding": binding,
                            "quote_support": quote_support, "pool_integration_sha256": pool_hash,
                            "references": references, "fields": NUMERIC, "frames": result,
                            "scope": "native opportunity sidecar; no label, trained model or performance claim"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--pair", choices=SYMBOLS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.handoff, args.pair, args.out)
