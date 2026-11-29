"""Replay the fixed NQ 1m price-response policy on supported development quotes."""

import argparse
from collections import Counter, defaultdict
from copy import copy
from datetime import datetime, timezone
import gzip
import json
from math import isclose
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import cfd_quotes
from .paired_archive import _tape
from .shopster import playbook
from .shopster_action_replay import cash, unsupported
from .shopster_action_states import roster
from .shopster_development import BEGIN, MINUTE, MINUTE_MS, VALIDATION, _clock, _digest, _ms, _write
from .shopster_drive_minutes import _archive, _history, _price_response
from .shopster_multiframe import SESSIONS, session_at
from .shopster_nq_geometry import MOMENTUM_FEATURES, PRICE_FEATURES, entry_geometry
from .shopster_nq_stop_proof import StopWitnessIndex
from .shopster_outcomes import _settings
from .shopster_tick_pilot import _json
from .shopster_timing_policies import _cancelled, _order_view, book
from .shopster_timing_replay import TimingReplay
from .shopster_timing_sample import _sources as timing_sources


SYMBOL = "NQ"
ENGINE = "shopster_nq_1m_development_v1"
SMOKE_START = datetime(2019, 5, 13, tzinfo=timezone.utc)
SMOKE_END = datetime(2019, 5, 18, tzinfo=timezone.utc)
BASE_FEATURES = (
    "age_minutes", "band_depth", "initial_stop_bps", "cost_over_risk", "pre_zero", "sweep", "side",
    *(f"session_{name}" for name in SESSIONS),
)


def source_files():
    files = ("shopster_nq_stop_proof.py", "shopster_nq_geometry.py", "shopster_nq_development.py")
    return {**timing_sources(), **{f"fx_index/{name}": _digest(Path(__file__).with_name(name)) for name in files}}


def scope(smoke):
    return (SMOKE_START, SMOKE_END) if smoke else (BEGIN, VALIDATION)


def load_quotes(archive, start, end):
    if not BEGIN <= start < end <= VALIDATION:
        raise ValueError("The research reader is limited to 2013–2021")
    cutoff = _ms(end)
    table = pq.read_table(
        archive, columns=list(cfd_quotes.COLUMNS), use_threads=False,
        filters=[("minute_ms", ">=", _ms(start)), ("minute_ms", "<", cutoff - MINUTE_MS)],
    )
    if not len(table) or any(array.null_count for array in table.columns):
        raise ValueError("Paired CFD inputs are missing")
    arrays = {name: table[name].to_numpy() for name in cfd_quotes.COLUMNS}
    clock = arrays["minute_ms"]
    if np.any(clock % MINUTE_MS) or np.any(np.diff(clock) <= 0) or int(clock[-1]) + MINUTE_MS >= cutoff:
        raise ValueError("A quote lies outside the supported development clock")
    return arrays


def tape_boundaries(arrays):
    """Split the observed grid at actual missing data without adding a session calendar."""
    clocks = arrays["minute_ms"]
    return np.r_[0, np.flatnonzero(np.diff(clocks) != MINUTE_MS) + 1, len(clocks)]


def observed_tapes(arrays, end, *, selected_starts=None):
    clocks = arrays["minute_ms"]
    edges = tape_boundaries(arrays)
    cutoff = _ms(end)
    for left, right in zip(edges, edges[1:]):
        if right - left < 21:
            continue
        start = int(clocks[left])
        if selected_starts is not None and start not in selected_starts:
            continue
        last = int(clocks[right - 1]) + MINUTE_MS
        missing = last if right < len(clocks) and last + MINUTE_MS < cutoff else None
        yield start, _tape(SYMBOL, [tuple(arrays[name][left:right] for name in cfd_quotes.COLUMNS)], missing, True)


def replay_engines(tape, settings):
    base = TimingReplay(tape, tape, settings["base"], tick=cfd_quotes.TICK)
    stress = copy(base)
    stress.execution = settings["stress"]
    return {"base": base, "stress": stress}


def response_rows(tape, engines, start):
    points, approaches = _history(tape)
    for parent in roster(engines["base"], tape, cfd_quotes.POINT, cfd_quotes.TICK, points, score_from=start):
        order = next((row for row in parent.rows if row.eligible and
                      _price_response(row.signal, points[row.signal.decision.ordinal - 1])), None)
        yield parent, order, points, approaches


def _stop_proof_index(arrays, settings):
    quotes = tuple(arrays[name] for name in ("minute_ms", "bid_open", "bid_high", "bid_low",
                                            "ask_open", "ask_high", "ask_low"))
    return {name: StopWitnessIndex(*quotes, execution.spread_points) for name, execution in settings.items()}


def extend_flat_proof(path, index, row):
    if path["order_decision"] is None or path["flat_at"] is not None:
        return path
    if path["net_r"] is not None or path["mature_at"] is not None:
        raise ValueError("Later protection proof applies only to unresolved orders")
    earliest = _ms(row.decision + MINUTE)
    witness = index.first_certain_touch(row.signal.side, row.signal.stop, start_ms=earliest)
    if witness is not None:
        if witness < earliest + MINUTE_MS:
            raise ValueError("A resting stop cannot confirm before the modeled opening")
        path["flat_at"] = _clock(witness)
        path["flat_reason"] = "ORIGINAL_RESTING_STOP_WITNESSED"
    return path


def _order_path(engine, parent, row, index):
    active = parent.activation
    signal = row.signal
    if signal.stop != active.signal.stop:
        raise ValueError("An entry tried to move the frozen protection")
    protection_mark = engine.protection_mark(active.signal.decision.bar, signal.side)
    if signal.side * (protection_mark - signal.stop) <= 0:
        return _cancelled(cash("SCENARIO_STOP_AT_ACTIVATION", active.decision))
    retirement = engine.protection(active, active.decision, row.decision)
    if retirement:
        if retirement.net is None:
            return _cancelled(unsupported("PARENT_PROTECTION_UNOBSERVED"))
        return _cancelled(cash("PARENT_PROTECTION_TOUCHED", retirement.matured))
    # Preserve the as-observed payout. Any later stop proof is availability evidence.
    path = _order_view(parent, row, engine.order(row), engine.execution)
    path["within_tape_flat_at"] = path["flat_at"]
    return extend_flat_proof(path, index, row)


def _baseline_features(parent, row, execution):
    signal = row.signal
    p0 = parent.activation.signal.decision.bar.bid.close
    session = session_at(row.decision)
    side = signal.side
    sweep = playbook._adverse(signal.retest, side) < playbook._adverse(signal.first, side)
    values = (
        (row.decision - parent.activation.decision) / MINUTE, signal.depth_at(signal.decision.bar.bid.close),
        1e4 * abs(p0 - signal.stop) / p0, execution.round_trip_usd * 2 / parent.risk,
        float(side * signal.decision.macd < 0), float(sweep), side, *(float(session == name) for name in SESSIONS),
    )
    return dict(zip(BASE_FEATURES, values, strict=True))


def _parent_record(segment, parent, order, points, approaches, engines, indices):
    row = {"parent": parent.key, "side": parent.activation.signal.side,
           "segment_ms": segment, "activation": parent.activation.decision,
           "initial_stop": parent.activation.signal.stop, "risk_usd": parent.risk,
           "a_known_at": parent.activation.a_available, "b_known_at": parent.activation.b_available,
           "decision": order.decision if order is not None else None}
    if order is not None:
        geometry = entry_geometry(parent, order, points, approaches)
        if set(geometry) != set((*PRICE_FEATURES, *MOMENTUM_FEATURES)):
            raise ValueError("Unexpected geometry inputs")
        row["features"] = {**_baseline_features(parent, order, engines["base"].execution), **geometry}
        row["paths"] = {key: _order_path(engine, parent, order, indices[key]) for key, engine in engines.items()}
    return row


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _coverage(arrays):
    clock = arrays["minute_ms"]
    diffs = np.diff(clock)
    edges = tape_boundaries(arrays)
    sizes = np.diff(edges)
    gaps = diffs[diffs > MINUTE_MS] // MINUTE_MS - 1
    return {
        "first_start": _clock(int(clock[0])).isoformat(), "last_known_at": _clock(int(clock[-1]) + MINUTE_MS).isoformat(),
        "observed_minutes": len(clock), "continuous_spans": len(sizes), "eligible_spans": int(np.count_nonzero(sizes >= 21)),
        "longest_span_minutes": int(sizes.max()), "minutes_in_short_spans": int(sizes[sizes < 21].sum()),
        "observed_discontinuities": len(gaps),
        "missing_minutes_between_observations": int(gaps.sum()),
        "largest_discontinuity_minutes": int(gaps.max()) if len(gaps) else 0,
    }


def _summary_years(ledger, risk, parents_by_year):
    years = defaultdict(Counter)
    for year, count in parents_by_year.items():
        years[year]["parents"] = count
    for parent, status, path in ledger:
        year = path["order_decision"][:4]
        entries = years[year]
        entries["intents"] += 1
        entries["disposition/" + status] += 1
        if status.startswith("BLOCKED") or status == "CONFLICT":
            continue
        entries["submitted"] += 1
        entries["opened"] += int(path["opened"])
        entries["flat_proved_unknown_payoff"] += int(path["net_r"] is None and path["flat_at"] is not None)
        entries["unresolved"] += int(path["net_r"] is None)
        if status == "CLOSED":
            q = risk[parent]
            net = path["net_r"] * q
            cash_flow = sum(lot["gross_usd"] - lot["fee_usd"] for lot in path["exits"]) - path["entry_fee_usd"]
            if sum(lot["units"] for lot in path["exits"]) != 2 or not isclose(net, cash_flow, abs_tol=1e-8):
                raise ValueError("The closed cash path does not reconcile")
            entries["closed"] += 1
            entries["net_r"] += path["net_r"]
            entries["net_usd"] += net
            entries["net_fill_to_stop_r"] += net / path["fill_to_stop_risk_usd"]
    return years


def run(data, out, *, smoke=False):
    start, end = scope(smoke)
    archive = _archive(data, SYMBOL)
    binding, sources = cfd_quotes.binding(SYMBOL, archive), source_files()
    quotes = load_quotes(archive, start, end)
    settings = _settings(SYMBOL, stress=True)
    indices = _stop_proof_index(quotes, settings)
    counters, parents_by_year = Counter(), Counter()
    out.mkdir(parents=True, exist_ok=False)
    parent_path = out / "parents.jsonl.gz"
    with gzip.open(parent_path, "wt", encoding="utf-8", compresslevel=3) as stream:
        last_month = None
        for segment, tape in observed_tapes(quotes, end):
            engines = replay_engines(tape, settings)
            month = _clock(segment).strftime("%Y-%m")
            if month != last_month and (month.endswith(("-01", "-04", "-07", "-10")) or last_month is None):
                print(f"NQ 1m {month}, {counters['parents']:,} setups, {counters['price_response']:,} response signals", flush=True)
            last_month = month
            for parent, order, points, approaches in response_rows(tape, engines, start):
                _write(stream, _parent_record(segment, parent, order, points, approaches, engines, indices))
                counters["parents"] += 1
                counters["price_response"] += int(order is not None)
                parents_by_year[str(parent.activation.decision.year)] += 1
    records = [row for row in read_rows(parent_path) if row["decision"] is not None]
    risk = {row["parent"]: row["risk_usd"] for row in records}
    if len(risk) != len(records):
        raise ValueError("Setup identity appears twice in the continuous replay")
    results = {}
    booked_path = out / "booked.jsonl.gz"
    with gzip.open(booked_path, "wt", encoding="utf-8", compresslevel=3) as ledger:
        for case in settings:
            choices = [(row["parent"], row["risk_usd"], row["paths"][case]) for row in records]
            summary, trades = book(choices)
            by_year = _summary_years(trades, risk, parents_by_year)
            by_parent = {row["parent"]: row for row in records}
            for key, status, path in trades:
                row = by_parent[key]
                _write(ledger, {"scenario": case, "parent": key, "segment_ms": row["segment_ms"],
                                "decision": row["decision"], "risk_usd": row["risk_usd"], "status": status, "path": path})
            strict_stop_paths = [(key, q, dict(path, flat_at=path.get("within_tape_flat_at", path["flat_at"])))
                                 for key, q, path in choices]
            gap_hold, _ = book(strict_stop_paths)
            results[case] = {"continuous": summary, "by_entry_year": by_year,
                             "no_later_flat_proof_sensitivity": gap_hold}
    if cfd_quotes.binding(SYMBOL, archive) != binding or source_files() != sources:
        raise ValueError("Source custody changed during the run")
    evidence = {
        "engine": ENGINE, "source_binding": binding, "source_files": sources, "smoke": smoke,
        "start_inclusive": start.isoformat(), "availability_cutoff_exclusive": end.isoformat(),
        "coverage": _coverage(quotes), "counts": counters, "reference": results,
        "cash_scope": "independent base/stress continuous books; unresolved payoff omitted from realized cash",
        "file_sha256": {path.name: _digest(path) for path in (parent_path, booked_path)},
    }
    _json(out / "DEVELOPMENT.json", evidence)
    print(f"Saved {counters['parents']:,} setups and {counters['price_response']:,} fixed response signals", flush=True)
    return evidence


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    run(args.data, args.out, smoke=args.smoke)


if __name__ == "__main__":
    main()
