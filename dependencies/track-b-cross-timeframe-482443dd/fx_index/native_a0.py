"""Replay the normal-cost HMA and CROSS books against a common cash control."""

import argparse
from contextlib import ExitStack
from datetime import date
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import cfd_quotes, dynamic_sleeves as native, sleeve_replay as replay
from .bars import FRAME_MINUTES
from .book_comparison import BookScope, CashStatus, compare_cash_control
from .entry_clock import year_minute
from .native_clock_study import Market
from .replay_calendar import CalendarState, bind_availability
from .shopster_development import BEGIN, MINUTE_MS, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _digest
from .shopster_drive_minutes import _archive


FAMILIES = ("HMA", "CROSS")
COHORTS = ("all_hours", "london_or_new_york")
SCORE_START = date(2018, 1, 1)
FIRST, END = (native._epoch_minute(stamp) for stamp in (BEGIN, VALIDATION))
SCORE = year_minute(SCORE_START.year)
NONFILLS = (replay.Status.OPEN_BELOW_GUARD, replay.Status.OPEN_ABOVE_GUARD, replay.Status.LIMIT_EXPIRED)
UNKNOWN = (replay.Status.UNAVAILABLE_OPEN, replay.Status.LIMIT_POSSIBLE_ONLY, replay.Status.LIMIT_CENSORED,
           replay.Status.POSITION_CENSORED)


def _cash(events, costs):
    status = events["status"]
    closed = status == replay.Status.CLOSED
    closed_slot = ((status == replay.Status.UNAVAILABLE_OPEN) & (events["availability_state"] == CalendarState.CLOSED)
                   & (events["availability_evidence_index"] >= 0) & (events["known_at"] >= 0))
    nonfill = np.isin(status, NONFILLS) | closed_slot
    unresolved = np.isin(status, UNKNOWN) & ~closed_slot
    if not np.all(closed | nonfill | unresolved):
        raise ValueError("New replay status requires an explicit cash classification")
    evidence = events["known_at"] * MINUTE_MS
    evidence[events["known_at"] < 0] = -1
    filled = events["entry_minute"] >= 0
    if (np.any((closed | nonfill) & (events["known_at"] < 0))
            or np.any(filled & (events["entry_minute"] <= events["decision"]))
            or np.any(filled & (~np.isfinite(events["entry"]) | (events["entry"] <= 0)))
            or np.any(nonfill & filled)
            or np.any(closed & (~filled | ~np.isfinite(events["exit"]) | (events["exit"] <= 0)))
            or np.any(closed & (events["exit_decision"] <= events["entry_minute"]))
            or np.any(closed & (events["exit_minute"] <= events["exit_decision"]))
            or np.any(closed & (events["known_at"] != events["exit_minute"] + 1))
            or np.any(~closed & ((events["exit_minute"] >= 0) | np.isfinite(events["exit"])))):
        raise ValueError("Native order, fill, and available payoff clocks disagree")
    _, net, _ = native._pnl(events, costs)
    if np.any(np.isfinite(net) != closed):
        raise ValueError("Only closed rows may have a complete net payoff")
    opened = unresolved & filled
    net[nonfill] = 0.
    net[opened] = -(costs.fee_usd_per_side if costs else native.FX_FEE)
    evidence[opened] = (events["entry_minute"][opened] + 1) * MINUTE_MS
    has_clock = evidence >= 0
    if np.any(has_clock & ((evidence < events["decision"] * MINUTE_MS) | (evidence >= END * MINUTE_MS))):
        raise ValueError("Cash evidence is outside the original scope")
    disposition = np.full(len(events), CashStatus.UNRESOLVED, dtype=np.uint8)
    disposition[closed] = CashStatus.CLOSED
    disposition[nonfill] = CashStatus.NONFILL
    return disposition, net, evidence


def _compare(scope, clock, sides, sessions, events, cash):
    decision = events["decision"]
    event_rows = np.searchsorted(clock, decision)
    if (np.any(event_rows == len(clock)) or np.any(np.diff(event_rows) <= 0)
            or not np.array_equal(clock[event_rows], decision)
            or not np.array_equal(sides[event_rows], events["side"])):
        raise ValueError("An issued order does not bind to its signed opportunity")
    start = np.searchsorted(clock, SCORE)
    use_actual = event_rows >= start
    scored = events[use_actual]
    disposition, net, evidence = (column[use_actual] for column in cash)
    clock, sides, sessions = clock[start:], sides[start:], sessions[start:]
    result = compare_cash_control(scope, clock * MINUTE_MS, sides, event_rows[use_actual] - start,
                                  disposition, net, evidence)
    lower = result["challenger"]["payoff_lower"]
    if lower is None:
        result["payoff_check"] = "unbounded"
    else:
        result["payoff_check"] = "positive_lower_bound" if lower > 0 else "nonpositive_lower_bound"
    result["possible_entry_in_cohort"] = len(clock) if scope.cohort == COHORTS[0] else int(np.count_nonzero(sessions))
    counts = np.bincount(scored["status"], minlength=max(replay.Status) + 1)
    result["entry_paths_by_status"] = {value.name.lower(): int(counts[value]) for value in replay.Status}
    result["by_side"] = {}
    for name, side in (("long", 1), ("short", -1)):
        use = scored["side"] == side
        due = int(np.count_nonzero(sides == side))
        result["by_side"][name] = {
            "candidates": due, "attempts": int(use.sum()), "closed": int(np.count_nonzero(use & (disposition == CashStatus.CLOSED))),
            "unresolved": int(np.count_nonzero(use & (disposition == CashStatus.UNRESOLVED))),
            "known_cash": float(np.nansum(net[use])),
        }
    return result


def _run_book(market, signals, restrict_entries, hold_ambiguous, calendar_inputs):
    enter, leave, limits, guards = signals
    bars, minutes = market.bars, market.minutes
    last_available, states, evidence, gap_ends = calendar_inputs
    return replay.book_with_gap_recovery(minutes.clock, minutes.session, bars.first_trade, bars.decision,
                                         last_available, bars.session, market.quotes["base"],
                                         enter, leave, limits, guards, market.frame, FIRST, END,
                                         restrict_entries, market.family == "HMA", hold_ambiguous,
                                         states, evidence, gap_ends)


def _append(writers, stack, out, name, table):
    if name not in writers:
        writers[name] = stack.enter_context(pq.ParquetWriter(out / name, table.schema, compression="zstd"))
    writers[name].write_table(table)


def _tags(table, **values):
    for key, text in values.items():
        table = table.append_column(key, pa.repeat(pa.scalar(text), len(table)))
    return table


def _cash_basis(costs):
    unit = "modeled_usd" if costs else "usd_per_one_usd_intended_notional"
    capital = f"one_{costs.contract.symbol}_one_slot" if costs else "one_usd_intended_notional_one_slot"
    return unit, capital


def _source(data, saved, pair):
    _, roster, provenance = native.source_reference()
    manifest = (saved / "VERIFICATION.json").read_bytes()
    checks = json.loads(manifest)
    expected, = (item["sha256"] for item in checks["runs"] if item["run"] == f"{pair}/RUN.json")
    path = saved / pair / "RUN.json"
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError("The saved normal-cost control receipt differs from the verified source")
    market = Market(pair, _archive(data, pair), provenance, json.loads(blob), normal_cost_only=True)
    return market, roster, provenance, expected, sha256(manifest).hexdigest()


def run(data, saved, pair, out, frames, sleeves=None, *, calendar=None):
    if not frames or len(set(frames)) != len(frames) or not set(frames) <= set(FRAME_MINUTES):
        raise ValueError("Select distinct supported signal frames")
    market, roster, source, control_sha, verification_sha = _source(data, saved, pair)
    code = native._git_head()
    if sleeves is not None and not set(sleeves) <= {row[1] for row in roster}:
        raise ValueError("Unknown reference sleeve")
    if sleeves:
        roster = [row for row in roster if row[1] in sleeves]
    costs = market.execution["base"]
    unit, capital = _cash_basis(costs)
    instrument = market.binding.get("source_symbol", pair)
    coverage_start = native._epoch_minute(cfd_quotes.BEGIN if pair in cfd_quotes.PROXIES else BEGIN)
    raw_clock = None
    if calendar is not None and pair not in cfd_quotes.PROXIES:
        table = pq.read_table(market.archive, columns=["minute_ms"], use_threads=False, filters=[
            ("minute_ms", ">=", coverage_start * MINUTE_MS), ("minute_ms", "<", END * MINUTE_MS),
        ])
        raw_clock = table["minute_ms"].to_numpy() // MINUTE_MS
    coverage = bind_availability(instrument, market.binding["source_receipt_sha256"], market.minutes.clock,
                                 coverage_start, END, calendar, source_minutes=raw_clock)
    coverage_id = coverage.binding_sha256
    out.mkdir(parents=True, exist_ok=False)
    gap_inventory_sha256 = coverage.write_gaps(out / "availability-gaps.jsonl")
    with (out / "AVAILABILITY.json").open("x", encoding="utf-8") as stream:
        json.dump(coverage.receipt(), stream, indent=2, allow_nan=False)
        stream.write("\n")
    writers, compact, unsupported = {}, [], []
    with ExitStack() as stack, gzip.open(out / "books.jsonl.gz", "xt", encoding="utf-8") as books:
        for frame in frames:
            if FRAME_MINUTES[frame] is None and costs:
                unsupported.append({"frame": frame, "reason": "Daily CFD bars require a verified historical calendar"})
                continue
            for family in FAMILIES:
                family_roster = [row for row in roster if row[0] == family]
                if not family_roster:
                    continue
                market.for_frame(frame, family, family_roster, build_features=False)
                bars = market.bars
                if bars is None:
                    unsupported.append({"frame": frame, "family": family, "reason": "No fully observed bars"})
                    continue
                last_observation = np.searchsorted(market.minutes.clock, bars.decision - 1)
                if (np.any(last_observation >= len(market.minutes.clock))
                        or not np.array_equal(market.minutes.clock[last_observation], bars.decision - 1)):
                    raise ValueError("The signal close lacks its observed minute")
                calendar_inputs = coverage.replay_inputs(last_observation)
                openings = native._session_flags(bars.decision + 1, BEGIN, VALIDATION)
                entry_sessions = openings & bars.session
                for _, sleeve, a, b in family_roster:
                    signals = market.sleeve(a, b)
                    enter = signals[0]
                    use = (bars.decision >= FIRST) & (bars.decision < END) & (enter != 0)
                    clock, sides, sessions = bars.decision[use], enter[use], entry_sessions[use]
                    candidates = pa.table({"decision_minute": clock, "side": sides, "entry_session_bits": sessions})
                    _append(writers, stack, out, "opportunities.parquet", _tags(candidates, frame=frame, sleeve=sleeve))
                    for cohort in COHORTS:
                        scope = BookScope(family, pair, frame, sleeve, cohort, unit, capital, SCORE_START,
                                          VALIDATION.date(), END * MINUTE_MS, coverage_id)
                        restricted = cohort != COHORTS[0]
                        hours = "london_new_york" if restricted else "all"
                        cohort_signals = (np.where(entry_sessions != 0, enter, np.int8(0)), *signals[1:]) if restricted else signals
                        modes = ("conservative", "confirmed_only") if family == "HMA" else ("conservative",)
                        for mode in modes:
                            events, gaps = _run_book(market, cohort_signals, restricted, mode == "conservative", calendar_inputs)
                            cash = _cash(events, costs)
                            event_table = native._position_table(events, "base", "development", frame, sleeve, hours)
                            for label, values, mask in (
                                ("cash_disposition", cash[0], None),
                                ("known_cash", cash[1], np.isnan(cash[1])),
                                ("cash_evidence_ms", cash[2], cash[2] < 0),
                            ):
                                event_table = event_table.append_column(label, pa.array(values, mask=mask))
                            _append(writers, stack, out, "positions.parquet", _tags(event_table, occupancy=mode))
                            if len(gaps):
                                gap_table = pa.table({
                                    name: pa.array(gaps[name], mask=gaps[name] < 0 if
                                                   gaps[name].dtype.kind == "i" and name != "side" else None,
                                                   from_pandas=gaps[name].dtype.kind == "f")
                                    for name in gaps.dtype.names
                                })
                                _append(writers, stack, out, "gaps.parquet",
                                        _tags(gap_table, frame=frame, sleeve=sleeve, cohort=cohort, occupancy=mode))
                            result = _compare(scope, clock, sides, sessions, events, cash)
                            result.update(occupancy=mode, full_development_candidates=len(clock), family_lengths=[a, b])
                            books.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
                            compact.append({key: value for key, value in result.items() if key != "weeks"})
            print(f"{pair} {frame}: {len(compact)} normal-cost books through this frame", flush=True)

    if market.bind(pair, market.archive) != market.binding or native._git_head() != code:
        raise ValueError("The source or code generation changed during this run")
    if (_digest(saved / pair / "RUN.json") != control_sha
            or _digest(saved / "VERIFICATION.json") != verification_sha):
        raise ValueError("The saved normal-cost control changed during this run")
    seconds = MINUTE_MS // 1_000
    observed_minutes = np.diff(np.searchsorted(market.minutes.clock, [year_minute(y) for y in range(2013, 2023)]))
    receipt = {
        "market": pair, "head": code, "source_binding": market.binding, "reference_binding": source,
        "control_receipt_sha256": control_sha, "control_verification_sha256": verification_sha,
        "execution": costs.assumptions() if costs else
        {"source": "paired executable FX sides", "fee_rate_per_side": native.FX_FEE,
         "round_trip_fee_on_one_usd_intended_notional": "fee_rate_per_side * (1 + exit_price / entry_price)"},
        "source_coverage": {"binding_sha256": coverage_id,
                            "gap_inventory_sha256": gap_inventory_sha256,
                            "observed_minute_rows_by_utc_year": dict(zip(range(2013, 2022), observed_minutes.tolist(), strict=True)),
                            "minute_clock_seconds_per_unit": seconds},
        "development": [BEGIN.isoformat(), VALIDATION.isoformat()], "unsupported": unsupported, "books": compact,
        "cash_dispositions": {name.value: name.name.lower() for name in CashStatus},
        "files": {path.name: _digest(path) for path in sorted(out.iterdir())},
    }
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=SYMBOLS, required=True)
    for flag in ("data", "saved", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--frames", nargs="+", choices=tuple(FRAME_MINUTES),
                        default=tuple(f"{value}m" for value in SIGNAL_FRAMES))
    parser.add_argument("--sleeves", nargs="+")
    args = parser.parse_args()
    run(args.data, args.saved, args.pair, args.out, args.frames, args.sleeves)


if __name__ == "__main__":
    main()
