"""Independently replay the sealed GBPUSD rule from qualified paired openings."""

from datetime import date
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rebuild_calls import (
    BARS, CALLS_FILE, HERE, LANE, LAST, MODELS, REHEARSAL_FILE, SEED, START,
    digest, read_json, save_bytes, save_json, stamp, utc_minute,
)


MINUTE = 60000
SIDES = ("bid", "ask")
OHLC = ("open", "high", "low", "close")
GATE_KEYS = ("t", "u", "date_id")
BOUND_COLUMNS = ["minute_ms", "open_ms", *(side + "_" + kind for side in SIDES for kind in OHLC), "same_ms_price_conflict"]
FINANCIALS = [
    "mid_gross", "spread_cost", "base_gross", "base_fee", "base_net",
    "stress_gross", "stress_fee", "stress_net", "stress_total_increment",
]


def seal_members(seal):
    record = read_json(seal)
    entries = record["files"]
    for key, expected in entries.items():
        assert digest(seal.parent / key) == expected, (seal, key)
    return entries


def open_call_seals(implementation_seal, call_seal):
    implementation_seal = Path(implementation_seal).resolve()
    call_seal = Path(call_seal).resolve()
    assert implementation_seal.parent == call_seal.parent
    assert implementation_seal.parent.parent == HERE.parent
    implementation = seal_members(implementation_seal)
    call_files = seal_members(call_seal)
    assert any(Path(name) == implementation_seal for name in call_files)
    assert any(name.endswith(".py") for name in implementation)
    assert any(name.endswith(".md") for name in implementation)
    call_path = call_seal.parent / "PRE_OUTCOME_CALLS.parquet"
    assert any(Path(name) == call_path for name in call_files)
    design = HERE.parent / "DESIGN_LOCK.json"
    root_design = read_json(design)
    assert root_design["reserve_from"] == "2023-01-01"
    assert digest(HERE.parent / "PROTOCOL.md") == root_design["protocol_sha256"]
    for name, expected in root_design["sources"].items():
        assert digest(LANE / name) == expected
    for seal in [implementation_seal, call_seal]:
        state = read_json(seal)
        assert state["development_price_rows_opened"] == state["new_outcomes_scored"] == 0
    proof = {
        str(path): {"sha256": digest(path), "files": members}
        for path, members in [(implementation_seal, implementation), (call_seal, call_files)]
    }
    proof[str(design)] = {"sha256": digest(design), "protocol_sha256": root_design["protocol_sha256"]}
    return call_path, proof


def compare_calls(locked_calls, independent, prep, worker_seals):
    worker_names = {"candidate": "hold_clock", "price": "price", "seasonal": "seasonal"}
    columns = [*GATE_KEYS, "last_feature_source_minute", "entry_minute", "exit_minute", "exit_in_session", "common_forecast"]
    columns += [prefix + arm for arm in worker_names.values() for prefix in ["gate__", "direction__"]]
    claimed = pd.read_parquet(locked_calls, columns=columns)
    pd.testing.assert_frame_equal(claimed[list(GATE_KEYS)], independent[list(GATE_KEYS)], check_dtype=False)
    np.testing.assert_array_equal(claimed.common_forecast, independent.common)
    np.testing.assert_array_equal(claimed.exit_in_session, independent.in_session)
    for field, lag in [("last_feature_source_minute", -1), ("entry_minute", 1), ("exit_minute", 31)]:
        np.testing.assert_array_equal(claimed[field], independent.t + lag)
    cutoffs = read_json(locked_calls.parent / "CUTOFFS.json")["cutoffs"]
    for arm, worker_arm in worker_names.items():
        np.testing.assert_array_equal(claimed["gate__" + worker_arm], independent[arm + "_side"].ne(0))
        np.testing.assert_array_equal(claimed["direction__" + worker_arm], independent[arm + "_sign"])
        expected = prep["cutoffs"][arm]
        assert cutoffs[worker_arm]["eligible"] == 109180
        assert cutoffs[worker_arm]["selected"] == expected["rehearsal_active"]
        cutoff = cutoffs[worker_arm]["cutoff"]
        assert (cutoff["confidence"], cutoff["hash"], cutoff["t"]) == (expected["confidence"], expected["rank"], expected["t"])
        assert cutoffs[worker_arm]["threshold_confidence_ties_in_eligible_2017"] == expected["equal_confidence"]
    result = {
        "sealed_worker_call_table_sha256": digest(locked_calls),
        "independently_rebuilt_call_table_sha256": prep["independent_calls_sha256"],
        "rows_compared": len(claimed), "method_and_call_seals": worker_seals,
        "exact_matches": ["decision_time", "original_maturity", "NY17_calendar_date", "as_of_clock",
                          "entry_slot", "exit_slot", "in_session_mask", "combined_forecast_mask",
                          "frozen_cutoffs", "every_direction", "every_gate"],
        "forward_price_rows_opened": 0,
    }
    save_json(HERE / "PRE_QUOTE_PARITY.json", result)


def projection(groups):
    parquet = pq.ParquetFile(BARS)
    time_col = parquet.schema.names.index("minute_ms")
    reserve_ms = utc_minute(date(2022, 1, 1)) * MINUTE
    for group in groups:
        stats = parquet.metadata.row_group(group).column(time_col).statistics
        assert stats.max < reserve_ms
    table = parquet.read_row_groups(groups, columns=BOUND_COLUMNS, use_threads=False)
    assert all(column.null_count == 0 for column in table.columns)
    raw = {name: table[name].to_numpy() for name in BOUND_COLUMNS}
    ticks = raw["minute_ms"]
    assert ticks[-1] < reserve_ms and np.all(np.diff(ticks) > 0)
    assert np.all(ticks % MINUTE == 0)
    packed = sha256()
    for name, values in raw.items():
        canonical = values.astype(values.dtype.newbyteorder("<"), copy=False)
        packed.update(name.encode("ascii") + b"\x00")
        packed.update(canonical.tobytes(order="C"))
    return raw, packed.hexdigest()


def qualified_openings(raw):
    minutes = raw["minute_ms"]
    event = raw["open_ms"]
    valid = (event >= minutes) & (event < minutes + MINUTE) & ~raw["same_ms_price_conflict"]
    for side in SIDES:
        o, h, l, c = [raw[side + "_" + kind] for kind in OHLC]
        valid &= (l > 0) & (l <= o) & (l <= c) & (h >= o) & (h >= c) & np.isfinite(h)
    valid &= (raw["bid_open"] <= raw["ask_open"]) & (raw["bid_close"] <= raw["ask_close"])
    prices = np.concatenate([raw[side + "_open"][valid] for side in SIDES]) * 100000
    np.testing.assert_allclose(prices, np.rint(prices), rtol=0, atol=2e-7)
    return valid


def source(calls_readback):
    manifest = BARS.with_name("manifest-GBPUSD.json")
    pins = LANE / "multi_market_ew/SOURCES.json"
    metadata = read_json(manifest)["archive"]
    pin = read_json(pins)["archives"]["GBPUSD"]
    state = BARS.stat()
    assert state.st_size == metadata["size_bytes"]
    assert digest(manifest) == pin["manifest_sha256"]
    assert metadata["sha256"] == pin["sha256"]
    groups = calls_readback["bars_metadata_only"]["potential_development_groups_below_reserve"]
    raw, check = projection(groups)
    repeated, repeated_check = projection(groups)
    for field in BOUND_COLUMNS:
        np.testing.assert_array_equal(raw[field], repeated[field], err_msg=field)
    after = BARS.stat()
    assert check == repeated_check and (state.st_size, state.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    return raw, qualified_openings(raw), {
        "manifest_file": str(manifest), "manifest_sha256": digest(manifest),
        "inherited_archive_identity_sha256": pin["sha256"],
        "archive_size": state.st_size, "archive_mtime_ns_stable": state.st_mtime_ns,
        "row_groups_decoded": groups, "projected_columns": BOUND_COLUMNS,
        "row_count": len(raw["minute_ms"]), "first_decoded_minute_utc": stamp(raw["minute_ms"][0] // MINUTE),
        "last_decoded_minute_utc": stamp(raw["minute_ms"][-1] // MINUTE),
        "scoped_projection_sha256": check, "scoped_projection_exact_reads": 2,
        "whole_archive_body_hashed": False, "quote_decode_date_ceiling_utc": "2022-01-01",
        "owner_reserve_from": "2023-01-01", "out_of_scope_2022_onward_observations_decoded": 0,
    }


def exact_mark_table(calls, raw, valid):
    tabs = []
    source = pd.DataFrame({
        "slot_ms": raw["minute_ms"], "observed_ms": raw["open_ms"],
        "bid": raw["bid_open"], "ask": raw["ask_open"], "qualified": valid,
    }).set_index("slot_ms")
    for field, offset in [("entry", 1), ("exit", 31)]:
        slots = (calls.t + offset) * MINUTE
        quotes = source.reindex(slots)
        seen = quotes.observed_ms.notna().to_numpy()
        good = quotes.qualified.eq(True).to_numpy()
        held = slots.to_numpy() > raw["minute_ms"][-1]
        table = pd.DataFrame({
            field + "_slot": slots.to_numpy() // MINUTE,
            field + "_observed_ms": quotes.observed_ms.where(good).to_numpy(),
            field + "_bid": quotes.bid.where(good).to_numpy(),
            field + "_ask": quotes.ask.where(good).to_numpy(),
            field + "_state": np.select(
                [good, seen, held], ["QUOTE", "INVALID_PAIRED_MINUTE", "HELD_MIXED_GROUP"],
                default="ABSENT_MINUTE",
            ),
        }, index=calls.index)
        tabs.append(table)
    return pd.concat([calls, *tabs], axis=1)


def signed_payoff(side, entry_bid, entry_ask, exit_bid, exit_ask, extra):
    long = side == 1
    e = np.where(long, entry_ask + extra, entry_bid - extra)
    x = np.where(long, exit_bid - extra, exit_ask + extra)
    gross = 10000.0 * side * (x - e) / e
    fee = 10000 * 0.00005 * (e + x) / e
    return gross, fee, gross - fee


def mark_returns(marks, sides, extra):
    return signed_payoff(sides, marks.entry_bid, marks.entry_ask, marks.exit_bid, marks.exit_ask, extra)


def book(marks, arm):
    active = marks.loc[marks[arm + "_side"].ne(0)].copy()
    active["side"] = active[arm + "_side"]
    lock_until = -1
    active_day = None
    held_missing = False
    state = []
    for call in active[["t", "date_id", "close_minute", "exit_slot", "entry_state", "exit_state"]].itertuples(index=False):
        if active_day != call.date_id:
            assert call.t > lock_until
            active_day = call.date_id
            held_missing = False
        if call.t <= lock_until:
            state.append("BLOCKED_UNKNOWN_EXIT" if held_missing else "BLOCKED")
        elif call.entry_state != "QUOTE":
            state.append("UNKNOWN_ENTRY")
            lock_until = call.exit_slot
        elif call.exit_state != "QUOTE":
            state.append("UNKNOWN_EXIT")
            lock_until = call.close_minute - 1
            held_missing = True
        else:
            state.append("PRICED")
            lock_until = call.exit_slot
    active["status"] = state
    priced = active.status.eq("PRICED")
    for scenario, cost in [("base", 0.0), ("stress", 0.00001)]:
        returns = mark_returns(active, active.side, cost)
        for metric, values in zip(("gross", "fee", "net"), returns, strict=True):
            active[scenario + "_" + metric] = np.where(priced, values, np.nan)
    entry_executed = np.where(active.side.eq(1), active.entry_ask, active.entry_bid)
    paired_mid_movement = (active.exit_bid + active.exit_ask - active.entry_bid - active.entry_ask) / 2
    active["mid_gross"] = np.where(priced, 10000.0 * active.side * paired_mid_movement / entry_executed, np.nan)
    active["spread_cost"] = active.mid_gross - active.base_gross
    active["stress_total_increment"] = active.base_net - active.stress_net
    return active


def adverse_excursions(book_rows, raw, valid):
    priced = book_rows[book_rows.status.eq("PRICED")]
    minutes = raw["minute_ms"]
    offsets = np.searchsorted(minutes, priced.entry_slot.to_numpy() * MINUTE)
    excursions = {}
    for row, start in zip(priced.itertuples(), offsets, strict=True):
        end = start + 30
        if end >= len(minutes) or minutes[end] != row.exit_slot * MINUTE or not valid[start:end].all():
            continue
        if row.side == 1:
            worst = min(raw["bid_low"][start:end].min(), row.exit_bid)
            excursion = (row.entry_ask - worst) / row.entry_ask
        else:
            worst = max(raw["ask_high"][start:end].max(), row.exit_ask)
            excursion = (worst - row.entry_bid) / row.entry_bid
        excursions[row.Index] = max(0.0, 10000 * excursion)
    return pd.Series(excursions, dtype=np.float64)


def daily_rows(calls, book_rows, arm):
    out = calls[["date_id", "session", "year"]].drop_duplicates().set_index("date_id")
    statuses = pd.crosstab(book_rows.date_id, book_rows.status).reindex(out.index, fill_value=0)
    out["arm"] = arm
    for status in ["PRICED", "BLOCKED", "BLOCKED_UNKNOWN_EXIT", "UNKNOWN_ENTRY", "UNKNOWN_EXIT"]:
        out[status.lower()] = statuses.get(status, pd.Series(0, index=out.index))
    out["intentions"] = out[["priced", "blocked", "blocked_unknown_exit", "unknown_entry", "unknown_exit"]].sum(axis=1)
    out["attempted"] = out[["priced", "unknown_entry", "unknown_exit"]].sum(axis=1)
    known = book_rows.groupby("date_id")[FINANCIALS].sum().reindex(out.index, fill_value=0)
    return out.join(known)


def divide(total, count):
    return total / count if count else None


def book_summary(daily, trades):
    rows = []
    for arm, all_dates in daily.items():
        all_trades = trades.get(arm)
        for period, frame in [("all", all_dates), *all_dates.groupby("year")]:
            row = {"period": str(period), "arm": arm, "scheduled_sessions": len(frame)}
            counts = ["intentions", "attempted", "priced", "blocked", "blocked_unknown_exit", "unknown_entry", "unknown_exit"]
            row.update({key: int(frame[key].sum()) for key in counts})
            row["zero_attempt_sessions"] = int(frame.attempted.eq(0).sum())
            numbers = frame[FINANCIALS].sum()
            for metric in FINANCIALS:
                row["known_" + metric] = float(numbers[metric])
                row["known_" + metric + "_per_session"] = float(numbers[metric]) / len(frame)
            for scenario in ["base", "stress"]:
                key = scenario + "_net"
                values = all_trades.loc[all_trades.date_id.isin(frame.index), key].dropna() if all_trades is not None else pd.Series(dtype=float)
                cumulative = np.r_[0.0, frame[key].cumsum().to_numpy()]
                row.update({
                    "known_" + key + "_per_trade": divide(float(numbers[key]), row["priced"]),
                    scenario + "_drawdown_known_bp": float(np.max(np.maximum.accumulate(cumulative) - cumulative)),
                    scenario + "_winning_trades": int(values.gt(0).sum()),
                    scenario + "_losing_trades": int(values.lt(0).sum()),
                    scenario + "_average_winner_bps": divide(float(values[values.gt(0)].sum()), int(values.gt(0).sum())),
                    scenario + "_average_loser_bps": divide(float(values[values.lt(0)].sum()), int(values.lt(0).sum())),
                })
            mae = all_trades.loc[all_trades.date_id.isin(frame.index), "mae_bps"].dropna() if all_trades is not None else pd.Series(dtype=float)
            row.update(mae_priced_path_count=len(mae), mean_path_mae_bps=divide(float(mae.sum()), len(mae)))
            rows.append(row)
    return pd.DataFrame(rows)


def same_clock_summary(marks, dates):
    rows = []
    intents = marks.loc[marks.candidate_side.ne(0)].copy()
    observed = intents.entry_state.eq("QUOTE") & intents.exit_state.eq("QUOTE")
    for control in ["price", "seasonal"]:
        reference = intents[control + "_sign"]
        same = intents.candidate_side.eq(reference)
        unknown = ~observed & ~same
        for scenario, addition in [("base", 0.0), ("stress", 0.00001)]:
            _, _, proposed = mark_returns(intents, intents.candidate_side, addition)
            _, _, other = mark_returns(intents, reference, addition)
            other = np.where(reference.eq(0), 0.0, other)
            delta = np.where(same, 0.0, proposed - other)
            for period, span in [("all", dates), *dates.groupby("year")]:
                use = intents.date_id.isin(span.index)
                known = use & ~unknown
                marked = use & observed
                d = float(delta[known].sum())
                rows.append({
                    "period": str(period), "scenario": scenario, "control": control, "scheduled_sessions": len(span),
                    "candidate_intentions": int(use.sum()), "both_marks_observed": int(marked.sum()),
                    "same_side": int((use & same).sum()), "different_side": int((use & ~same).sum()),
                    "same_gate": int((use & intents[control + "_side"].ne(0)).sum()),
                    "neutral_control": int((use & reference.eq(0)).sum()),
                    "same_side_unpriced_zero": int((use & same & ~observed).sum()),
                    "unmatched_unpriced": int((use & unknown).sum()), "known_total_difference_bp": d,
                    "known_difference_per_scheduled_session_bp": d / len(span),
                    "known_difference_per_jointly_observed_clock_bp": divide(d, int(marked.sum())),
                })
    return pd.DataFrame(rows)


def trade_unknowns(book_rows):
    unknown = book_rows.loc[book_rows.status.isin(["UNKNOWN_ENTRY", "UNKNOWN_EXIT"])]
    return {
        key: set(zip(frame.t.astype(int), frame.side.astype(int), strict=True))
        for key, frame in unknown.groupby("date_id")
    }


def paired_results(daily, trades):
    index = daily["candidate"].index
    anchor = (START - date(1970, 1, 1)).days
    block_count = (date(2021, 12, 31) - START).days // 28 + 1
    blocks = (index.to_numpy() - anchor) // 28
    unknowns = {arm: trade_unknowns(trades[arm]) for arm in MODELS}
    unknowns["cash"] = {}
    out, series, vectors = [], [], []
    for arm in ["cash", "price", "seasonal"]:
        base = daily["candidate"].base_net - daily[arm].base_net
        stressed = daily["candidate"].stress_net - daily[arm].stress_net
        shared, candidate_only, control_only = [], [], []
        for session in index:
            candidate = unknowns["candidate"].get(session, set())
            control = unknowns[arm].get(session, set())
            shared.append(len(candidate & control))
            candidate_only.append(len(candidate - control))
            control_only.append(len(control - candidate))
        paired = pd.DataFrame({
            "candidate_minus": arm, "known_base_difference_bp": base,
            "known_stress_difference_bp": stressed, "same_signed_unknowns_cancelled": shared,
            "candidate_only_unknowns": candidate_only, "control_only_unknowns": control_only,
        }, index=index)
        paired["complete"] = paired.candidate_only_unknowns.add(paired.control_only_unknowns).eq(0)
        complete = paired.complete.to_numpy()
        n = int(complete.sum())
        average = float(stressed[complete].mean())
        buckets = blocks[complete]
        residual = stressed[complete].to_numpy() - average
        occupied = len(np.unique(buckets))
        influence = np.bincount(buckets, weights=residual, minlength=block_count) / n
        influence *= np.sqrt(occupied / (occupied - 1))
        vectors.append(influence)
        series.append(paired)
        out.append({
            "candidate_minus": arm, "scheduled_sessions": len(index), "paired_complete_sessions": n,
            "paired_incomplete_sessions": len(index) - n, "occupied_blocks": occupied,
            "canceled_signed_unknowns": sum(shared), "candidate_only_unknowns": sum(candidate_only),
            "control_only_unknowns": sum(control_only), "known_base_bp_per_scheduled_session": float(base.mean()),
            "known_stress_bp_per_scheduled_session": float(stressed.mean()),
            "paired_complete_base_bp_per_session": float(base[complete].mean()),
            "paired_complete_stress_bp_per_session": average,
            "unknown_per_instruction_tipping_magnitude_bp": divide(
                abs(float(stressed.sum())), sum(candidate_only) + sum(control_only),
            ),
            "unknown_adjustment_to_zero_known_total": "favorable" if stressed.sum() < 0 else "adverse",
            "unmatched_flow_identification": "unbounded" if not complete.all() else "complete",
        })
    influences = np.stack(vectors)
    standard_error = np.linalg.norm(influences, axis=1)
    standardized = np.divide(influences, standard_error[:, None], out=np.zeros_like(influences), where=standard_error[:, None] > 0)
    random = np.random.default_rng(SEED)
    maxima = []
    for _ in range(16):
        multipliers = random.choice([-1.0, 1.0], size=(512, block_count))
        maxima.extend(np.abs(multipliers @ standardized.T).max(axis=1))
    critical = float(np.quantile(maxima, 0.95, method="higher"))
    for row, se in zip(out, standard_error, strict=True):
        point = row["paired_complete_stress_bp_per_session"]
        row.update(se=float(se), simultaneous_critical=critical, lower=float(point - critical * se), upper=float(point + critical * se))
    return pd.DataFrame(out), pd.concat(series), {
        "seed": SEED, "replicates": 8192, "block_calendar_days": 28, "allocated_blocks": block_count,
        "calendar_anchor": START.isoformat(), "calendar_end": "2021-12-31", "simultaneous_critical": critical,
    }


def save_csv(name, frame):
    save_bytes(HERE / name, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def illustrative_openings(trades):
    key = ["t", "session", "side", "status", "entry_slot", "entry_observed_ms", "entry_bid", "entry_ask", "entry_state",
           "exit_slot", "exit_observed_ms", "exit_bid", "exit_ask", "exit_state", *FINANCIALS]
    examples = []
    for arm, active in trades.items():
        found = active[active.status.isin(["PRICED", "UNKNOWN_ENTRY", "UNKNOWN_EXIT"])]
        first = found.drop_duplicates(["status", "side", "entry_state", "exit_state"]).loc[:, key].copy()
        first["arm"] = arm
        for field in ["t", "entry_slot", "exit_slot"]:
            first[field + "_utc"] = [stamp(t) for t in first[field]]
        examples.append(first)
    return pd.concat(examples, ignore_index=True)


def main():
    assert len(sys.argv) in (3, 4), "Supply worker implementation and call seal paths with optional --calls-only"
    locked_calls, worker_seals = open_call_seals(*sys.argv[1:3])
    prep = read_json(HERE / REHEARSAL_FILE)
    assert digest(HERE / CALLS_FILE) == prep["independent_calls_sha256"]
    assert digest(HERE / "rebuild_calls.py") == prep["verification_code_sha256"]
    original = pd.read_parquet(HERE / CALLS_FILE)
    compare_calls(locked_calls, original, prep, worker_seals)
    if len(sys.argv) == 4:
        assert sys.argv[3] == "--calls-only"
        print("Sealed call and cutoff parity on", len(original), "rows")
        return
    calls = original.loc[original.year.ge(2018)]
    assert calls.session.max() == LAST.isoformat()
    raw, quotes, custody = source(prep)
    select = calls[[arm + "_side" for arm in MODELS]].ne(0).any(axis=1)
    marks = exact_mark_table(calls.loc[select], raw, quotes)
    trades = {arm: book(marks, arm) for arm in MODELS}
    for orders in trades.values():
        orders["mae_bps"] = adverse_excursions(orders, raw, quotes)
    daily = {arm: daily_rows(calls, orders, arm) for arm, orders in trades.items()}
    cash = daily["candidate"].copy()
    cash["arm"] = "cash"
    cash.loc[:, "priced":] = 0
    daily["cash"] = cash
    scorecard = book_summary(daily, trades)
    same = same_clock_summary(marks, daily["candidate"])
    bands, by_day, resampling = paired_results(daily, trades)
    save_csv("BOOK_CHECK.csv", scorecard)
    save_csv("SAME_CLOCK_CHECK.csv", same)
    save_csv("PAIRED_BAND_CHECK.csv", bands)
    save_csv("DAILY_CHECK.csv", pd.concat(daily.values()).reset_index())
    save_csv("PAIRED_DAILY_CHECK.csv", by_day.reset_index())
    save_csv("SOURCE_OPENING_CHECK.csv", illustrative_openings(trades))
    seal_record = read_json(locked_calls.parent / "CALL_LOCK.json")
    result = {
        "worker_pre_quote_seals": worker_seals,
        "worker_call_sealed_utc": seal_record.get("utc", seal_record.get("sealed_utc")),
        "worker_payoff_data_used": False, "source": custody, "resampling": resampling,
        "verification_repair": "The first independent run stopped on 10,000 times an int8 sign. The bps multiplier was changed to floating point before any economic result files were written. Frozen method, calls, source inputs and worker outputs did not change.",
        "reference_calls_sha256": prep["independent_calls_sha256"],
        "forward_sessions": int(calls.session.nunique()), "forward_scheduled_clocks": len(calls),
        "selected_distinct_source_clock_pairs": len(marks),
        "base_fee_per_side": 0.00005, "stress_increment_per_side": 0.00001,
        "pre_quote_parity_sha256": digest(HERE / "PRE_QUOTE_PARITY.json"),
        "joint_gate_positive_lower_bounds": bool(bands.lower.gt(0).all()),
        "unmatched_flow_identified": bool(bands.unmatched_flow_identification.eq("complete").all()),
        "reserve_observations_decoded": 0,
        "files": {path.name: digest(path) for path in sorted(HERE.iterdir()) if path.suffix in (".md", ".py", ".csv")},
    }
    save_json(HERE / "ECONOMY_READBACK.json", result)
    print(scorecard.loc[scorecard.period.eq("all"), ["arm", "attempted", "priced", "unknown_entry", "unknown_exit",
                                                   "known_base_net_per_session", "known_stress_net_per_session"]].to_string(index=False))
    print(bands.to_string(index=False))
    print(same[(same.period == "all") & (same.scenario == "stress")].to_string(index=False))


if __name__ == "__main__":
    main()
