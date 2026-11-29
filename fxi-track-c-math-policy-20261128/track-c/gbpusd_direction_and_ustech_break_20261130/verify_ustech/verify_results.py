"""Verify the locked USTech comparison against an independent source-to-book rebuild."""

from datetime import datetime
import json

import numpy as np
import pandas as pd

from book_audit import (
    CONTRASTS, UNKNOWN_LIMITS, calculate_contrasts, capacity_changes, construct_books, daily_books, estimate,
    state_counts, summarize,
)
from independent_gate import reconstruction
from raw_replay import verify_original
from source_readback import (
    HERE, ORIGINAL, RUN, digest, epoch_minute, pin, read_json, source_pins, write_json, write_once,
)

WORKER = RUN / "ustech"
TOLERANCE = 5e-12


def check_lock(name):
    path = WORKER / name
    lock = read_json(path)
    for filename, expected in lock["files"].items():
        assert (WORKER / filename).parent == WORKER
        pin(WORKER / filename, expected)
    return lock, pin(path, digest(path))


def without_outcome_inputs():
    method, method_sha = check_lock("METHOD_LOCK.json")
    decisions, decision_sha = check_lock("DECISION_LOCK.json")
    assert decisions["files"]["METHOD_LOCK.json"] == method_sha
    for record in (method, decisions):
        assert record["development_payoff_bodies_opened"] == record["reserved_years_opened"] == 0
    assert datetime.fromisoformat(method["created_utc"]) <= datetime.fromisoformat(decisions["created_utc"])
    assert decisions["scheduled_sessions"] == 975 and decisions["watch_records"] == 4148
    return method_sha, decision_sha


def check_calls(watches, cutoffs):
    selection = watches.decision.ge(epoch_minute("2017-07-08")) & watches.decision.lt(epoch_minute("2017-12-17"))
    columns = ["pid", "date_id", "year", "decision", "side", "time_third", "tie_hash",
               "common", "score_admits", "ordinary_admits", "score", "simple_score", "volatility30"]
    translate = {"third": "time_third", "tie_rank": "tie_hash", "common_break": "common", "score": "score_admits",
                 "ordinary": "ordinary_admits", "additive": "score", "simple": "simple_score"}
    expected_counts = {}
    for name, keep in [("EARLIER", selection), ("DEVELOPMENT", watches.year.ge(2018))]:
        claim = pd.read_parquet(WORKER / f"{name}_WATCH_GATES.parquet", use_threads=False)
        assert not claim.cash.any() and claim.full_break.all()
        target = watches.loc[keep, columns].sort_values("pid").reset_index(drop=True)
        claim = claim.rename(columns=translate)[columns].sort_values("pid").reset_index(drop=True)
        discrete = columns[:-3]
        pd.testing.assert_frame_equal(claim[discrete], target[discrete], check_dtype=False, check_exact=True)
        np.testing.assert_allclose(claim[columns[-3:]], target[columns[-3:]], atol=1e-14, rtol=0, equal_nan=True)
        expected_counts[name] = len(target)
    earlier = read_json(WORKER / "EARLIER_CALIBRATION.json")["rules"]
    for cutoff in cutoffs:
        peer = earlier[str(cutoff["time_third"])]
        assert peer["source"] == "same_third" and peer["mode"] == "inclusive_tuple"
        assert peer["tie_rank"] == int(cutoff["tie_hash_cutoff"]) and peer["pid"] == cutoff["pid_cutoff"]
        assert abs(peer["simple"] - cutoff["simple_score_cutoff"]) < 1e-14
        assert peer["earlier_supported_watches"] == cutoff["common_selection_watches"]
        assert peer["earlier_score_flags"] == cutoff["match_budget"]
    return expected_counts


def check_historical(rows):
    path = ORIGINAL / "ECONOMICS.csv"
    archive = read_json(ORIGINAL / "DELIVERY.json")["files"]
    archive_sha = pin(path, archive[path.name])
    historical = pd.read_csv(path, dtype={"period": str}).query(
        "market == 'USTech' and frame == 5 and policy == 'break' and accounting == 'one_position' and side == 'both'"
    ).set_index("period")
    counts = {
        "scheduled_sessions": "sessions", "watches": "parents", "issued": "instructions", "priced": "priced_fills",
        "known_nonfills": "known_nonfills", "unresolved": "unresolved",
    }
    metrics = {
        "known_net_per_session": "known_net_bps_per_session", "known_stress_per_session": "known_stress_bps_per_session",
        "net_per_priced": "net_bps_per_priced",
    }
    max_error = 0.
    for row in (item for item in rows if item["book"] == "full_break"):
        actual = historical.loc[str(row["year"])]
        for left, right in counts.items():
            assert row[left] == actual[right], (left, row["year"])
        for left, right in metrics.items():
            max_error = max(max_error, abs(row[left] - actual[right]))
    assert max_error <= TOLERANCE
    return {"aggregate_archive_sha256": archive_sha, "maximum_original_aggregate_error_bps": max_error}


def same_optional(first, second):
    if first is None or pd.isna(first):
        return pd.isna(second)
    return abs(first - second) <= TOLERANCE


def compare_books(books, days, summaries, capacity):
    claim = pd.read_parquet(WORKER / "BOOK_WATCH_AUDIT.parquet", use_threads=False)
    claimed_days = pd.read_csv(WORKER / "DAILY_BOOKS.csv")
    counts = ["issued", "priced"]
    for name, book in books.items():
        ref = claim.loc[claim.book.eq(name)].sort_values("pid").reset_index(drop=True)
        book = book.sort_values("pid").reset_index(drop=True)
        pd.testing.assert_frame_equal(
            book[["pid", "date_id", "decision", "side"]], ref[["pid", "date_id", "decision", "side"]],
            check_exact=True, check_dtype=False,
        )
        matches = {
            "gated_in": book.admitted, "issued": book.issued, "priced": book.state.eq("priced"),
            "capacity_blocked": book.state.eq("capacity_blocked"), "known_nonfill": book.state.eq("nonfill"),
            "unknown": book.state.isin(["entry_unresolved", "exit_unresolved"]),
        }
        for field, mask in matches.items():
            np.testing.assert_array_equal(ref[field], mask, err_msg=f"{name} {field}")
        for field in ("status", "reason", "entry_i", "release_i", "gross", "net", "stress", "entry_px", "exit_px"):
            np.testing.assert_allclose(ref[field], book[field].where(book.issued), atol=TOLERANCE, rtol=0,
                                       equal_nan=True, err_msg=f"{name} {field}")
        day = days[name].assign(unknown=lambda x: x.missing_entry + x.missing_exit).set_index("date_id")
        archived_day = claimed_days.loc[claimed_days.book.eq(name)].set_index("date_id")
        compare = [*counts, "unknown", "gross", "net", "stress"]
        assert day.index.equals(archived_day.index)
        np.testing.assert_allclose(day[compare], archived_day[compare], rtol=0, atol=TOLERANCE)

    table = pd.read_csv(WORKER / "TRADE_SUMMARY.csv", dtype={"period": str}).set_index(["book", "period", "cost"])
    assert len(table) == 2 * len(summaries) and table.index.is_unique
    for row in summaries:
        for cost, field in [("normal", "net"), ("stress", "stress")]:
            compare = {
                "scheduled_sessions": "scheduled_sessions", "original_watches": "watches",
                "gated_in": "gate_admitted", "issued": "issued", "capacity_blocked": "capacity_blocked",
                "priced": "priced", "known_nonfill": "known_nonfills", "unresolved": "unresolved",
                "unresolved_entry": "unresolved_entry", "unresolved_exit": "unresolved_exit",
                "sessions_with_no_instruction": "sessions_without_issued",
                "sessions_with_unresolved_instruction": "sessions_with_unresolved",
                "priced_wins": f"{field}_wins", "priced_losses": f"{field}_losses", "priced_flat": f"{field}_flats",
                "average_winner_bps": f"{field}_mean_winner", "average_loser_bps": f"{field}_mean_loser",
                "profit_factor_priced": f"{field}_profit_factor",
                "known_bps_per_scheduled_session": f"known_{field}_per_session",
                "expectancy_bps_per_priced_trade": f"{field}_per_priced",
                "median_completed_trade_minutes": "median_priced_holding_minutes",
                "priced_stop_gap": "priced_reason_2", "priced_stop_next_open": "priced_reason_3",
                "priced_session_flatten": "priced_reason_4",
            }
            entry = table.loc[row["book"], str(row["year"]), cost]
            for archived, independent in compare.items():
                assert same_optional(row[independent], entry[archived]), (row["book"], row["year"], cost, archived)
    capacity_table = pd.read_csv(WORKER / "CAPACITY.csv").query("period == 'all'").set_index(["book", "control"])
    for item in capacity:
        row = capacity_table.loc[item["alternative"], item["baseline"]]
        mapping = {
            "issued_by_both": "shared_issued", "issued_only_by_book": "alternative_only_issued",
            "issued_only_by_control": "baseline_only_issued",
            "book_freed_capacity_instructions": "alternative_issued_after_baseline_capacity_block",
            "book_freed_capacity_priced_trades": "alternative_priced_after_baseline_capacity_block",
        }
        for worker, independent in mapping.items():
            assert row[worker] == item[independent], (item, worker)
    return {"book_watch_rows": len(claim), "session_book_rows": len(claimed_days), "trade_summary_rows": len(table),
            "capacity_comparisons": len(capacity)}


def compare_contrasts(rows, intervals, coefficients, days):
    claim = pd.read_csv(WORKER / "CONTRASTS.csv").set_index(["cost", "control", "denominator"])
    yearly = pd.read_csv(WORKER / "YEARLY_CONTRASTS.csv").set_index(["cost", "control", "denominator", "year"])
    assert claim.index.is_unique and len(claim) == len(rows)
    assert yearly.index.is_unique and len(yearly) == len(rows) * 4
    mapped_cost = {"net": "normal", "stress": "stress"}
    mapped_unit = {"session": "session", "priced": "priced_trade"}
    unknown = pd.read_csv(WORKER / "UNRESOLVED_COEFFICIENTS.csv").set_index(["cost", "control", "denominator", "pid"])
    assert len(unknown) == len(coefficients) and unknown.index.is_unique
    for entry in coefficients:
        peer = unknown.loc[mapped_cost[entry["cost"]], entry["control"], mapped_unit[entry["unit"]], entry["pid"]]
        assert abs(peer["coefficient"] - entry["coefficient"]) <= TOLERANCE
        assert peer["status"] == (2 if entry["state"] == "exit_unresolved" else 3)
        assert peer["in_score"] == entry["score_unresolved"] and peer["in_control"] == entry["control_unresolved"]
    fields = {
        "known_gain_bps": "known_difference", "jointly_complete_sessions": "jointly_complete_sessions",
        "jointly_complete_gain_bps": "jointly_complete_difference", "standard_error_bps": "standard_error",
        "simultaneous_low_bps": "simultaneous_lower", "simultaneous_high_bps": "simultaneous_upper",
        "score_unknown": "score_unknown", "control_unknown": "control_unknown", "shared_unknown": "shared_unknown",
        "unknown_with_nonzero_coefficient": "unknown_with_nonzero_coefficient",
        "unknown_l1_coefficient": "total_absolute_unresolved_weight",
        "per_unknown_abs_bps_to_flip_known_point": "symmetric_missing_bound_to_flip_point",
    }
    for limit in UNKNOWN_LIMITS:
        for suffix in ["low", "high"]:
            field = f"payoff_abs_{limit}bp_{suffix}"
            fields[field] = field
        field = f"simultaneous_low_at_payoff_abs_{limit}bp"
        fields[field] = field
    for item in rows:
        field, control, unit = item["cost"], item["control"], item["unit"]
        key = mapped_cost[field], control, mapped_unit[unit]
        peer = claim.loc[key]
        for name, value in fields.items():
            assert same_optional(item.get(value), peer[name]), (key, name, item.get(value), peer[name])
        assert peer.full_roster_payoff_point_identified == (not item["has_unbounded_missing_dependence"])
        a, b = days["score"], days[control]
        clean = (a.missing_entry + a.missing_exit + b.missing_entry + b.missing_exit).eq(0)
        for year in (2018, 2019, 2020, 2021):
            mask = a.year.eq(year)
            support = mask & clean
            earlier = yearly.loc[(*key, year)]
            known = estimate(days, "score", field, unit, mask)[0] - estimate(days, control, field, unit, mask)[0]
            complete = estimate(days, "score", field, unit, support)[0] - estimate(days, control, field, unit, support)[0]
            assert earlier["jointly_complete_sessions"] == int(support.sum())
            assert earlier["scheduled_sessions"] == int(mask.sum())
            assert same_optional(known, earlier["known_gain_bps"]) and same_optional(complete, earlier["jointly_complete_gain_bps"])
    source = read_json(WORKER / "VERIFICATION.json")["paired_inference"]
    for field, receipt in intervals.items():
        assert source["occupied_blocks"] == receipt["occupied_calendar_blocks"]
        assert source["blocks"] == receipt["calendar_blocks"]
        assert same_optional(receipt["max_abs_t_critical"], source["critical_95_high_quantile"][mapped_cost[field]])
    return {"pooled_contrasts": len(claim), "yearly_contrasts": len(yearly), "unknown_coefficients": len(unknown)}


def main():
    method_sha, decision_sha = without_outcome_inputs()
    assert source_pins() == read_json(HERE / "SOURCE_READBACK.json")["input_hashes"]
    watches, cutoffs, participation = reconstruction()
    calls = check_calls(watches, cutoffs)
    sessions, outcomes, raw = verify_original(watches)
    books = construct_books(watches, outcomes)
    days = daily_books(books, sessions)
    summaries = summarize(books, days)
    historical = check_historical(summaries)
    capacity, freed_examples = capacity_changes(books)
    contrasts, intervals, coefficients = [], {}, []
    for field in ("net", "stress"):
        rows, intervals[field], missing = calculate_contrasts(books, days, field)
        contrasts.extend(rows)
        coefficients.extend(missing)
    worker_lock, score_sha = check_lock("SCORE_LOCK.json")
    assert worker_lock["files"]["DECISION_LOCK.json"] == decision_sha
    settlement_name = "FORWARD_USTech_5.parquet"
    assert raw["source"][settlement_name] == worker_lock["archived_settlement_sha256"]
    book_readback = compare_books(books, days, summaries, capacity)
    contrast_readback = compare_contrasts(contrasts, intervals, coefficients, days)
    primary = [c for c in contrasts if c["cost"] == "stress" and (c["control"], c["unit"]) in CONTRASTS]
    gate = all(item["simultaneous_lower"] > 0. and not item["has_unbounded_missing_dependence"] for item in primary)
    assert not gate and worker_lock["disposition"] == "stop_this_specification"
    write_json(HERE / "RAW_PATH_READBACK.json", raw)
    write_json(HERE / "INDEPENDENT_RESULT.json", {
        "archive_reconciliation": historical, "worker_method_lock_sha256": method_sha,
        "worker_decision_lock_sha256": decision_sha, "worker_score_lock_sha256": score_sha,
        "worker_gate_rows_reconciled": calls, "worker_book_readback": book_readback,
        "worker_contrast_readback": contrast_readback, "book_state_counts": state_counts(books),
        "gate_participation": participation, "freed_capacity_examples": freed_examples,
        "calendar_block_inference": intervals, "stress_gate_passed": gate, "disposition": worker_lock["disposition"],
        "reserve_rows_used": 0, "providers_accessed": 0, "fits_run": 0,
    })
    tables = {
        "BOOK_SUMMARIES.csv": pd.DataFrame(summaries),
        "CAPACITY_READBACK.csv": pd.DataFrame(capacity),
        "CONTRAST_READBACK.csv": pd.DataFrame(contrasts),
        "UNRESOLVED_READBACK.csv": pd.DataFrame(coefficients),
    }
    for name, table in tables.items():
        write_once(HERE / name, table.to_csv(index=False, lineterminator="\n").encode())
    print(json.dumps({"checks": book_readback | contrast_readback, "primary_stress": primary}, indent=2))


if __name__ == "__main__":
    main()
