"""Compare the independent GBPUSD results with the sealed worker outputs."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_economy import book, mark_returns, seal_members
from rebuild_calls import CALLS_FILE, HERE, digest, read_json, save_json


WORKER = HERE.parent / "gbpusd"
ARMS = {"candidate": "hold_clock", "price": "price", "seasonal": "seasonal"}
MAPPING = {
    "priced_open": "QUOTE", "missing_minute": "ABSENT_MINUTE",
    "mixed_group_sealed": "HELD_MIXED_GROUP", "invalid_minute": "INVALID_PAIRED_MINUTE",
}
MAX_ERROR = {}


def equal(label, actual, expected):
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected), err_msg=label)


def close(label, actual, expected):
    left = np.asarray(actual, dtype=float)
    right = np.asarray(expected, dtype=float)
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-9, equal_nan=True, err_msg=label)
    both = np.isfinite(left) & np.isfinite(right)
    if both.any():
        max_error = float(np.max(np.abs(left[both] - right[both])))
        MAX_ERROR[label] = max(MAX_ERROR.get(label, 0.0), max_error)


def read(name, folder=HERE):
    return pd.read_csv(folder / name, float_precision="round_trip")


def names(frame):
    return frame.replace({"candidate": "hold_clock", "base": "normal"})


def compare_daily():
    own = names(read("DAILY_CHECK.csv")).set_index(["date_id", "arm"]).sort_index()
    published = read("DAILY_BOOKS.csv", WORKER).set_index(["date_id", "arm"]).sort_index()
    equal("daily roster", own.index, published.index)
    for ours, theirs in {
        "priced": "priced", "unknown_entry": "entry_unknown", "unknown_exit": "exit_unknown",
    }.items():
        equal(ours, own[ours], published[theirs])
    equal("capacity-blocked", own.blocked + own.blocked_unknown_exit, published.capacity_blocked)
    equal("zero-attempt dates", own.attempted.eq(0), published.zero_trade)
    for ours, theirs in {
        "base_net": "known_net_normal_bps", "stress_net": "known_net_stress_bps",
        "mid_gross": "known_mid_gross_bps", "spread_cost": "known_spread_cost_bps",
        "base_fee": "known_fee_normal_bps", "stress_total_increment": "known_stress_cost_bps",
    }.items():
        close("daily " + ours, own[ours], published[theirs])
    return len(own)


def compare_bands(own_receipt, worker_receipt):
    a = read("PAIRED_DAILY_CHECK.csv").set_index(["date_id", "candidate_minus"]).sort_index()
    b = read("DAILY_CONTRASTS.csv", WORKER).set_index(["date_id", "control"]).sort_index()
    equal("paired daily roster", a.index, b.index)
    for ours, theirs in {
        "same_signed_unknowns_cancelled": "cancelled_identical_keys",
        "candidate_only_unknowns": "unmatched_candidate", "control_only_unknowns": "unmatched_control",
        "complete": "pair_complete",
    }.items():
        equal(ours, a[ours], b[theirs])
    close("paired daily base", a.known_base_difference_bp, b.known_normal_difference_bps)
    close("paired daily stress", a.known_stress_difference_bp, b.known_stress_difference_bps)
    independently = read("PAIRED_BAND_CHECK.csv").set_index("candidate_minus").sort_index()
    reported = read("CONTRASTS.csv", WORKER).set_index("control").sort_index()
    equal("bands family", independently.index, reported.index)
    for ours, theirs in {
        "scheduled_sessions": "scheduled_sessions", "paired_complete_sessions": "paired_complete_sessions",
        "paired_incomplete_sessions": "unknown_sessions", "occupied_blocks": "occupied_blocks",
        "canceled_signed_unknowns": "cancelled_identical_keys", "candidate_only_unknowns": "unmatched_candidate",
        "control_only_unknowns": "unmatched_control", "unknown_adjustment_to_zero_known_total": "tipping_direction",
    }.items():
        equal(ours, independently[ours], reported[theirs])
    for ours, theirs in {
        "known_base_bp_per_scheduled_session": "normal_known_bps_per_scheduled_session",
        "known_stress_bp_per_scheduled_session": "stress_known_bps_per_scheduled_session",
        "paired_complete_base_bp_per_session": "normal_paired_mean_bps",
        "paired_complete_stress_bp_per_session": "stress_paired_mean_bps",
        "unknown_per_instruction_tipping_magnitude_bp": "tipping_bps_per_unmatched",
        "se": "standard_error", "lower": "lower_95", "upper": "upper_95",
    }.items():
        close("contrast " + ours, independently[ours], reported[theirs])
    close("joint critical", own_receipt["resampling"]["simultaneous_critical"], worker_receipt["inference"]["critical_value"])
    equal("identified", independently.unmatched_flow_identification.eq("complete"), reported.missing_bounds_identified)
    assert worker_receipt["disposition"] == "STOP" and (independently.lower <= 0).any()
    return len(a)


def compare_book_risk():
    own_summary = names(read("BOOK_CHECK.csv")).set_index(["period", "arm"]).sort_index()
    pub = read("BOOK_SUMMARY.csv", WORKER).set_index(["year", "arm"]).sort_index()
    for ours, theirs in [("base", "normal"), ("stress", "stress")]:
        other = pub.loc[pub.scenario.eq(theirs)]
        equal("book keys", own_summary.index, other.index)
        fields = {
            "scheduled_sessions": "sessions", "priced": "priced",
            "mae_priced_path_count": "mae_supported",
            ours + "_winning_trades": "wins", ours + "_losing_trades": "losses",
        }
        for name, report in fields.items():
            equal("risk " + name, own_summary[name], other[report])
        for name, report in {
            "known_" + ours + "_net_per_session": "known_net_bps_per_session",
            "known_" + ours + "_net_per_trade": "mean_net_bps_per_priced_trade",
            ours + "_average_winner_bps": "mean_winner_bps",
            ours + "_average_loser_bps": "mean_loser_bps",
            ours + "_drawdown_known_bp": "known_subtotal_drawdown_bps",
        }.items():
            close("risk " + name, own_summary[name], other[report])
        close("adverse-excursion magnitude", own_summary.mean_path_mae_bps, -other.mean_worst_excursion_bps)
    return len(pub)


def compare_same_clock():
    own = names(read("SAME_CLOCK_CHECK.csv")).set_index(["period", "scenario", "control"]).sort_index()
    pub = read("SAME_CLOCK_SUMMARY.csv", WORKER).set_index(["year", "scenario", "control"]).sort_index()
    equal("same-clock family", own.index, pub.index)
    for ours, theirs in {
        "candidate_intentions": "candidate_calls", "same_side": "shared_direction", "same_gate": "shared_gate",
        "neutral_control": "neutral_control", "unmatched_unpriced": "unknown_differences",
    }.items():
        equal("same-clock " + ours, own[ours], pub[theirs])
    known = own.both_marks_observed + own.same_side_unpriced_zero
    equal("same-clock identifiable denominators", known, pub.known_differences)
    close("same-clock net per identifiable clock", own.known_total_difference_bp / known, pub.mean_per_known_clock_bps)
    close("same-clock net per scheduled session", own.known_difference_per_scheduled_session_bp, pub.known_subtotal_bps_per_scheduled_session)
    return len(own)


def compare_openings(own_receipt, worker_receipt):
    source_check = read_json(WORKER / "QUOTE_SOURCE.json")
    prior = own_receipt["source"]
    assert source_check["publisher_archive_sha256"] == prior["inherited_archive_identity_sha256"]
    assert source_check["archive_size"] == prior["archive_size"]
    equal("source groups", [group["id"] for group in source_check["selected_row_groups"]], prior["row_groups_decoded"])
    assert source_check["maximum_quote_minute_decoded"] == prior["last_decoded_minute_utc"]
    assert source_check["minimum_quote_minute_decoded"] == prior["first_decoded_minute_utc"]
    assert source_check["rows_decoded_per_pass"] == prior["row_count"]
    assert source_check["restricted_decode_passes"] == prior["scoped_projection_exact_reads"] == 2
    assert not source_check["whole_archive_hash_read"] and not prior["whole_archive_body_hashed"]
    assert source_check["reserve_rows_decoded"] == prior["out_of_scope_2022_onward_observations_decoded"] == 0
    assert worker_receipt["post_2021_price_rows_decoded"] == 0

    published_marks = pd.read_parquet(WORKER / "CLOCK_MARKS.parquet").set_index("t", verify_integrity=True)
    sample = read("SOURCE_OPENING_CHECK.csv").set_index("t")
    in_sample = published_marks.loc[sample.index]
    for end in ["entry", "exit"]:
        equal(end + " slot", sample[end + "_slot"], in_sample[end + "_minute"])
        equal(end + " support", sample[end + "_state"], in_sample[end + "_status"].map(MAPPING))
        for independent, published in [("observed_ms", "event_ms"), ("bid", "bid"), ("ask", "ask")]:
            actual = sample[end + "_" + independent].to_numpy(dtype=float)
            expected = in_sample[end + "_" + published].to_numpy(dtype=float)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)

    for side, label in [(1, "long"), (-1, "short")]:
        sides = np.full(len(published_marks), side)
        side_name = "_" + label
        for scenario, extra in [("normal", 0.0), ("stress", 0.00001)]:
            returns = mark_returns(published_marks, sides, extra)
            for field, values in zip(["cross_gross", "fee", "net"], returns, strict=True):
                column = field + "_" + scenario + side_name
                close("all exact-clock " + column, values, published_marks[column])
    return published_marks, len(sample)


def compare_states(marks, worker_receipt):
    independent = pd.read_parquet(HERE / CALLS_FILE, filters=[("year", ">=", 2018)]).set_index("t", drop=False)
    intended = independent[[arm + "_side" for arm in ARMS]].ne(0).any(axis=1)
    equal("priced source clock roster", independent.index[intended], marks.index)
    assert len(marks) == worker_receipt["gated_union_clocks"]
    assert int(marks.endpoint_pair_known.sum()) == worker_receipt["quote_endpoint_support"]
    enriched = independent.loc[intended].join(marks[["entry_bid", "entry_ask", "exit_bid", "exit_ask", "exit_minute",
                                                      "entry_status", "exit_status"]])
    enriched["exit_slot"] = enriched.exit_minute
    enriched["entry_state"] = enriched.entry_status.map(MAPPING)
    enriched["exit_state"] = enriched.exit_status.map(MAPPING)
    published = pd.read_parquet(WORKER / "BOOK_LEDGER.parquet").set_index("t")
    equal("book ledger clock keys", independent.index, published.index)
    rebook = {}
    mapping = {"PRICED": "priced", "BLOCKED": "capacity_blocked", "BLOCKED_UNKNOWN_EXIT": "capacity_blocked",
               "UNKNOWN_ENTRY": "entry_unknown", "UNKNOWN_EXIT": "exit_unknown"}
    for arm, label in ARMS.items():
        orders = book(enriched, arm)
        others = np.select(
            [~independent.in_session, ~independent.common, independent[arm + "_sign"].eq(0)],
            ["outside_session", "forecast_missing", "neutral_pass"], default="confidence_pass",
        )
        states = pd.Series(others, index=independent.index)
        states.loc[orders.index] = orders.status.map(mapping)
        equal("all per-clock book states " + arm, states, published["state__" + label])
        rebook[label] = states
    same = pd.read_parquet(WORKER / "SAME_CLOCK.parquet").set_index("t")
    equal("candidate same-clock ledger keys", independent.index[independent.candidate_side.ne(0)], same.index)
    matched = enriched.loc[same.index]
    for arm in ["price", "seasonal"]:
        shared = rebook["hold_clock"].loc[same.index].eq("priced") & rebook[arm].loc[same.index].eq("priced")
        equal("both realized legs " + arm, shared, same["common_priced_book__" + arm])
        direction = matched[arm + "_sign"]
        equal("same-clock comparator direction " + arm, direction, same["direction__" + arm])
        for case, extra in [("normal", 0.0), ("stress", 0.00001)]:
            _, _, target = mark_returns(matched, matched.candidate_side, extra)
            _, _, comparator = mark_returns(matched, direction, extra)
            comparator = np.where(direction.eq(0), 0.0, comparator)
            delta = np.where(direction.eq(matched.candidate_side), 0.0, target - comparator)
            close("every same-clock signed difference " + arm + " " + case, delta, same["difference_" + case + "__" + arm])
    return len(published), len(same)


def main():
    assert len(sys.argv) == 2
    seal = WORKER / "RESULT_LOCK.json"
    assert digest(seal) == sys.argv[1]
    files = seal_members(seal)
    published = read_json(seal)
    independent_path = HERE / "ECONOMY_READBACK.json"
    independent = read_json(independent_path)
    for name, expected in independent["files"].items():
        assert digest(HERE / name) == expected
    assert independent["worker_payoff_data_used"] is False
    assert digest(HERE / "PRE_QUOTE_PARITY.json") == independent["pre_quote_parity_sha256"]
    assert digest(HERE / CALLS_FILE) == independent["reference_calls_sha256"]
    daily = compare_daily()
    paired = compare_bands(independent, published)
    risk = compare_book_risk()
    same_summary = compare_same_clock()
    marks, exact_source_sample = compare_openings(independent, published)
    book_rows, matched_rows = compare_states(marks, published)
    save_json(HERE / "VERIFICATION.json", {
        "disposition": "STOP",
        "independent_economy_receipt_sha256": digest(independent_path),
        "worker_result_receipt_sha256": digest(seal),
        "worker_members_verified": files,
        "verification_code_sha256": digest(Path(__file__)),
        "pre_quote_parity_sha256": independent["pre_quote_parity_sha256"],
        "reconciled_daily_book_rows": daily, "reconciled_paired_date_rows": paired,
        "reconciled_risk_summary_rows": risk, "reconciled_same_clock_summary_rows": same_summary,
        "reconciled_per_clock_book_rows": book_rows, "reconciled_same_clock_difference_rows": matched_rows,
        "recomputed_both_sided_economics_rows": len(marks),
        "all_fields_exact_in_deterministic_source_opening_sample_rows": exact_source_sample,
        "max_absolute_float_differences": MAX_ERROR,
        "reserve_observations_decoded": 0,
        "verifier_implementation_repair": independent["verification_repair"],
    })
    print(f"Verified {daily} daily book rows, {paired} paired dates, {book_rows} book clocks, "
          f"both-sided payoff arithmetic on {len(marks)} quote-clock rows and {exact_source_sample} sampled openings.")


if __name__ == "__main__":
    main()
