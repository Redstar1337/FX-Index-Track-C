"""Constructed checks. No archived market observations or study forecasts are opened."""

import json

import numpy as np
import pandas as pd

from evidence import matched_clock_edge, paired_effect, simultaneous_intervals, summarize_book
from replay import CANCELLED, ENTRY_UNKNOWN, EXIT_UNKNOWN, PRICED, UNAVAILABLE, PathBook, build_schedule
from replay import choose_fixed, rank_profiles, replay
from score import calculate


DAY = 1440
ANCHOR = int(np.datetime64("2019-12-30", "D").astype(np.int64))


def path_rows(schedule, status, release, normal, stress, reward_risk=2.0):
    t = np.repeat(schedule.decision_t, 2)
    return {
        "date_id": t // DAY,
        "t": t,
        "side": np.tile([-1, 1], len(schedule.decision_t)),
        "entry_t": np.where(status == UNAVAILABLE, -1, t + 1),
        "status": np.asarray(status, dtype=np.int8),
        "release_t": np.where(status == UNAVAILABLE, -1, t + release),
        "net_bps": np.asarray(normal),
        "stress_bps": np.asarray(stress),
        "gross_bps": np.where(status == PRICED, normal + 1.0, normal),
        "sided_bps": np.where(status == PRICED, normal + 0.5, normal),
        "reward_risk": np.where(status == PRICED, reward_risk, np.nan),
    }


def check_replay_and_coverage():
    dates = ANCHOR + np.array([3, 4, 35, 64])
    row_dates = dates[[0, 0, 0, 0, 0, 0, 0, 1, 3]]
    offsets = np.array([5, 10, 15, 16, 17, 19, 21, 5, 5])
    order = np.array([8, 3, 7, 2, 0, 6, 5, 4, 1])
    schedule = build_schedule(dates, row_dates[order], (row_dates * DAY + offsets)[order], np.full(len(dates), 390))
    long_status = np.array([PRICED, PRICED, CANCELLED, PRICED, PRICED, EXIT_UNKNOWN, PRICED, PRICED, UNAVAILABLE])[order]
    short_status = np.array([PRICED, PRICED, PRICED, PRICED, PRICED, ENTRY_UNKNOWN, PRICED, PRICED, UNAVAILABLE])[order]
    status = np.column_stack((short_status, long_status)).ravel()
    long_net = np.array([3.0, 999.0, 0.0, 999.0, -1.0, np.nan, 999.0, 3.0, np.nan])[order]
    short_net = np.where(short_status == PRICED, -2.0, np.nan)
    normal = np.column_stack((short_net, long_net)).ravel()
    stress = np.where(status == PRICED, normal - 0.5, normal)
    releases = np.column_stack((np.array([5, 1, 1, 1, 1, 370, 1, 6, 1])[order],
                                np.array([5, 1, 1, 1, 1, 370, 1, 6, 1])[order])).ravel()
    path = path_rows(schedule, status, releases, normal, stress)
    paths = PathBook.from_rows(schedule, {field: series[::-1] for field, series in path.items()})
    actions = (long_status != UNAVAILABLE).astype(np.int8)
    result = replay(schedule, paths, actions)
    cash = replay(schedule, paths, np.zeros_like(actions))
    assert result.scheduled_session_count == 4
    assert result.complete_session_count == 3
    assert result.unknown_session_count == 1
    assert result.priced_trade_count == 3
    np.testing.assert_equal(result.net_bps, [np.nan, 3.0, 0.0, 0.0])
    np.testing.assert_equal(result.known_net_bps, [2.0, 3.0, 0.0, 0.0])
    np.testing.assert_equal(result.blocked_by_position_counts, [2, 0, 0, 0])
    np.testing.assert_equal(result.blocked_by_unknown_counts, [1, 0, 0, 0])
    np.testing.assert_equal(schedule.decision_t[result.orders.row] - dates[result.orders.session_index] * DAY,
                            [5, 15, 17, 19, 5])
    summary = summarize_book(result, actions.astype(bool))
    coverage = summary["coverage"]
    pnl = summary["normal"]
    assert coverage["cancelled_orders"] == 1 and coverage["exit_unknown_orders"] == 1
    assert coverage["complete_cash_no_fill_sessions"] == 2 and coverage["eligible_sessions"] == 2
    assert pnl["all_scheduled_mean_net_bps"] is None and pnl["max_arithmetic_drawdown_bps"] is None
    assert pnl["complete_session_mean_net_bps"] == 1 and pnl["breakeven_mean_unresolved_residual_bps"] == -5
    assert pnl["expected_net_bps_per_priced_trade"] == 5 / 3 and pnl["payoff_ratio"] == 3
    assert pnl["net_hit_rate"] == 2 / 3 and pnl["profit_factor"] == 6
    assert summary["exposure"]["priced_holding_minutes"] == 9
    assert summary["costs_priced_trades"]["normal_total_drag"]["mean_bps"] == 1.0
    assert summary["stressed_same_action"]["full_schedule_known_net_bps_subtotal"] == 3.5
    paired = paired_effect(result, cash)
    assert paired["complete_paired_sessions"] == 3 and paired["all_scheduled_mean_delta_bps"] is None
    assert paired["breakeven_mean_unresolved_delta_residual_bps"] == -5
    assert matched_clock_edge(result, paths)["resolved_two_side_attempts"] == 4
    assert matched_clock_edge(result, paths, actions=actions)["resolved_two_side_attempts"] == 7
    try:
        replay(schedule, paths, np.ones_like(actions))
    except ValueError as error:
        assert "as-of ineligible" in str(error)
    else:
        raise AssertionError("an unavailable nominated side must fail replay")


def check_selection():
    dates = ANCHOR - np.arange(60, 0, -1)
    schedule = build_schedule(dates, dates, dates * DAY + 30)
    status = np.full(2 * len(dates), PRICED, dtype=np.int8)
    net = np.column_stack((np.full(len(dates), -2.0), np.r_[np.full(10, -1.0), np.full(50, 2.0)]))
    paths = PathBook.from_rows(schedule, path_rows(schedule, status, 1, net.ravel(), net.ravel() - 0.5))
    actions = np.ones(len(dates), dtype=np.int8)
    positive = replay(schedule, paths, actions)
    negative = replay(schedule, paths, -actions)
    selection = rank_profiles({8: positive, 10: positive, 12: negative})
    assert selection["selected"] == {"ev": 8, "payoff": 8, "win_rate": 8}
    nonpositive = rank_profiles({3: negative, 2: negative})
    assert nonpositive["selected"] == {"ev": 2, "payoff": None, "win_rate": None}
    assert not nonpositive["ev_positive_on_common_dates"]
    assert choose_fixed(positive, positive)["selected_side"] == 1
    assert choose_fixed(negative, negative)["selected_side"] == 0

    unknown_status = status.copy()
    unknown_status[1] = ENTRY_UNKNOWN
    unknown_net = net.ravel().copy()
    unknown_net[1] = np.nan
    unknown_paths = PathBook.from_rows(schedule,
                                     path_rows(schedule, unknown_status, 1, unknown_net, unknown_net - 0.5))
    unresolved = replay(schedule, unknown_paths, actions)
    common = rank_profiles({8: positive, 10: unresolved})
    assert common["common_complete_sessions"] == 59 and common["excluded_date_ids"] == dates[:1].tolist()
    assert common["rows"][0]["common_mean_net_bps_per_session"] == common["rows"][1]["common_mean_net_bps_per_session"]


def check_inference():
    dates = ANCHOR + np.array([3, 4, 30, 31, 58, 60, 89, 90])
    values = np.array([0.0, 2.0, 1.0, -2.0, np.nan, 2.0, 0.0, 5.0])
    result = simultaneous_intervals(dates, {"primary": values, "duplicates_family": values.copy(),
                                           "reversed": -values, "zero": np.zeros(len(values))})
    intervals = result["intervals"]
    assert result["family_size"] == 4 and result["studentizable_contrasts"] == 3
    assert intervals["primary"] == intervals["duplicates_family"]
    assert intervals["primary"]["lower_bps"] == -intervals["reversed"]["upper_bps"]
    assert intervals["primary"]["paired_sessions"] == 7 and intervals["primary"]["occupied_blocks"] == 4
    assert intervals["primary"]["inference_status"] == "conditional_paired"
    point = np.nanmean(values)
    block_sums = np.array([2 - 2 * point, -1 - 2 * point, 2 - point, 5 - 2 * point])
    expected_error = np.sqrt((block_sums ** 2).sum() * (4 / 3)) / 7
    assert np.isclose(intervals["primary"]["standard_error_bps"], expected_error)
    assert intervals["zero"]["lower_bps"] == 0


def check_report_calculation():
    years = (2018, 2019, 2020, 2021)
    counts = (244, 243, 243, 245)
    dates = np.concatenate([int(np.datetime64(f"{year}-01-02", "D").astype(np.int64)) + np.arange(count)
                            for year, count in zip(years, counts, strict=True)])
    date_ids = np.repeat(dates, 71)
    offsets = np.tile(np.arange(5, 356, 5), len(dates))
    open_minutes = date_ids * DAY + 13 * 60 + 30
    eligible = np.tile(np.r_[True, np.zeros(70, dtype=bool)], len(dates))
    prefix = pd.DataFrame({"date_id": date_ids, "t": open_minutes + offsets, "year": np.repeat(years, np.array(counts) * 71),
                           "offset": offsets, "session_end": open_minutes + 390, "eligible": eligible})
    evaluation = prefix.loc[prefix.year >= 2020].reset_index(drop=True)
    actions = evaluation.eligible.to_numpy(dtype=np.int8)
    forecasts = evaluation[["date_id", "t"]].assign(config_id=8,
                                                    ordinary_long_bps=np.where(actions, 0.6, np.nan),
                                                    ordinary_short_bps=np.where(actions, 0.05, np.nan),
                                                    plus_long_bps=np.where(actions, 0.05, np.nan),
                                                    plus_short_bps=np.where(actions, 1.8, np.nan),
                                                    ordinary_action=actions, plus_action=-actions, fixed_action=actions * 0)
    schedule = build_schedule(dates[-sum(counts[-2:]):], evaluation.date_id, evaluation.t)
    path_status = np.where(np.repeat(actions, 2), PRICED, UNAVAILABLE)
    net = np.where(path_status == PRICED, np.tile([-2.0, 3.0], len(evaluation)), np.nan)
    first_long = 1
    path_status[first_long] = EXIT_UNKNOWN
    net[first_long] = np.nan
    path_frame = pd.DataFrame(path_rows(schedule, path_status, 2, net, net - 0.5)).assign(config_id=8)
    result, session_books, orders = calculate(prefix, forecasts, path_frame, [8])
    assert result["scheduled_total_2018_2021"] == sum(counts) == 975
    assert result["scheduled_evaluation_total"] == counts[-2] + counts[-1]
    assert result["normal_joint_contrast_family"]["family_size"] == 5
    assert len(session_books) == 6 * sum(counts[-2:]) and len(orders) == 4 * sum(counts[-2:])
    book = result["by_config"]["8"]["periods"]["2020"]["books"]["ordinary"]
    assert book["coverage"]["scheduled_sessions"] == counts[-2] and book["coverage"]["unknown_sessions"] == 1
    assert book["normal"]["all_scheduled_mean_net_bps"] is None
    assert book["normal"]["complete_session_mean_net_bps"] == 3
    assert json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    check_replay_and_coverage()
    check_selection()
    check_inference()
    check_report_calculation()
    print("Four constructed economics checks passed.")
