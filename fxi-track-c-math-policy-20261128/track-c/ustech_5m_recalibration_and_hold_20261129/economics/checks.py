"""Constructed checks for the calendar gate, sided prices, and the two replays."""

import numpy as np
import pandas as pd

from economics import calculate, replay_book, same_fill_daily, session_grid
from gate import apply_cutoff, freeze_cutoff, freeze_ordinary, parent_module
from settle import legacy_mid, price_horizon


def check_gate():
    clocks = pd.DataFrame({"year": [2018, 2018, 2018, 2018, 2019, 2019, 2019, 2020, 2021],
                           "eligible": [True] * 9, "side": [1, 1, 1, 1, 1, 1, -1, 1, 1],
                           "half_hour": [0, 0, 0, 1, 0, 0, 0, 0, 0],
                           "log_vol": [np.nan, np.inf, -np.inf, 2.0, np.nan, np.nan, 2.1, np.nan, np.nan],
                           "timestamp_hash": np.array([10, 20, 2**64 - 2, 30, 2**64 - 1, 90, 42, 701, 702], dtype=np.uint64),
                           "taylor_flag": [False, False, True, False, False, True, False, False, False]})
    local = clocks.iloc[:3]
    rule = freeze_cutoff(local)
    assert rule == ("cutoff", -np.inf, 2**64 - 2)
    np.testing.assert_equal(apply_cutoff(local, rule), [False, False, True])
    target, audit = freeze_ordinary(clocks)
    np.testing.assert_equal(target.ordinary_flag.to_numpy()[:3], [True, False, True])
    empty_side = next(x for x in audit if x["year"] == 2019 and x["side"] == -1 and x["half_hour"] == 0)
    assert empty_side["reference"] == "pooled"
    assert freeze_cutoff(local.assign(taylor_flag=True))[0] == "all"
    assert freeze_cutoff(local.assign(taylor_flag=False))[0] == "none"
    changed_future = clocks.copy()
    changed_future.loc[changed_future.year == 2021, "taylor_flag"] = True
    comparison, _ = freeze_ordinary(changed_future)
    np.testing.assert_equal(target.ordinary_flag.to_numpy(), comparison.ordinary_flag.to_numpy())


def sample():
    dates = np.repeat([17898, 18264, 18630], [6, 1, 1])
    offsets = np.array([5, 36, 37, 55, 92, 115, 5, 5])
    calls = pd.DataFrame({"date_id": dates, "t": dates * 1440 + 810 + offsets,
                          "offset": offsets, "half_hour": (offsets - 1) // 30,
                          "year": [2019] * 6 + [2020, 2021], "session_end": dates * 1440 + 1200,
                          "side": [1, 1, 1, 1, 1, 1, -1, 1], "eligible": True,
                          "log_vol": 2.0, "taylor_flag": True, "ordinary_flag": [True, False, False, True, True, False, True, False]})
    quotes = pd.DataFrame({"entry_bid": [100, 100, 100, 100, 100, 100, 100, 100],
                           "entry_ask": [101, 101, 101, 101, 101, 101, 101, 101],
                           "exit30_bid": [102, 102, np.nan, 103, 101, 102, 99, 103],
                           "exit30_ask": [103, 103, np.nan, 104, 102, 103, 100, 104],
                           "exit90_bid": [106, 104, 104, 106, 105, 104, 97, 99],
                           "exit90_ask": [107, 105, 105, 107, 106, 105, 98, 100]})
    return calls, quotes


def check_pricing():
    correct = legacy_mid(np.array([6400.0, 6.0, np.nan]), np.array([6400.005, 6.0, 7.0]))
    np.testing.assert_equal(correct, [6400.0025, np.nan, np.nan])
    assert correct[0] != (6400.0 + 6400.005) / 2
    calls, quotes = sample()
    parent = parent_module("grade")
    marks = price_horizon(calls, quotes, 30, parent.cash_prices)
    np.testing.assert_allclose(marks.net_bps.iloc[0], 1e4 * (102 - 101 - .61) / 101, rtol=1e-15)
    np.testing.assert_allclose(marks.stress_bps.iloc[0], 1e4 * (102 - 101 - .61 - .25) / 101.125, rtol=1e-15)
    np.testing.assert_allclose(marks.net_bps.iloc[6], -61., rtol=1e-15)
    np.testing.assert_allclose(marks.stress_bps.iloc[6], 1e4 * (-.61 - .25) / 99.875, rtol=1e-15)
    np.testing.assert_allclose(marks.parent_net_bps.iloc[0], 1e4 * (2.0 - .75 - .61) / 100.875, rtol=1e-14)
    assert marks.status.iloc[2] == "exit_unknown" and np.isnan(marks.net_bps.iloc[2])
    bad = price_horizon(calls, quotes.assign(entry_bid=np.nan), 90, parent.cash_prices)
    assert bad.status.eq("entry_unknown").all() and bad.stress_bps.isna().all()


def check_replay():
    calls, quotes = sample()
    parent = parent_module("grade")
    marks = pd.concat([price_horizon(calls, quotes, horizon, parent.cash_prices) for horizon in (30, 90)], ignore_index=True)
    grid = session_grid(calls)
    sb, ob = replay_book(grid, marks, "taylor", 30)
    first = sb.iloc[0]
    assert first.blocked_position == 1 and first.blocked_unknown == 3
    assert first.priced == first.exit_unknown == 1 and first.accepted == 2
    assert np.isnan(first.net_bps) and first.known_net_bps == ob.net_bps.iloc[0]
    assert ob.iloc[0].release_t == calls.t.iloc[1] and ob.iloc[1].t > ob.iloc[0].release_t
    cash, no_orders = replay_book(grid, marks, "cash", None)
    assert cash.net_bps.eq(0).all() and no_orders.empty
    daily, paired = same_fill_daily(grid, marks, "taylor")
    assert daily.iloc[0].both_priced == 5 and daily.iloc[0].unresolved_pairs == 1
    np.testing.assert_allclose(daily.gain_net_bps.iloc[0], paired.iloc[:6].gain_net_bps.mean())
    report, sessions, orders, outcomes = calculate(calls, marks, parent.interval)
    assert len(report["families"]["net_bps"]) == 4
    assert len(sessions) == 15 and len(orders) and len(outcomes) == 6
    assert report["holding_time_numeric_gate"]["primary_payoffs_resolved"] is False


if __name__ == "__main__":
    check_gate()
    check_pricing()
    check_replay()
    print("Three constructed horizon fixtures passed.")
