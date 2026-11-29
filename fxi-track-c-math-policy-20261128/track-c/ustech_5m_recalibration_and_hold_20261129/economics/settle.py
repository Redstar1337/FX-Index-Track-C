"""Exact dated CFD openings and signed fixed-horizon settlement."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from gate import KEY, LAST_DATE, PARENT, SNAPSHOT, check, parent_module, parent_table, read


FIRST_DATE = np.datetime64("2019-01-01", "D").astype(int)
DATE0 = date(1970, 1, 1)
HORIZONS = (30, 90)
COMMISSION = 0.305
STRESS_PAD = 0.125
PARENT_PAD = 0.375
STATUSES = ("priced", "entry_unknown", "exit_unknown")
OPEN_COLUMNS = ["entry_bid", "entry_ask", "exit30_bid", "exit30_ask", "exit90_bid", "exit90_ask"]


def positive_pair(bid, ask):
    return np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > bid)


def endpoint_quotes(calls, snapshot, archived_days):
    """Read the pinned dated cache and only emit the requested three opens per clock."""
    if calls.empty or not calls.t.is_monotonic_increasing or calls.t.duplicated().any():
        raise ValueError("Expected chronological, unique frozen economic clocks")
    quotes = np.full((len(calls), len(OPEN_COLUMNS)), np.nan)
    for day_id, positions in calls.groupby("date_id", sort=True).indices.items():
        if not FIRST_DATE <= day_id <= LAST_DATE:
            raise ValueError("Quote request outside 2019 through 2021-12-20")
        scheduled = calls.iloc[positions]
        minutes = scheduled.t.to_numpy() - int(day_id) * 1440
        if (len(positions) != 59 or minutes.min() < 0 or minutes.max() + 91 >= 1440
                or not np.all(scheduled.t + 91 < scheduled.session_end)):
            raise ValueError("Cash cutoff incompatible with exact quote request")
        day = DATE0 + timedelta(days=int(day_id))
        array = snapshot.day(day)
        if snapshot.inputs[day.isoformat()] != archived_days[day.isoformat()] or array.shape != (1440, 9):
            raise ValueError(f"Raw BID/ASK source differs from the inherited snapshot on {day}")
        for column, shift in enumerate((1, 31, 91)):
            quotes[positions, 2 * column:2 * column + 2] = array[minutes + shift][:, [0, 4]]
    return pd.DataFrame(quotes, columns=OPEN_COLUMNS, index=calls.index)


def legacy_mid(bid, ask):
    valid = positive_pair(bid, ask)
    mid = np.full(len(bid), np.nan)
    bid_millipoints = np.rint(bid[valid] * 1000).astype(np.int64)
    ask_millipoints = np.rint(ask[valid] * 1000).astype(np.int64)
    mid[valid] = (bid_millipoints + ask_millipoints) / 2000
    return mid


def legacy_open_parity(calls, endpoints, labels):
    rows = calls[KEY].merge(labels, on=KEY, validate="one_to_one", how="left", indicator=True)
    if not rows._merge.eq("both").all():
        raise ValueError("Missing archived 30-minute label keys")
    entry = legacy_mid(endpoints.entry_bid.to_numpy(), endpoints.entry_ask.to_numpy())
    exit30 = legacy_mid(endpoints.exit30_bid.to_numpy(), endpoints.exit30_ask.to_numpy())
    np.testing.assert_array_equal(entry, rows.mid_entry)
    np.testing.assert_array_equal(exit30, rows.mid_exit)
    return {"clock_rows": len(rows), "entry_opens_observed": int(np.isfinite(entry).sum()),
            "exit30_opens_observed": int(np.isfinite(exit30).sum()), "exact_midpoint_and_missing_mask_parity": True}


def price_horizon(calls, endpoints, horizon, parent_cash_prices):
    if horizon not in HORIZONS or not calls.index.equals(endpoints.index):
        raise ValueError("Unsupported horizon or misaligned source openings")
    side = calls.side.to_numpy(dtype=float)
    if not np.all(np.abs(side) == 1):
        raise ValueError("Priced opportunity must have a frozen signed HMA side")
    entry_bid, entry_ask = endpoints[["entry_bid", "entry_ask"]].to_numpy().T
    exit_bid, exit_ask = endpoints[[f"exit{horizon}_bid", f"exit{horizon}_ask"]].to_numpy().T
    entry_valid = positive_pair(entry_bid, entry_ask)
    exit_valid = positive_pair(exit_bid, exit_ask)
    status = np.where(entry_valid, np.where(exit_valid, "priced", "exit_unknown"), "entry_unknown")
    mid_entry = legacy_mid(entry_bid, entry_ask)
    mid_exit = legacy_mid(exit_bid, exit_ask)
    entry = np.where(entry_valid, np.where(side == 1, entry_ask, entry_bid), np.nan)
    exit_price = np.where(exit_valid, np.where(side == 1, exit_bid, exit_ask), np.nan)
    entry_stress = entry + side * STRESS_PAD
    if np.any(entry_stress[entry_valid] <= 0):
        raise ValueError("Invalid stressed entry denominator")
    signed_mid_points = side * (mid_exit - mid_entry)
    sided_points = side * (exit_price - entry)
    priced = entry_valid & exit_valid
    scale = np.where(priced, 10_000 / entry, np.nan)
    stress_scale = np.where(priced, 10_000 / entry_stress, np.nan)
    parent_scale = np.where(priced, 10_000 / (mid_entry + side * PARENT_PAD), np.nan)
    gross = signed_mid_points * scale
    spread = (signed_mid_points - sided_points) * scale
    fees = 2 * COMMISSION * scale
    net = (sided_points - 2 * COMMISSION) * scale
    stress = (sided_points - 2 * (COMMISSION + STRESS_PAD)) * stress_scale
    parent_net, parent_stress = parent_cash_prices(side, mid_entry, mid_exit)
    return calls[[*KEY, "year", "offset", "half_hour", "side", "taylor_flag", "ordinary_flag"]].assign(
        horizon=horizon, entry_t=calls.t + 1, exit_t=calls.t + horizon + 1,
        entry_bid=entry_bid, entry_ask=entry_ask, exit_bid=exit_bid, exit_ask=exit_ask,
        entry_valid=entry_valid, exit_valid=exit_valid, status=status, entry_price=entry, exit_price=exit_price,
        gross_bps=gross, spread_bps=spread, commission_bps=fees, net_bps=net, stress_bps=stress,
        stress_roundtrip_extra_bps=2 * STRESS_PAD * stress_scale,
        parent_gross_bps=signed_mid_points * parent_scale, parent_spread_bps=2 * PARENT_PAD * parent_scale,
        parent_commission_bps=2 * COMMISSION * parent_scale, parent_net_bps=parent_net,
        parent_stress_bps=parent_stress)


def marks_and_parity(calls, declarations):
    """The caller verifies the frozen method and call receipts before reaching this entry point."""
    files = declarations["parent_files"]
    check(PARENT / "ASOF_DAY_BINDINGS.json", files["ASOF_DAY_BINDINGS.json"])
    archived_days = read(PARENT / "ASOF_DAY_BINDINGS.json")
    tape = parent_module("source").Snapshot()
    endpoints = endpoint_quotes(calls, tape, archived_days)
    check(SNAPSHOT, declarations["raw_snapshot_sha256"])
    labels = parent_table("FORWARD_LABELS.parquet", [*KEY, "mid_entry", "mid_exit"], 2019,
                          files["FORWARD_LABELS.parquet"])
    parity = legacy_open_parity(calls, endpoints, labels)
    nominated = calls.taylor_flag | calls.ordinary_flag
    parent_cash_prices = parent_module("grade").cash_prices
    marks = pd.concat([price_horizon(calls.loc[nominated], endpoints.loc[nominated], horizon, parent_cash_prices)
                       for horizon in HORIZONS], ignore_index=True)
    marks = marks.sort_values([*KEY, "horizon"], ignore_index=True)
    return marks, {"raw_dates": len(tape.inputs), "raw_bid_ask_sha256": tape.inputs,
                   "archived_per_day_raw_sha256_parity": True, "legacy_30_minute_endpoints": parity}


def legacy_orders(calls, orders, declarations):
    """First 59 clocks cannot be affected by any later order in the parent book."""
    old = parent_table("ORDERS.parquet", [*KEY, "arm", "side", "release_t", "status", "net", "stress"], 2019,
                       declarations["parent_files"]["ORDERS.parquet"])
    expected = old[old.arm.eq("C")].merge(calls[KEY], on=KEY, validate="one_to_one")
    actual = orders[orders.policy.eq("taylor30")]
    columns = [*KEY, "side", "release_t", "status"]
    pd.testing.assert_frame_equal(actual[columns].sort_values("t").reset_index(drop=True),
                                  expected[columns].sort_values("t").reset_index(drop=True), check_dtype=False)
    actual = actual.sort_values("t")
    expected = expected.sort_values("t")
    np.testing.assert_allclose(actual.parent_net_bps, expected.net, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.parent_stress_bps, expected.stress, rtol=0, atol=1e-12)
    return {"parent_arm": "C", "identical_common_clock_accepted_orders": len(actual),
            "priced": int(actual.status.eq("priced").sum()), "order_status_clock_and_side_parity": True,
            "matching_normal_and_stressed_bp_tolerance": 1e-12}
