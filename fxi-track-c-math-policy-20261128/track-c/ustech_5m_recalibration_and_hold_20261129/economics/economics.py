"""Score the locked holding-time comparison and publish full audit ledgers."""

import numpy as np
import pandas as pd

from gate import ACTIVITY, CALL_LOCK, CALLS, HERE, KEY, LAST_DATE, METHOD, check, json_out, parquet_out
from gate import parent_module, read, seal, sha, source_declarations, verify
from settle import HORIZONS, legacy_orders, marks_and_parity


MARKS = HERE / "ECON_MARKS.parquet"
ORDERS = HERE / "BOOK_ORDERS.parquet"
SESSIONS = HERE / "BOOK_SESSIONS.parquet"
MATCHED = HERE / "MATCHED_SESSIONS.parquet"
REPORT = HERE / "ECONOMICS.json"
SOURCE = HERE / "SOURCE_READBACK.json"
RESULTS = HERE / "ECON_RESULTS_LOCK.json"
OUTPUTS = (MARKS, ORDERS, SESSIONS, MATCHED, REPORT, SOURCE)
GATES = ("taylor", "ordinary")
VALUE_COLUMNS = ("net_bps", "stress_bps", "parent_net_bps", "parent_stress_bps")
PAIR_NAMES = {"taylor90_minus_taylor30_book": ("taylor90", "taylor30"),
              "taylor90_minus_cash_book": ("taylor90", "cash"),
              "taylor90_minus_ordinary90_book": ("taylor90", "ordinary90")}
MATCH_NAME = "taylor90_minus_taylor30_identical_entry"


def session_grid(calls):
    return calls.groupby("date_id", sort=True).agg(year=("year", "first"), session_end=("session_end", "first"),
                                                  scheduled=("t", "size"), eligible=("eligible", "sum"))


def replay_book(grid, marks, gate, horizon):
    """Replay issued flags chronologically; a missing fill or mark locks that session."""
    policy = "cash" if gate == "cash" else f"{gate}{horizon}"
    signals = marks.iloc[:0] if gate == "cash" else marks.loc[(marks.horizon == horizon) & marks[f"{gate}_flag"]]
    paid_rows, release_minutes, coverage = [], [], []
    by_day = signals.groupby("date_id", sort=True).indices
    for date_id, registration in grid.iterrows():
        last_release, unknown, blocked_position, blocked_unknown = -1, False, 0, 0
        choices = signals.iloc[by_day.get(date_id, [])]
        for row in choices.itertuples():
            if unknown:
                blocked_unknown += 1
            elif row.t <= last_release:
                blocked_position += 1
            else:
                unknown = row.status != "priced"
                last_release = registration.session_end - 1 if unknown else row.exit_t
                paid_rows.append(row.Index)
                release_minutes.append(int(last_release))
        coverage.append((len(choices), blocked_position, blocked_unknown))

    placed = signals.loc[paid_rows].assign(policy=policy, release_t=np.asarray(release_minutes, dtype=np.int64))
    sessions = grid.copy()
    sessions[["signals", "blocked_position", "blocked_unknown"]] = np.asarray(coverage, dtype=np.int64)
    states = placed.groupby(["date_id", "status"]).size().unstack(fill_value=0)
    for status in ("priced", "entry_unknown", "exit_unknown"):
        sessions[status] = states.get(status, pd.Series(dtype=np.int64)).reindex(sessions.index, fill_value=0)
    sessions["unknown"] = sessions.entry_unknown + sessions.exit_unknown
    sessions["accepted"] = sessions.priced + sessions.unknown
    sessions["eligible_passes"] = sessions.eligible - sessions.signals
    if not (sessions.signals == sessions.accepted + sessions.blocked_position + sessions.blocked_unknown).all():
        raise ValueError("Signal dispositions do not reconcile")
    priced = placed[placed.status == "priced"]
    known = priced.groupby("date_id")[list(VALUE_COLUMNS)].sum().reindex(sessions.index, fill_value=0.0)
    for col in VALUE_COLUMNS:
        sessions[f"known_{col}"] = known[col]
        sessions[col] = known[col].where(sessions.unknown == 0)
    return sessions.reset_index().assign(policy=policy), placed.reset_index(drop=True)


def same_fill_daily(grid, marks, gate):
    picks = marks[marks[f"{gate}_flag"]]
    first = picks[picks.horizon == 30]
    next_mark = picks[picks.horizon == 90]
    compare_fields = ["side", "entry_t", "entry_price", "entry_bid", "entry_ask", "status", *VALUE_COLUMNS]
    paired = first.merge(next_mark[[*KEY, *compare_fields]], on=KEY, how="outer", suffixes=("", "90"),
                         validate="one_to_one", indicator=True)
    if not paired._merge.eq("both").all():
        raise ValueError("Both horizon rows must be present for every nominated fill")
    for field in ("side", "entry_t", "entry_price", "entry_bid", "entry_ask"):
        np.testing.assert_array_equal(paired[field].to_numpy(), paired[f"{field}90"].to_numpy())
    paired["priced30"] = paired.status.eq("priced")
    paired["priced90"] = paired.status90.eq("priced")
    paired["both_priced"] = paired.priced30 & paired.priced90
    daily = grid[["year"]].copy()
    groups = paired.groupby("date_id", sort=True)
    daily["flags"] = groups.size().reindex(daily.index, fill_value=0)
    for col in ("priced30", "priced90", "both_priced"):
        daily[col] = groups[col].sum().reindex(daily.index, fill_value=0)
    daily["unresolved_pairs"] = daily["flags"] - daily.both_priced
    for col in VALUE_COLUMNS:
        paired[f"gain_{col}"] = paired[f"{col}90"] - paired[col]
        sums = paired.groupby("date_id")[f"gain_{col}"].sum().reindex(daily.index, fill_value=0.0)
        daily[f"gain_{col}"] = sums.div(daily.both_priced.where(daily.both_priced > 0))
        daily[f"known_equal_flag_{col}"] = sums.div(daily["flags"].where(daily["flags"] > 0))
    return daily.reset_index().assign(gate=gate), paired


def mean(values):
    x = np.asarray(values, dtype=float)
    observed = x[np.isfinite(x)]
    return float(observed.mean()) if len(observed) else None


def trade_metrics(values):
    x = np.asarray(values, dtype=float)
    wins = x[x > 0]
    losses = -x[x < 0]
    return {"wins": len(wins), "losses": len(losses), "scratches": int(np.count_nonzero(x == 0)),
            "net_hit_rate": len(wins) / len(x) if len(x) else None,
            "net_bps_per_priced_trade": mean(x), "average_net_win_bps": mean(wins),
            "absolute_average_net_loss_bps": mean(losses), "payoff_ratio": float(wins.mean() / losses.mean())
            if len(wins) and len(losses) else None,
            "profit_factor": float(wins.sum() / losses.sum()) if len(losses) else None}


def describe_book(book, orders):
    present = book.unknown.eq(0)
    priced = orders[orders.status.eq("priced")]
    incomplete_days = int((~present).sum())
    totals = {}
    for column in VALUE_COLUMNS:
        known = float(book[f"known_{column}"].sum())
        totals[column] = {"full_schedule_mean_bps": mean(book[column]) if not incomplete_days else None,
                          "complete_session_mean_bps": mean(book[column]), "full_schedule_known_subtotal_bps": known,
                          "mean_missing_bps_per_unresolved_date_to_breakeven": -known / incomplete_days
                          if incomplete_days else None, **trade_metrics(priced[column])}
    costs = ["gross_bps", "spread_bps", "commission_bps", "stress_roundtrip_extra_bps", "parent_gross_bps",
             "parent_spread_bps", "parent_commission_bps"]
    return {"scheduled_sessions": len(book), "complete_sessions": int(present.sum()),
            "unresolved_date_ids": book.loc[~present, "date_id"].tolist(),
            "sessions_without_orders": int(book.accepted.eq(0).sum()),
            "priced_trade_sessions": int(book.priced.gt(0).sum()),
            "counts": {name: int(book[name].sum()) for name in ("scheduled", "eligible", "eligible_passes", "signals",
                        "blocked_position", "blocked_unknown", "accepted", "priced", "entry_unknown", "exit_unknown")},
            "priced_long_trades": int(priced.side.eq(1).sum()), "priced_short_trades": int(priced.side.eq(-1).sum()),
            "priced_holding_minutes": int((priced.exit_t - priced.entry_t).sum()),
            "cost_and_gross_bps_per_priced_trade": {column: mean(priced[column]) for column in costs}, **totals}


def book_strata(marks, orders, name):
    if name == "cash":
        return []
    gate, horizon = ("taylor", int(name[6:])) if name.startswith("taylor") else ("ordinary", int(name[8:]))
    flagged = marks[(marks.horizon == horizon) & marks[f"{gate}_flag"]]
    rows = []
    for (year, side, half_hour), group in flagged.groupby(["year", "side", "half_hour"], sort=True):
        chosen = orders[(orders.year == year) & (orders.side == side) & (orders.half_hour == half_hour)]
        rows.append({"year": year, "side": side, "half_hour": half_hour, "nominated": len(group),
                     "issued": len(chosen), "blocked": len(group) - len(chosen),
                     "priced": int(chosen.status.eq("priced").sum()),
                     "entry_unknown": int(chosen.status.eq("entry_unknown").sum()),
                     "exit_unknown": int(chosen.status.eq("exit_unknown").sum())})
    return rows


def describe_matched(daily, paired):
    missing_dates = daily.loc[daily.unresolved_pairs.gt(0), "date_id"].tolist()
    issued = daily["flags"].gt(0)
    unavailable_weight = float((daily.loc[issued, "unresolved_pairs"] / daily.loc[issued, "flags"]).sum())
    metrics = {}
    for col in VALUE_COLUMNS:
        values = daily[f"gain_{col}"].dropna()
        known = float(daily[f"known_equal_flag_{col}"].sum())
        metrics[col] = {"equal_session_mean_on_dates_with_priced_pairs": mean(values),
                        "positive_dates": int(values.gt(0).sum()), "negative_dates": int(values.lt(0).sum()),
                        "zero_gain_dates": int(values.eq(0).sum()),
                        "all_flagged_dates_mean": known / int(issued.sum()) if issued.any() and not unavailable_weight else None,
                        "known_equal_flag_weighted_subtotal_bps": known,
                        "mean_missing_matched_pair_gain_bps_to_breakeven": -known / unavailable_weight
                        if unavailable_weight else None}
    return {"scheduled_sessions": len(daily), "flagged_sessions": int(issued.sum()),
            "sessions_with_priced_pairs": int(daily.both_priced.gt(0).sum()), "unresolved_date_ids": missing_dates,
            "flags": int(daily["flags"].sum()), "priced_30": int(daily.priced30.sum()),
            "priced_90": int(daily.priced90.sum()), "priced_pairs": int(daily.both_priced.sum()),
            "unknown_pairs": int(daily.unresolved_pairs.sum()), "unresolved_equal_flag_weight": unavailable_weight,
            "missing_entries": int(paired.status.eq("entry_unknown").sum()),
            "missing_exits_30": int(paired.status.eq("exit_unknown").sum()),
            "missing_exits_90": int(paired.status90.eq("exit_unknown").sum()), **metrics}


def matched_strata(paired):
    rows = []
    for (year, side), group in paired.groupby(["year", "side"], sort=True):
        complete = group[group.both_priced]
        normal = complete.groupby("date_id")["gain_net_bps"].mean()
        stress = complete.groupby("date_id")["gain_stress_bps"].mean()
        rows.append({"year": year, "side": side, "flags": len(group), "priced_pairs": len(complete),
                     "unknown_pairs": len(group) - len(complete), "represented_sessions": len(normal),
                     "equal_session_normal_gain_bps": mean(normal), "equal_session_stress_gain_bps": mean(stress)})
    return rows


def paired_coverage(sessions, column, left, right):
    wide = sessions.pivot(index="date_id", columns="policy", values=column)
    known = sessions.pivot(index="date_id", columns="policy", values=f"known_{column}")
    values = wide[left] - wide[right]
    unknown = values.isna()
    known_delta = float((known[left] - known[right]).sum())
    return {"scheduled_sessions": len(values), "paired_complete_sessions": int((~unknown).sum()),
            "unresolved_date_ids": values.index[unknown].tolist(),
            "full_schedule_known_delta_subtotal_bps": known_delta,
            "all_scheduled_mean_delta_bps": mean(values) if not unknown.any() else None,
            "mean_unresolved_delta_residual_bps_to_breakeven": -known_delta / int(unknown.sum()) if unknown.any() else None}


def comparisons(sessions, matched, parent_interval):
    families = {}
    taylor = matched[matched.gate.eq("taylor")].set_index("date_id")
    for col in VALUE_COLUMNS:
        books = sessions.pivot(index="date_id", columns="policy", values=col)
        vectors = {MATCH_NAME: taylor[f"gain_{col}"]}
        vectors.update({label: books[left] - books[right] for label, (left, right) in PAIR_NAMES.items()})
        # The inherited method supplies the exact anchor, RNG, multiplier draw and interval statistic.
        intervals = parent_interval(vectors)
        results = {}
        for entry in intervals.to_dict(orient="records"):
            name = entry.pop("comparator")
            accessible = vectors[name].dropna()
            record = {field: (None if pd.isna(value) else value) for field, value in entry.items()}
            record["unit"] = "bp per matched trade, equal session weighting" if name == MATCH_NAME else "bp per paired session"
            if name == MATCH_NAME:
                record.update(flagged_sessions=int(taylor["flags"].gt(0).sum()),
                              priced_pairs=int(taylor.both_priced.sum()),
                              unknown_pairs=int(taylor.unresolved_pairs.sum()),
                              unresolved_date_ids=taylor.index[taylor.unresolved_pairs.gt(0)].tolist())
            else:
                record.update(paired_coverage(sessions, col, *PAIR_NAMES[name]))
            if len(accessible) and len(accessible.unique()) == 1 and accessible.iloc[0] != 0:
                record.update(low=None, high=None, interval_status="no_variation_for_nonzero_contrast")
            results[name] = record
        families[col] = results
    return families


def calculate(calls, marks, parent_interval):
    grid = session_grid(calls)
    daily, order_books = zip(*(replay_book(grid, marks, gate, horizon) for gate in GATES for horizon in HORIZONS),
                             replay_book(grid, marks, "cash", None), strict=True)
    sessions = pd.concat(daily, ignore_index=True)
    orders = pd.concat([orders for orders in order_books if len(orders)], ignore_index=True) if any(map(len, order_books)) else order_books[0]
    matched_rows, comparisons_by_gate = zip(*(same_fill_daily(grid, marks, gate) for gate in GATES), strict=True)
    matched = pd.concat(matched_rows, ignore_index=True)
    families = comparisons(sessions, matched, parent_interval)
    period_results = {}
    for period in ("pooled", 2019, 2020, 2021):
        row = {"books": {}, "identical_fill": {}}
        for name, sd in sessions.groupby("policy", sort=True):
            od = orders[orders.policy == name]
            if period != "pooled":
                sd, od = sd[sd.year == period], od[od.year == period]
            row["books"][name] = describe_book(sd, od)
        for gate, paired, md in zip(GATES, comparisons_by_gate, matched_rows, strict=True):
            if period != "pooled":
                paired, md = paired[paired.year == period], md[md.year == period]
            row["identical_fill"][gate] = describe_matched(md, paired)
        period_results[str(period)] = row

    normal = families["net_bps"]
    stress = families["stress_bps"]
    checks = {"positive_joint_normal_lower_limits": all(row["low"] is not None and row["low"] > 0 for row in normal.values()),
              "positive_stress_point_gains": all(row["mean"] is not None and row["mean"] > 0 for row in stress.values()),
              "primary_payoffs_resolved": not any(row["unresolved_date_ids"] for row in normal.values())}
    report = {"scheduled_sessions": len(grid), "scheduled_clocks": len(calls), "common_clocks_per_session": 59,
              "first_half_hour_eligible_clocks": int((calls.eligible & calls.half_hour.eq(0)).sum()),
              "first_half_hour_eligible_with_nonfinite_vol": int((calls.eligible & calls.half_hour.eq(0) & ~np.isfinite(calls.log_vol)).sum()),
              "other_eligible_with_nonfinite_vol": int((calls.eligible & calls.half_hour.ne(0) & ~np.isfinite(calls.log_vol)).sum()),
              "parent_timestamp_hash_breaks_earlier_volatility_ties": True,
              "families": families, "periods": period_results,
              "orders_by_side_time_and_year": {name: book_strata(marks, orders[orders.policy == name], name)
                                               for name in sessions.policy.unique()},
              "identical_fill_by_side_year": {gate: matched_strata(paired) for gate, paired in zip(GATES, comparisons_by_gate, strict=True)},
              "holding_time_numeric_gate": {"pass": all(checks.values()), **checks}}
    return report, sessions, orders, matched


def main():
    if RESULTS.exists():
        verify(RESULTS)
        print(f"Verified {RESULTS.name} {sha(RESULTS)}", flush=True)
        return
    if any(path.exists() for path in OUTPUTS):
        raise FileExistsError("Economic output exists without a results seal")
    call_hash = sha(CALL_LOCK)
    verify(CALL_LOCK)
    method = verify(METHOD)
    if method["sources"] != source_declarations():
        raise ValueError("Current source declarations differ from locked method")
    calls = pd.read_parquet(CALLS, use_threads=False)
    if (len(calls) != 43_129 or calls.date_id.nunique() != 731 or set(calls.year) != {2019, 2020, 2021}
            or calls.date_id.max() > LAST_DATE or not (calls.t + 91 < calls.session_end).all()):
        raise ValueError("Frozen economic call roster is not the registered grid")
    check(CALL_LOCK, call_hash)
    marks, recorded_source = marks_and_parity(calls, method["sources"])
    report, sessions, orders, matched = calculate(calls, marks, parent_module("grade").interval)
    recorded_source["legacy_30_minute_orders"] = legacy_orders(calls, orders, method["sources"])
    verify(METHOD)
    verify(CALL_LOCK)
    check(CALL_LOCK, call_hash)
    json_out(REPORT, report)
    json_out(SOURCE, recorded_source)
    for path, frame in ((MARKS, marks), (ORDERS, orders), (SESSIONS, sessions), (MATCHED, matched)):
        parquet_out(path, frame)
    seal(RESULTS, [METHOD, CALL_LOCK, CALLS, ACTIVITY, *OUTPUTS], mark_rows=len(marks), order_rows=len(orders),
         session_rows=len(sessions), matched_session_rows=len(matched), primary_comparisons=4, reserve_price_bodies_opened=0)
    verify(RESULTS)
    print(f"Sealed {RESULTS.name} {sha(RESULTS)}", flush=True)


if __name__ == "__main__":
    main()
