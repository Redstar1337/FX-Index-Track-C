"""Replay the unchanged fixed-break action and evaluate the five locked books."""

import sys

import break_sources as s
from break_decisions import BOOKS, FIRST_DAY, LAST_DAY, YEARS, select
import numpy as np
import pandas as pd

IDENTITY = ["pid", "date_id", "year", "decision", "open_minute", "side"]
MARKS = ["status", "reason", "entry_i", "release_i", "entry_px", "exit_px", "stop_px", "risk_px", "gross", "net", "stress"]
COSTS = {"normal": "net", "stress": "stress"}
PRIMARY = [("cash", "session"), ("common_break", "session"), ("ordinary", "session"), ("ordinary", "priced_trade")]
REFERENCE = [("full_break", "session"), ("full_break", "priced_trade")]
BOUND_SCENARIOS = (10, 25, 50, 100)
BLOCK_SIZE = 28
REPETITIONS = 8192
SEED = 291129


def settled_breaks():
    """Read only after the sealed decision file and method have been verified."""
    lock = s.verify_seal("DECISION_LOCK.json")
    s.verify_seal("METHOD_LOCK.json")
    refs = s.read_json(s.HERE / "SOURCE_BINDINGS.json")
    marks_hash = refs["settlement_expected_unread"][s.SETTLEMENT]
    s.require_hash(s.LANE / s.SETTLEMENT, marks_hash)
    watches = pd.read_parquet(s.HERE / "DEVELOPMENT_WATCH_GATES.parquet")
    days = pd.read_parquet(s.HERE / "SESSIONS.parquet")
    marks = select(s.SETTLEMENT, [*IDENTITY, *MARKS],
                   [("route_id", "==", 0), ("year", ">=", 2018), ("year", "<=", 2021)])
    assert marks.date_id.between(FIRST_DAY, LAST_DAY).all()
    assert len(marks) == len(watches) == lock["watch_records"]
    frame = watches.merge(marks, on=IDENTITY, validate="one_to_one", how="inner")
    assert len(frame) == len(watches) and frame.decision.is_monotonic_increasing
    assert frame.status.isin([0, 1, 2, 3]).all()
    assert frame.net.isna().eq(frame.status.isin([2, 3])).all()
    assert frame.stress.isna().eq(frame.net.isna()).all()
    assert frame.loc[frame.status.eq(0), ["net", "stress"]].eq(0.).all().all()
    assert (frame.open_minute + frame.entry_i).eq(frame.decision + 1).all()
    assert frame.release_i.eq(np.floor(frame.release_i)).all()
    release = frame.open_minute + frame.release_i
    frame["release_minute"] = np.where(frame.net.notna() & frame.release_i.ge(0), release, frame.close_minute - 1).astype(int)
    assert frame.release_minute.ge(frame.decision + 1).all()
    assert frame.release_minute.lt(frame.close_minute).all()
    return frame, days, marks_hash


def check_costs(frame):
    priced = frame.loc[frame.status.eq(1)]
    signed = priced.side.to_numpy()
    entry = priced.entry_px.to_numpy()
    exit_price = priced.exit_px.to_numpy()
    assert np.isfinite(entry).all() and np.isfinite(exit_price).all()
    delta = signed * (exit_price - entry)
    fee = 1.22 / 2.
    stress_extra = .125
    reconstructed = {"gross": 1e4 * delta / entry,
                     "net": 1e4 * (delta - fee) / entry,
                     "stress": 1e4 * (delta - fee - 2 * stress_extra) / (entry + signed * stress_extra)}
    errors = {key: float(np.max(np.abs(priced[key] - value))) for key, value in reconstructed.items()}
    for key, value in reconstructed.items():
        np.testing.assert_allclose(priced[key], value, rtol=0., atol=2e-10)
    return errors


def replay(frame, book):
    eligible = frame[book].to_numpy(bool)
    issued = np.zeros(len(eligible), dtype=bool)
    open_through = -1
    previous_day = -1
    for i, watch in enumerate(frame.itertuples(index=False)):
        if watch.date_id != previous_day:
            previous_day = watch.date_id
            open_through = -1
        if eligible[i] and watch.decision > open_through:
            issued[i] = True
            open_through = watch.release_minute
    out = frame[[*IDENTITY, "clock_status"]].copy()
    out["book"] = book
    out["gated_in"] = eligible
    out["issued"] = issued
    out["capacity_blocked"] = eligible & ~issued
    out["priced"] = issued & frame.status.eq(1)
    out["known_nonfill"] = issued & frame.status.eq(0)
    out["unknown"] = issued & frame.status.isin([2, 3])
    assert (out.priced.astype(int) + out.known_nonfill.astype(int) + out.unknown.astype(int)).eq(out.issued).all()
    for key in [*MARKS, "release_minute"]:
        out[key] = frame[key].where(issued)
    return out


def day_book(book, days):
    totals = book.groupby("date_id").agg({
        "gated_in": "sum", "issued": "sum", "capacity_blocked": "sum", "priced": "sum",
        "known_nonfill": "sum", "unknown": "sum", "gross": "sum", "net": "sum", "stress": "sum",
    })
    out = days[["date_id", "year"]].merge(totals.reset_index(), on="date_id", how="left", validate="one_to_one")
    out = out.fillna(0)
    counts = ["gated_in", "issued", "capacity_blocked", "priced", "known_nonfill", "unknown"]
    out[counts] = out[counts].astype(int)
    out["book"] = book.book.iloc[0]
    return out


def periods(table):
    return [("all", table), *table.groupby("year", sort=True), ("ex2020", table.loc[table.year.ne(2020)])]


def trade_summary(book, days):
    rows = []
    for period, sub_days in periods(days):
        part = book.loc[book.date_id.isin(sub_days.date_id)]
        traded = part.loc[part.priced]
        for cost, field in COSTS.items():
            values = traded[field].to_numpy(float)
            n = len(values)
            pos, neg = values[values > 0.], values[values < 0.]
            rows.append({
                "period": period, "book": part.book.iloc[0], "cost": cost, "scheduled_sessions": len(sub_days),
                "original_watches": len(part), "gated_in": int(part.gated_in.sum()),
                "capacity_blocked": int(part.capacity_blocked.sum()), "issued": int(part.issued.sum()),
                "priced": n, "known_nonfill": int(part.known_nonfill.sum()), "unresolved": int(part.unknown.sum()),
                "unresolved_entry": int(part.status.eq(3).sum()), "unresolved_exit": int(part.status.eq(2).sum()),
                "sessions_with_no_instruction": int(sub_days.issued.eq(0).sum()),
                "sessions_with_unresolved_instruction": int(sub_days.unknown.gt(0).sum()),
                "priced_wins": len(pos), "priced_losses": len(neg), "priced_flat": int((values == 0.).sum()),
                "priced_win_fraction": len(pos) / n if n else None,
                "average_winner_bps": pos.mean() if len(pos) else None,
                "average_loser_bps": neg.mean() if len(neg) else None,
                "win_loss_size_ratio": pos.mean() / -neg.mean() if len(pos) and len(neg) else None,
                "profit_factor_priced": pos.sum() / -neg.sum() if len(neg) else None,
                "known_subtotal_bps": values.sum(),
                "known_bps_per_scheduled_session": values.sum() / len(sub_days),
                "expectancy_bps_per_priced_trade": values.mean() if n else None,
                "median_completed_trade_minutes": (traded.release_i - traded.entry_i).median() if n else None,
                "priced_stop_gap": int(traded.reason.eq(2).sum()), "priced_stop_next_open": int(traded.reason.eq(3).sum()),
                "priced_session_flatten": int(traded.reason.eq(4).sum()),
            })
    return rows


def verify_original(rows):
    archive = pd.read_csv(s.LANE / s.ECONOMICS, dtype={"period": str})
    subset = archive.query("market == 'USTech' and frame == 5 and policy == 'break' and "
                           "accounting == 'one_position' and side == 'both'").set_index("period")
    facts = []
    for row in (r for r in rows if r["book"] == "full_break"):
        ref = subset.loc[str(row["period"])]
        for ours, historical in (("scheduled_sessions", "sessions"), ("original_watches", "parents"), ("issued", "instructions"),
                                 ("priced", "priced_fills"), ("known_nonfill", "known_nonfills"), ("unresolved", "unresolved")):
            assert row[ours] == ref[historical], (row["period"], ours)
        cost_col = "known_net_bps_per_session" if row["cost"] == "normal" else "known_stress_bps_per_session"
        gap = abs(row["known_bps_per_scheduled_session"] - ref[cost_col])
        assert gap < 1e-12
        if row["cost"] == "normal":
            assert abs(row["expectancy_bps_per_priced_trade"] - ref["net_bps_per_priced"]) < 1e-12
        facts.append({"period": str(row["period"]), "cost": row["cost"],
                      "absolute_error_bps_per_session": float(gap), "all_counts_equal": True})
    return facts


def capacity_changes(books):
    rows = []
    for book in ("common_break", "score", "ordinary"):
        comparators = ("full_break",) if book == "common_break" else ("full_break", "common_break", "ordinary")
        for control in (name for name in comparators if name != book):
            a, b = books[book], books[control]
            for period, subset in periods(a):
                x, y = subset, b.loc[subset.index]
                freed = x.issued & y.capacity_blocked
                skipped = y.issued & ~x.gated_in
                displaced = y.issued & x.capacity_blocked
                rows.append({"period": period, "book": book, "control": control,
                             "issued_by_both": int((x.issued & y.issued).sum()),
                             "issued_only_by_book": int((x.issued & ~y.issued).sum()),
                             "issued_only_by_control": int((y.issued & ~x.issued).sum()),
                             "book_freed_capacity_instructions": int(freed.sum()),
                             "book_freed_capacity_priced_trades": int((freed & x.priced).sum()),
                             "book_freed_capacity_known_net_bps": x.loc[freed, "net"].sum(),
                             "book_freed_capacity_known_stress_bps": x.loc[freed, "stress"].sum(),
                             "book_freed_capacity_unresolved": int((freed & x.unknown).sum()),
                             "control_instruction_rejected_by_book_gate": int(skipped.sum()),
                             "control_instruction_blocked_by_book_capacity": int(displaced.sum())})
    return pd.DataFrame(rows)


def endpoint(a, b, field, unit):
    if unit == "session":
        return float((a[field] - b[field]).sum() / len(a))
    na, nb = int(a.priced.sum()), int(b.priced.sum())
    if not na or not nb:
        return None
    return float(a[field].sum() / na - b[field].sum() / nb)


def influence(a, b, field, unit, bins, n_block):
    aggregate = lambda x: np.bincount(bins, weights=x, minlength=n_block)
    point = endpoint(a, b, field, unit)
    if unit == "session":
        n = len(a)
        return aggregate(a[field] - b[field] - point) / n
    n_a, n_b = a.priced.sum(), b.priced.sum()
    r_a, r_b = a[field].sum() / n_a, b[field].sum() / n_b
    return aggregate(a[field] - r_a * a.priced) / n_a - aggregate(b[field] - r_b * b.priced) / n_b


def cashflow_and_missing(left, right, days, field, unit):
    # A fixed-break instruction with the same pid has identical settlement in either book.
    assert np.array_equal(left.pid, right.pid)
    a, b = left.priced, right.priced
    shared = a & b
    a_only, b_only = a & ~b, b & ~a
    if unit == "session":
        wa = wb = 1. / len(days)
    else:
        wa, wb = 1. / a.sum(), 1. / b.sum()
    shared_sum = float(left.loc[shared, field].sum())
    np.testing.assert_allclose(left.loc[shared, field], right.loc[shared, field], rtol=0., atol=0.)
    identity = (wa * left.loc[a_only, field].sum() - wb * right.loc[b_only, field].sum()
                + (wa - wb) * shared_sum)
    ua, ub = left.unknown, right.unknown
    ix = ua | ub
    diff = wa * ua[ix].astype(float) - wb * ub[ix].astype(float)
    l1 = float(abs(diff).sum())
    unknown = left.loc[ix, ["pid", "date_id", "year", "decision"]].copy()
    unknown["in_score"] = ua[ix]
    unknown["in_control"] = ub[ix]
    unknown["status"] = left.status.where(ua, right.status)[ix].astype(int)
    unknown["coefficient"] = diff
    return {
        "shared_priced": int(shared.sum()), "score_only_priced": int(a_only.sum()), "control_only_priced": int(b_only.sum()),
        "shared_priced_bps": shared_sum,
        "score_only_known_bps": float(left.loc[a_only, field].sum()),
        "control_only_known_bps": float(right.loc[b_only, field].sum()),
        "known_cashflow_identity_bps": float(identity),
        "score_unknown": int(ua.sum()), "control_unknown": int(ub.sum()),
        "shared_unknown": int((ua & ub).sum()), "unknown_with_nonzero_coefficient": int(diff.ne(0.).sum()),
        "unknown_l1_coefficient": l1, "full_roster_payoff_point_identified": l1 == 0.,
    }, unknown


def comparisons(books, daily, days):
    bins = (days.date_id.to_numpy(int) - FIRST_DAY) // BLOCK_SIZE
    n_block = (LAST_DAY - FIRST_DAY) // BLOCK_SIZE + 1
    occupied = len(np.unique(bins))
    assert occupied > 1
    correction = np.sqrt(occupied / (occupied - 1))
    rng = np.random.default_rng(SEED)
    draws = rng.choice([-1, 1], size=(REPETITIONS, n_block))
    all_rows, yearly, unknown_tables, critical_by_cost = [], [], [], {}
    for cost, field in COSTS.items():
        rows, directions = [], []
        for control, unit in [*PRIMARY, *REFERENCE]:
            a, b = daily["score"], daily[control]
            known = endpoint(a, b, field, unit)
            assert known is not None
            id_info, unknown = cashflow_and_missing(books["score"], books[control], days, field, unit)
            np.testing.assert_allclose(known, id_info["known_cashflow_identity_bps"], rtol=0., atol=1e-13)
            unknown_tables.append(unknown.assign(cost=cost, control=control, denominator=unit))
            jointly_complete = a.unknown.eq(0) & b.unknown.eq(0)
            complete = endpoint(a[jointly_complete], b[jointly_complete], field, unit)
            primary = (control, unit) in PRIMARY
            weight = id_info["unknown_l1_coefficient"]
            rows.append({
                "cost": cost, "control": control, "denominator": unit,
                "family": "stress_gate" if primary and cost == "stress" else ("normal_readback" if primary else "full_clock_reference"),
                "scheduled_sessions": len(a), "score_priced": int(a.priced.sum()), "control_priced": int(b.priced.sum()),
                "known_gain_bps": known, "jointly_complete_sessions": int(jointly_complete.sum()),
                "jointly_complete_gain_bps": complete,
                "jointly_complete_score_priced": int(a.loc[jointly_complete, "priced"].sum()),
                "jointly_complete_control_priced": int(b.loc[jointly_complete, "priced"].sum()),
                "per_unknown_abs_bps_to_flip_known_point": abs(known) / weight if weight else None,
                **id_info,
                **{f"payoff_abs_{level}bp_{name}": known + sign * level * weight
                   for level in BOUND_SCENARIOS for name, sign in (("low", -1), ("high", 1))},
            })
            if primary:
                directions.append(influence(a, b, field, unit, bins, n_block) * correction)
            for year in YEARS:
                mask = a.year.eq(year)
                d = mask & jointly_complete
                yearly.append({"cost": cost, "control": control, "denominator": unit, "year": year,
                               "scheduled_sessions": int(mask.sum()), "jointly_complete_sessions": int(d.sum()),
                               "score_priced": int(a.loc[mask, "priced"].sum()),
                               "control_priced": int(b.loc[mask, "priced"].sum()),
                               "score_unresolved": int(a.loc[mask, "unknown"].sum()),
                               "control_unresolved": int(b.loc[mask, "unknown"].sum()),
                               "known_gain_bps": endpoint(a[mask], b[mask], field, unit),
                               "jointly_complete_gain_bps": endpoint(a[d], b[d], field, unit)})
        directions = np.vstack(directions)
        errors = np.linalg.norm(directions, axis=1)
        student = np.divide(directions, errors[:, None], out=np.zeros_like(directions), where=errors[:, None] > 1e-14)
        maxima = np.abs(draws @ student.T).max(axis=1)
        critical = float(np.quantile(maxima, .95, method="higher"))
        critical_by_cost[cost] = critical
        for i, (row, error) in enumerate(zip(rows, errors, strict=False)):
            assert (row["control"], row["denominator"]) == PRIMARY[i]
            margin = critical * float(error)
            row.update(standard_error_bps=float(error), simultaneous_low_bps=row["known_gain_bps"] - margin,
                       simultaneous_high_bps=row["known_gain_bps"] + margin)
            row.update({f"simultaneous_low_at_payoff_abs_{level}bp":
                        row["simultaneous_low_bps"] - level * row["unknown_l1_coefficient"]
                        for level in BOUND_SCENARIOS})
        all_rows.extend(rows)
    return pd.DataFrame(all_rows), pd.DataFrame(yearly), pd.concat(unknown_tables, ignore_index=True), {
        "block_origin": "2018-01-01", "last_scheduled_date": "2021-12-20", "block_calendar_days": BLOCK_SIZE,
        "blocks": n_block, "occupied_blocks": occupied, "multiplier_draws": REPETITIONS, "seed": SEED,
        "critical_95_high_quantile": critical_by_cost,
    }


def score():
    frame, days, marks_hash = settled_breaks()
    errors = check_costs(frame)
    books = {name: replay(frame, name) for name in BOOKS}
    daily = {name: day_book(book, days) for name, book in books.items()}
    rows = [row for name, book in books.items() for row in trade_summary(book, daily[name])]
    original = verify_original(rows)
    contrast, yearly, unknown, inference_info = comparisons(books, daily, days)
    primary = contrast.loc[contrast.family.eq("stress_gate")]
    assert len(primary) == len(PRIMARY)
    joint = bool(primary.simultaneous_low_bps.gt(0.).all())
    complete = bool(primary.full_roster_payoff_point_identified.all())
    disposition = "qualifies_for_further_research" if joint and complete else (
        "unresolved_outcomes_block_qualification" if joint else "stop_this_specification")
    s.write_parquet("BOOK_WATCH_AUDIT.parquet", pd.concat(books.values(), ignore_index=True))
    s.write_csv("DAILY_BOOKS.csv", pd.concat(daily.values(), ignore_index=True))
    s.write_csv("TRADE_SUMMARY.csv", pd.DataFrame(rows))
    s.write_csv("CAPACITY.csv", capacity_changes(books))
    s.write_csv("CONTRASTS.csv", contrast)
    s.write_csv("YEARLY_CONTRASTS.csv", yearly)
    s.write_csv("UNRESOLVED_COEFFICIENTS.csv", unknown)
    files = ("BOOK_WATCH_AUDIT.parquet", "DAILY_BOOKS.csv", "TRADE_SUMMARY.csv", "CAPACITY.csv",
             "CONTRASTS.csv", "YEARLY_CONTRASTS.csv", "UNRESOLVED_COEFFICIENTS.csv")
    s.write_json("VERIFICATION.json", {
        "archive_reconciliation": original, "archived_settlement_sha256": marks_hash,
        "route_id": 0, "settled_original_watch_count": len(frame), "scheduled_session_count": len(days),
        "absolute_max_bps_cost_reconstruction_error": errors, "paired_inference": inference_info,
        "primary_joint_lower_limits_all_positive": joint, "primary_full_roster_point_identified": complete,
        "disposition": disposition, "new_bracket_orders": 0, "raw_quote_bodies_opened": 0,
        "reserved_years_opened": 0, "filled_unresolved_payoffs": 0,
    })
    s.seal("SCORE_LOCK.json", ("DECISION_LOCK.json", "VERIFICATION.json", *files),
           disposition=disposition, archived_settlement_sha256=marks_hash)
    print(primary[["control", "denominator", "known_gain_bps", "simultaneous_low_bps", "simultaneous_high_bps"]].to_string(index=False))


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] == "score"
    score()
