"""Rebuild the constrained books and clustered USTech payoff contrasts."""

from collections import Counter

import numpy as np
import pandas as pd

BOOKS = ("cash", "full_break", "common_break", "score", "ordinary")
ADMISSION = {"common_break": "common", "score": "score_admits", "ordinary": "ordinary_admits"}
CONTRASTS = (("cash", "session"), ("common_break", "session"), ("ordinary", "session"), ("ordinary", "priced"))
REFERENCE_CONTRASTS = (("full_break", "session"), ("full_break", "priced"))
UNKNOWN_LIMITS = (10, 25, 50, 100)
FIRST_DAY = (pd.Timestamp("2018-01-01") - pd.Timestamp("1970-01-01")).days


def construct_books(watches, outcomes):
    cols = ["pid", "open_minute", "close_minute", *ADMISSION.values()]
    merged = outcomes.loc[outcomes.year.ge(2018)].merge(
        watches.loc[watches.year.ge(2018), cols], on="pid", validate="one_to_one",
    ).sort_values(["date_id", "decision", "pid"]).reset_index(drop=True)
    assert len(merged) == 4148
    merged["release"] = merged.open_minute + merged.release_i
    assert merged.loc[merged.status.isin([2, 3]), "release"].eq(
        merged.loc[merged.status.isin([2, 3]), "close_minute"] - 1
    ).all()
    books = {}
    for policy in BOOKS:
        frame = merged.copy()
        frame["admitted"] = True if policy == "full_break" else False if policy == "cash" else frame[ADMISSION[policy]]
        states, blocker, equality = [], [], []
        session, active_pid, release = -1, -1, -1
        for watch in frame.itertuples(index=False):
            if watch.date_id != session:
                session, active_pid, release = watch.date_id, -1, -1
            is_blocked = watch.admitted and watch.decision <= release
            blocker.append(active_pid if is_blocked else -1)
            equality.append(bool(is_blocked and watch.decision == release))
            if not watch.admitted:
                states.append("gate_pass" if watch.common or policy == "cash" else "outside_common")
                continue
            if is_blocked:
                states.append("capacity_blocked")
                continue
            states.append(("nonfill", "priced", "exit_unresolved", "entry_unresolved")[watch.status])
            active_pid, release = watch.pid, watch.release
        frame["state"] = states
        frame["blocker_pid"] = blocker
        frame["release_at_decision"] = equality
        frame["issued"] = frame.admitted & frame.blocker_pid.eq(-1)
        assert frame.issued.eq(frame.state.isin(["nonfill", "priced", "exit_unresolved", "entry_unresolved"])).all()
        books[policy] = frame
    return books


def daily_books(books, sessions):
    days = sessions.loc[sessions.year.ge(2018), ["date_id", "year", "session"]].sort_values("date_id")
    result = {}
    for policy, book in books.items():
        available = book.assign(
            missing_entry=book.state.eq("entry_unresolved"),
            missing_exit=book.state.eq("exit_unresolved"),
            nonfill=book.state.eq("nonfill"),
            priced=book.state.eq("priced"),
            blocked=book.state.eq("capacity_blocked"),
        )
        for money in ("gross", "net", "stress"):
            available[money] = available[money].where(available.priced, 0)
        totals = available.groupby("date_id")[
            ["admitted", "issued", "priced", "missing_entry", "missing_exit", "nonfill", "blocked",
             "gross", "net", "stress"]
        ].sum()
        frame = days.merge(totals, left_on="date_id", right_index=True, how="left", validate="one_to_one")
        frame.loc[:, totals.columns] = frame.loc[:, totals.columns].fillna(0)
        result[policy] = frame
    return result


def summarize(books, daily):
    rows = []
    for policy, frame in daily.items():
        for year, day in [("all", frame), *frame.groupby("year"), ("ex2020", frame.loc[frame.year.ne(2020)])]:
            watches = books[policy].loc[books[policy].date_id.isin(day.date_id)]
            priced = watches.loc[watches.state.eq("priced")]
            missing = int(day.missing_entry.sum() + day.missing_exit.sum())
            row = {
                "book": policy, "year": year, "scheduled_sessions": len(day), "watches": len(watches),
                "gate_admitted": int(day.admitted.sum()), "issued": int(day.issued.sum()),
                "known_nonfills": int(day.nonfill.sum()), "priced": len(priced),
                "unresolved_entry": int(day.missing_entry.sum()), "unresolved_exit": int(day.missing_exit.sum()),
                "unresolved": missing, "sessions_with_unresolved": int(day.missing_entry.add(day.missing_exit).gt(0).sum()),
                "capacity_blocked": int(day.blocked.sum()), "at_release_capacity_blocked": int(watches.release_at_decision.sum()),
                "sessions_with_issued": int(day.issued.gt(0).sum()),
                "sessions_without_issued": int(day.issued.eq(0).sum()),
            }
            for name in ("gross", "net", "stress"):
                row[f"known_{name}_per_session"] = float(day[name].mean())
                row[f"{name}_per_priced"] = float(priced[name].mean()) if len(priced) else None
            for name in ("net", "stress"):
                winners = priced.loc[priced[name].gt(0), name]
                losers = priced.loc[priced[name].lt(0), name]
                row.update({
                    f"{name}_wins": len(winners), f"{name}_losses": len(losers),
                    f"{name}_flats": int(priced[name].eq(0).sum()),
                    f"{name}_mean_winner": mean_or_none(winners), f"{name}_mean_loser": mean_or_none(losers),
                    f"{name}_profit_factor": float(-winners.sum() / losers.sum()) if len(losers) else None,
                })
            for reason in (2, 3, 4):
                row[f"priced_reason_{reason}"] = int(priced.reason.eq(reason).sum())
            row["median_priced_holding_minutes"] = mean_or_none(priced.release_i - priced.entry_i, median=True)
            rows.append(row)
    return rows


def mean_or_none(values, median=False):
    if not len(values):
        return None
    return float(values.median() if median else values.mean())


def capacity_changes(books):
    counts, examples = [], []
    for alternative, baseline in (
        ("common_break", "full_break"), ("score", "full_break"), ("score", "common_break"),
        ("ordinary", "full_break"), ("ordinary", "common_break"), ("score", "ordinary"),
    ):
        after, before = books[alternative], books[baseline]
        assert after.pid.equals(before.pid)
        rescued = after.issued & before.state.eq("capacity_blocked")
        only_after = after.issued & ~before.issued
        only_before = before.issued & ~after.issued
        counts.append({
            "alternative": alternative, "baseline": baseline,
            "shared_issued": int((after.issued & before.issued).sum()),
            "alternative_only_issued": int(only_after.sum()), "baseline_only_issued": int(only_before.sum()),
            "alternative_issued_after_baseline_capacity_block": int(rescued.sum()),
            "alternative_priced_after_baseline_capacity_block": int((rescued & after.state.eq("priced")).sum()),
        })
        for index in after.index[rescued][:3]:
            examples.append({
                "alternative": alternative, "baseline": baseline, "pid": int(after.at[index, "pid"]),
                "date_id": int(after.at[index, "date_id"]), "decision": int(after.at[index, "decision"]),
                "baseline_blocker_pid": int(before.at[index, "blocker_pid"]), "settlement": after.at[index, "state"],
            })
    return counts, examples


def estimate(daily, policy, field, unit, keep):
    day = daily[policy].loc[keep]
    elapsed = (day.date_id - FIRST_DAY) // 28
    cashflow = day[field].to_numpy()
    if unit == "priced":
        exposure = day.priced.to_numpy(dtype=float)
    else:
        exposure = np.ones(len(cashflow))
    point = cashflow.sum() / exposure.sum()
    by_block = pd.DataFrame({"block": elapsed, "residual": cashflow - exposure * point}).groupby("block").sum()
    return float(point), by_block.residual / exposure.sum()


def unknown_paths(books, policy):
    book = books[policy]
    picked = book.loc[book.state.isin(["exit_unresolved", "entry_unresolved"])]
    return {int(row.pid): (int(row.date_id), row.state) for row in picked.itertuples(index=False)}


def calculate_contrasts(books, daily, field):
    num_blocks = int((daily["score"].date_id.max() - FIRST_DAY) // 28) + 1
    calendar_blocks = (daily["score"].date_id - FIRST_DAY) // 28
    active_blocks = int(calendar_blocks.nunique())
    scale = np.sqrt(active_blocks / (active_blocks - 1))
    keep_all = np.ones(len(daily["score"]), dtype=bool)
    score_unknown = unknown_paths(books, "score")
    rows, matrix, unknown_detail = [], [], []
    for control, unit in (*CONTRASTS, *REFERENCE_CONTRASTS):
        peer_unknown = unknown_paths(books, control)
        base, base_blocks = estimate(daily, "score", field, unit, keep_all)
        peer, peer_blocks = estimate(daily, control, field, unit, keep_all)
        influence = scale * base_blocks.sub(peer_blocks, fill_value=0).reindex(range(num_blocks), fill_value=0)
        if (control, unit) in CONTRASTS:
            matrix.append(influence.to_numpy())
        denominator = {
            policy: int(daily[policy].priced.sum()) if unit == "priced" else len(daily[policy])
            for policy in ("score", control)
        }
        total_unknown_weight = 0.
        unequal_unknown_days = set()
        num_nonzero_coefficients = 0
        identities = sorted(set(score_unknown).union(peer_unknown))
        for pid in identities:
            coefficient = (1 / denominator["score"] if pid in score_unknown else 0.) - (
                1 / denominator[control] if pid in peer_unknown else 0.
            )
            if pid in score_unknown and pid in peer_unknown:
                assert score_unknown[pid] == peer_unknown[pid]
            day, state = (score_unknown | peer_unknown)[pid]
            if coefficient != 0:
                unequal_unknown_days.add(day)
                num_nonzero_coefficients += 1
            total_unknown_weight += abs(coefficient)
            unknown_detail.append({"cost": field, "control": control, "unit": unit, "pid": pid, "date_id": day,
                                   "state": state, "score_unresolved": pid in score_unknown,
                                   "control_unresolved": pid in peer_unknown, "coefficient": coefficient})
        dates = daily["score"].date_id
        compatible = ~dates.isin(unequal_unknown_days)
        incomplete_days = {day for day, _ in (score_unknown | peer_unknown).values()}
        complete = ~dates.isin(incomplete_days)
        joint_base = estimate(daily, "score", field, unit, complete)[0]
        joint_peer = estimate(daily, control, field, unit, complete)[0]
        cancellation_base = estimate(daily, "score", field, unit, compatible)[0]
        cancellation_peer = estimate(daily, control, field, unit, compatible)[0]
        contrast = base - peer
        row = {
            "cost": field, "control": control, "unit": unit, "score": base, "control_value": peer,
            "known_difference": contrast, "scheduled_sessions": len(keep_all),
            "jointly_complete_sessions": int(complete.sum()), "jointly_complete_difference": joint_base - joint_peer,
            "complete_or_unknowns_cancel_sessions": int(compatible.sum()),
            "complete_or_unknowns_cancel_difference": cancellation_base - cancellation_peer,
            "score_priced_denominator": denominator["score"] if unit == "priced" else None,
            "control_priced_denominator": denominator[control] if unit == "priced" else None,
            "score_unknown": len(score_unknown), "control_unknown": len(peer_unknown),
            "shared_unknown": len(set(score_unknown).intersection(peer_unknown)),
            "unknown_with_nonzero_coefficient": num_nonzero_coefficients,
            "total_absolute_unresolved_weight": total_unknown_weight,
            "has_unbounded_missing_dependence": total_unknown_weight != 0,
            "symmetric_missing_bound_to_flip_point": abs(contrast) / total_unknown_weight if total_unknown_weight else None,
        }
        for limit in UNKNOWN_LIMITS:
            row[f"payoff_abs_{limit}bp_low"] = contrast - limit * total_unknown_weight
            row[f"payoff_abs_{limit}bp_high"] = contrast + limit * total_unknown_weight
        rows.append(row)
    influences = np.asarray(matrix)
    stderr = np.linalg.norm(influences, axis=1)
    # The same seeded draws preserve cross-policy and cross-endpoint dependence.
    draws = np.random.default_rng(291129).choice([-1, 1], size=(8192, num_blocks))
    studentized = np.divide(influences, stderr[:, None], where=stderr[:, None] != 0,
                            out=np.zeros_like(influences))
    extremes = np.max(np.abs(draws @ studentized.T), axis=1)
    critical = float(np.quantile(extremes, .95, method="higher"))
    for row, standard_error in zip(rows[:len(CONTRASTS)], stderr, strict=True):
        point = row["known_difference"]
        row.update(standard_error=float(standard_error),
                   simultaneous_lower=float(point - critical * standard_error),
                   simultaneous_upper=float(point + critical * standard_error))
        for limit in UNKNOWN_LIMITS:
            row[f"simultaneous_low_at_payoff_abs_{limit}bp"] = row["simultaneous_lower"] - (
                limit * row["total_absolute_unresolved_weight"]
            )
    settings = {"draws": 8192, "calendar_blocks": num_blocks, "occupied_calendar_blocks": active_blocks,
                "block_calendar_days": 28, "anchor": "2018-01-01", "seed": 291129,
                "simultaneous_quantile": 0.95, "max_abs_t_critical": critical}
    return rows, settings, unknown_detail


def state_counts(books):
    return {name: dict(Counter(book.state)) for name, book in books.items()}
