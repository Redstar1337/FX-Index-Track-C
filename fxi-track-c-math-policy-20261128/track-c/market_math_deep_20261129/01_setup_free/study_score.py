"""Matched loss, action coverage and calendar-block cash-flow summaries."""
import study_data as d
import study_models as m
import study_paths as p
import numpy as np
import pandas as pd

ENTRY_PAIRS = (("augmented", "cash"), ("augmented", "price"), ("augmented", "structure"),
               ("price", "cash"), ("augmented", "ridge"))
EXIT_ARMS = ("fixed", "first", "state", "full")
EXIT_PAIRS = (("full", "fixed"), ("full", "state"), ("state", "fixed"), ("full", "first"))


def roster(market, phase):
    r = d.days(market)
    dates = ((r.year == 2017) & r.date_id.lt(d.wave.cutoff(2017))) if phase == "gate" else (r.year >= 2018)
    return r.loc[dates, ["date_id", "year"]].set_index("date_id")


def phase_years(table):
    yield "all", table
    for year, group in table.groupby("year"):
        yield int(year), group


def record_contrast(stats, series, label, days, known_diff, unresolved, dates):
    difference = pd.DataFrame({"diff": known_diff, "unresolved": unresolved}, index=dates)
    byday = difference.groupby(level=0).agg({"diff": "sum", "unresolved": "sum"}).reindex(days.index, fill_value=0)
    supported = byday.unresolved.eq(0)
    stats.append({**label, "scheduled_sessions": len(byday),
                  "known_paired_subtotal_bps": float(byday["diff"].sum()),
                  "known_paired_bps_per_all_sessions": float(byday["diff"].mean()),
                  "unresolved_differing_paths": int(byday.unresolved.sum()),
                  "unresolved_sessions": int((~supported).sum())})
    series.append(byday["diff"].where(supported))


def entry_score(signed, info, days):
    table = signed.iloc[::2][["date_id", "year", "t", "utc", "price_ready"]].reset_index(drop=True)
    assert set(table.date_id) == set(days.index)
    for side, offset in (("long", 0), ("short", 1)):
        for name in ["net", "stress", "entry", "exit_i", "eqmask", *m.ENTRY_MODELS]:
            table[f"{name}_{side}"] = signed[name].to_numpy()[offset::2]
    entry, forecast, econ_labels, econ_series, loss_labels, loss_series = [], [], [], [], [], []
    target = signed.net.to_numpy()
    stress = signed.stress.to_numpy()
    actions_by_arm = {}
    status_by_arm = {}
    for arm in (*m.ENTRY_MODELS, "cash"):
        actions = m.choices(signed[arm], positive=True) if arm != "cash" else np.zeros(len(table), dtype=np.int8)
        status, picked = p.clock_book(signed, actions)
        aligned = np.arange(len(table), dtype=np.int64)*2 + (actions == -1)
        unconstrained = np.where(actions != 0, target[aligned], 0.)
        booked = picked >= 0
        picked = picked.clip(min=0)
        payoff = np.where(booked, target[picked], 0.)
        stressed = np.where(booked, stress[picked], 0.)
        table[f"{arm}_action"] = actions
        table[f"{arm}_status"] = status
        table[f"{arm}_booked_net"] = payoff
        table[f"{arm}_booked_stress"] = stressed
        actions_by_arm[arm], status_by_arm[arm] = actions, status
        daily = table.assign(net_bps=payoff, stress_bps=stressed, orders=booked).groupby("date_id").agg(
            {"net_bps": "sum", "stress_bps": "sum", "orders": "sum"}).join(days)
        for year, g in phase_years(table):
            session = daily if year == "all" else daily[daily.year.eq(year)]
            take = g.index.to_numpy()
            st = status[take]
            ac = actions[take]
            entry.append({
                **info, "year": year, "arm": arm, "scheduled_clocks": len(g),
                "eligible_sessions": len(session), "quiescent_sessions": int(session.orders.eq(0).sum()),
                "geometry_and_bar_ready": int(g.price_ready.sum()),
                "unconstrained_known_payoff_subtotal_bps": float(np.nansum(unconstrained[take])),
                "unconstrained_unknown_payoffs": int(np.isnan(unconstrained[take]).sum()),
                "long_calls": int((ac == 1).sum()), "short_calls": int((ac == -1).sum()),
                "booked_long": int(((ac == 1) & (st >= p.ENTRY_UNRESOLVED)).sum()),
                "booked_short": int(((ac == -1) & (st >= p.ENTRY_UNRESOLVED)).sum()),
                **{label: int((st == code).sum()) for code, label in enumerate(p.STATUS)},
                "known_book_subtotal_bps": float(session.net_bps.sum()),
                "known_book_bps_per_session": float(session.net_bps.mean()),
                "known_stress_bps_per_session": float(session.stress_bps.mean()),
            })
    for a, b in ENTRY_PAIRS:
        a_net = table[f"{a}_booked_net"].to_numpy()
        b_net = table[f"{b}_booked_net"].to_numpy()
        same = ((actions_by_arm[a] == actions_by_arm[b]) &
                (status_by_arm[a] >= p.ENTRY_UNRESOLVED) & (status_by_arm[b] >= p.ENTRY_UNRESOLVED))
        missing = (~same) & (~np.isfinite(a_net) | ~np.isfinite(b_net))
        diff = np.where(same, 0., a_net - b_net)
        record_contrast(econ_labels, econ_series, {**info, "family": "entry_bps_per_session", "test": a, "base": b},
                        days, diff, missing, table.date_id)
    fixed_margin = table.net_long - table.net_short
    eqmask_both = table.eqmask_long.notna() & table.eqmask_short.notna()
    both_resolved = table.eqmask_long.isin([1, 2, 4]) & table.eqmask_short.isin([1, 2, 4])
    payload = {}
    for arm in m.ENTRY_MODELS:
        paired = signed[arm].to_numpy()
        assert np.array_equal(np.isnan(paired), ~signed.price_ready.to_numpy())
        error = (paired - target)**2
        margins = table[f"{arm}_long"] - table[f"{arm}_short"]
        side_good = np.sign(margins).eq(np.sign(fixed_margin)).where(fixed_margin.ne(0.) & margins.notna() & fixed_margin.notna())
        err = pd.Series(error, index=signed.date_id).groupby(level=0).mean()
        valid_side = pd.Series(side_good.to_numpy(dtype=float, na_value=np.nan), index=table.date_id)
        accuracy = valid_side.groupby(level=0).mean()
        payload[arm] = (err, accuracy)
        for year, g in phase_years(table):
            take = g.index.to_numpy()
            sign_ix = ((take[:, None] * 2) + np.array([0, 1])).ravel()
            dates = days.index if year == "all" else days.index[days.year.eq(year)]
            forecast.append({
                **info, "year": year, "arm": arm, "eligible_clocks": len(g),
                "prediction_clocks": int(g[f"{arm}_long"].notna().sum()),
                "both_net_payoffs_known": int(fixed_margin.loc[take].notna().sum()),
                "paired_non_tied_sides": int(side_good.loc[take].notna().sum()),
                "net_predictions_scored_sides": int(np.isfinite(error[sign_ix]).sum()),
                "net_missing_sides": int((~np.isfinite(target[sign_ix])).sum()),
                "both_barrier_masks_present": int(eqmask_both.loc[take].sum()),
                "both_barrier_masks_resolved": int(both_resolved.loc[take].sum()),
                "session_weighted_net_mse": float(err.reindex(dates).mean()),
                "session_weighted_side_accuracy": float(accuracy.reindex(dates).mean()),
            })
    for base in ("price", "structure", "ridge"):
        for j, metric in enumerate(("entry_net_mse_reduction", "entry_side_accuracy_gain")):
            challenger = payload["augmented"][j]
            baseline = payload[base][j]
            loss_labels.append({**info, "family": "forecast_loss", "metric": metric, "test": "augmented", "base": base})
            loss_series.append((baseline - challenger) if j == 0 else (challenger - baseline))
    return table, entry, forecast, econ_labels + loss_labels, econ_series + loss_series


def held_score(trades, states, info, days):
    economics, probes, contrasts, series = [], [], [], []
    for cohort in p.COHORT:
        take = trades[trades.cohort.eq(cohort)]
        rows = states[states.cohort.eq(cohort)]
        trades_by_day = days.join(take.groupby("date_id").size().rename("n")).fillna({"n": 0})
        for year, year_days in phase_years(trades_by_day):
            subset = take[take.date_id.isin(year_days.index)]
            review = rows[rows.date_id.isin(year_days.index)]
            for arm in EXIT_ARMS:
                fixed = arm == "fixed"
                nominated = int(subset[f"{arm}_nominated"].sum()) if not fixed else 0
                changed = subset[f"{arm}_changed_path"] if not fixed else pd.Series(False, index=subset.index)
                available = subset[f"{arm}_net"].notna()
                net = subset[f"{arm}_net"]
                price_fills = subset.entry.notna()
                economics.append({
                    **info, "year": year, "cohort": cohort, "arm": arm,
                    "sessions": len(year_days), "quiet_sessions": int(year_days.n.eq(0).sum()),
                    "attempted_entries": len(subset), "entry_unknown": int((~price_fills).sum()),
                    "confirmed_entries": int(price_fills.sum()), "priced_exits": int(available.sum()),
                    "exit_unknown_after_confirmed_entry": int((price_fills & ~available).sum()),
                    "nominated_early": nominated, "changed_exit_path": int(changed.sum()),
                    "wins_cut_count": int((changed & subset.fixed_net.gt(0.) & net.lt(subset.fixed_net)).sum()),
                    "losses_improved_count": int((changed & subset.fixed_net.lt(0.) & net.gt(subset.fixed_net)).sum()),
                    "mean_hold_minutes_known": float((subset.loc[available, f"{arm}_release"] - subset.loc[available, "t"] - 1).mean()),
                    "known_net_bps_per_session": float(net.sum() / len(year_days)),
                    "known_stress_bps_per_session": float(subset[f"{arm}_stress"].sum() / len(year_days)),
                    "known_net_subtotal_bps": float(net.sum()),
                    "potential_review_clocks": len(review), "obs_held_states": int(review.review_status.eq(p.HELD).sum()),
                    "known_state_pairs": int(review.increment.notna().sum()),
                })
            needed = review.review_status.eq(p.HELD)
            labels = review.increment.notna()
            span = {"eligible_position_events": len(subset), "potential_review_clocks": len(review),
                    **{label: int(review.review_status.eq(code).sum()) for code, label in enumerate(p.REVIEW)},
                    "possible_actions_equal_due_to_priority": int(review.priority.eq(1).sum()),
                    "unknown_held_target_pairs": int((needed & ~labels).sum()),
                    "known_held_target_pairs": int(labels.sum())}
            for arm in m.HELD_MODELS:
                score = review[f"score_{arm}"]
                error = (review.increment - score)**2
                probes.append({**info, "year": year, "cohort": cohort, "arm": arm, **span,
                               "predicted_exit": int(score.gt(0.).sum()),
                               "predicted_continue": int(score.le(0.).sum()),
                               "hold_mse_bps_squared": float(error.groupby(review.date_id).mean().mean())})
        for a, b in EXIT_PAIRS:
            changed_a = take[f"{a}_changed_path"].to_numpy()
            changed_b = take[f"{b}_changed_path"].to_numpy() if b != "fixed" else np.zeros(len(take), bool)
            same_when_changed = (changed_a & changed_b &
                                 take[f"{a}_review_t"].eq(take[f"{b}_review_t"]).to_numpy()) if b != "fixed" else np.zeros(len(take), bool)
            same = (~changed_a & ~changed_b) | same_when_changed
            a_net, b_net = take[f"{a}_net"].to_numpy(), take[f"{b}_net"].to_numpy()
            missing = ~same & (~np.isfinite(a_net) | ~np.isfinite(b_net))
            difference = np.where(same, 0., a_net - b_net)
            family = "held_bps_per_session" if cohort == "best_side" else "positive_entry_held_bps_per_session"
            label = {**info, "family": family, "cohort": cohort, "test": a, "base": b}
            record_contrast(contrasts, series, label, days, difference, missing, take.date_id)
        delta = (rows.increment - rows.score_state)**2 - (rows.increment - rows.score_full)**2
        contrasts.append({**info, "family": "forecast_loss", "metric": "held_increment_mse_reduction",
                          "cohort": cohort, "test": "full", "base": "state"})
        series.append(delta.groupby(rows.date_id).mean())
    return economics, probes, contrasts, series


def run():
    all_labels, all_series = [], []
    summaries = {key: [] for key in ("ENTRY_BOOKS", "ENTRY_FORECASTS", "HELD_BOOKS", "HELD_FORECASTS")}
    source_cells = {}
    for market in d.wave.MARKETS:
        source = d.source_reader(market)
        for frame in d.wave.FRAMES:
            name = f"{market}_{frame}"
            prior = d.verified(f"HELD_PRIOR_{name}.json")
            x, forwards = p.marked(market, frame, "forward")
            _, rehearsal = p.marked(market, frame, "prior")
            rehearsal = rehearsal[rehearsal.year.eq(2017)].reset_index(drop=True)
            positions, states, trace = p.generate_held(market, frame, x, forwards, source, "forward")
            old_p = pd.read_parquet(d.ROOT / f"EARLIER_POSITIONS_{name}.parquet")
            old_s = pd.read_parquet(d.ROOT / f"EARLIER_STATES_{name}.parquet")
            old_p = old_p[old_p.year.eq(2017)].reset_index(drop=True)
            old_s = old_s[old_s.year.eq(2017)].reset_index(drop=True)
            file_list = []
            for phase, signed, pos, reviews in (
                ("gate", rehearsal, old_p, old_s), ("forward", forwards, positions, states)
            ):
                r = roster(market, phase)
                info = {"phase": phase, "market": market, "frame": frame}
                opportunity, book, forecast, labels, series = entry_score(signed, info, r)
                summaries["ENTRY_BOOKS"].extend(book)
                summaries["ENTRY_FORECASTS"].extend(forecast)
                all_labels.extend(labels)
                all_series.extend(series)
                calls = p.forecast_held(market, frame, x, reviews)
                assert np.array_equal(calls.score_full.notna(), calls.review_status.eq(p.HELD))
                trades = p.replay_held(pos, calls)
                economics, probes, labels, series = held_score(trades, calls, info, r)
                summaries["HELD_BOOKS"].extend(economics)
                summaries["HELD_FORECASTS"].extend(probes)
                all_labels.extend(labels)
                all_series.extend(series)
                dump = {"OPPORTUNITIES": opportunity, "HELD_CALLS": calls, "HELD_POSITIONS": trades}
                for part, table in dump.items():
                    file = f"{phase.upper()}_{part}_{name}.parquet"
                    d.write(file, table)
                    file_list.append(file)
            d.stage(f"SCORED_{name}.json", file_list, quote_trace=trace,
                    independently_priced_positions=len(positions)+prior["positions"],
                    evaluated_through="2021-12-20")
            source_cells[name] = {"forward": trace, "earlier": prior["quote_trace"]}
            print("scored", market, frame, len(forwards)//2, len(positions), flush=True)
    intervals = []
    for phase in ("gate", "forward"):
        families = sorted({label["family"] for label in all_labels if label["phase"] == phase})
        for family in families:
            tests = [(label, daily) for label, daily in zip(all_labels, all_series, strict=True)
                     if label["phase"] == phase and label["family"] == family]
            labels, series = zip(*tests, strict=True)
            intervals.append(d.wave.interval_table(labels, series, phase))
    for table, rows in summaries.items():
        d.write(f"{table}.csv", pd.DataFrame(rows))
    d.write("MATCHED_CONTRASTS.csv", pd.concat(intervals, ignore_index=True))
    d.save("QUOTE_TRACES.json", source_cells)
    cells = [f"SCORED_{market}_{frame}.json" for market in d.wave.MARKETS for frame in d.wave.FRAMES]
    d.stage("SCORE_SEAL.json", ["EVALUATION_LOCK.json", *cells, *[f"{table}.csv" for table in summaries],
                                "MATCHED_CONTRASTS.csv", "QUOTE_TRACES.json"])
