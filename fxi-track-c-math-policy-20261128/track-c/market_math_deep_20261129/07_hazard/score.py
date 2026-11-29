"""Grade the sealed forecasts and paired expiry accounts."""

import run as r
from numba import njit
import numpy as np
import pandas as pd

WEIGHT = np.asarray(r.SPAN) / sum(r.SPAN)
OUTCOMES = ("favorable", "adverse", "survival")
B01 = np.array([1, 2, 4], dtype=np.uint8)
ATOMS = 2 * len(r.DEADLINES) + 1
ATOM_CLASSES = np.full((ATOMS, len(r.DEADLINES)), 2, dtype=np.int8)
for age in range(len(r.DEADLINES)):
    ATOM_CLASSES[2 * age, age:] = 0
    ATOM_CLASSES[2 * age + 1, age:] = 1
PAIRS = (
    ("hazard_price", "direct_price"),
    ("hazard_price", "time_vol"),
    ("hazard_price", "empirical"),
    ("hazard_path", "hazard_price"),
    ("hazard_indicators", "hazard_path"),
    ("hazard_indicators", "direct_indicators"),
)


def daily(dates, values):
    return pd.Series(values).groupby(np.asarray(dates)).mean()


def mean(dates, values):
    return daily(dates, values).mean()


def at_risk_paths(mask):
    feasible = np.ones((len(mask), ATOMS), dtype=bool)
    for j in range(len(r.DEADLINES)):
        feasible &= (mask[:, j, None] & B01[ATOM_CLASSES[:, j]]) > 0
    assert feasible.any(axis=1).all(), "No coherent event path for a paid entry"
    return feasible


def one_hot_losses(probabilities):
    sq = (probabilities**2).sum(axis=-1)
    return sq[:, :, None] + 1 - 2 * probabilities


@njit
def increasing(data):
    """Equal-weight isotonic pool-adjacent-violators with one pass per curve."""
    output = np.empty_like(data)
    for row in range(data.shape[0]):
        level = np.empty(data.shape[1])
        size = np.empty(data.shape[1], dtype=np.int64)
        top = 0
        for val in data[row]:
            level[top] = val
            size[top] = 1
            top += 1
            while top > 1 and level[top - 2] > level[top - 1]:
                a, b = size[top - 2], size[top - 1]
                level[top - 2] = (a * level[top - 2] + b * level[top - 1]) / (a + b)
                size[top - 2] = a + b
                top -= 1
        index = 0
        for j in range(top):
            for _ in range(size[j]):
                output[row, index] = level[j]
                index += 1
    return output


def as_atoms(probability, direct):
    causes = probability[:, :, :2].copy()
    raw_nonmonotone = (np.diff(causes, axis=1) < -1e-7).any(axis=(1, 2))
    if direct:
        for side in (0, 1):
            causes[:, :, side] = increasing(causes[:, :, side])
        causes /= np.maximum(1., causes[:, -1].sum(axis=1))[:, None, None]
    else:
        assert not raw_nonmonotone.any()
    diff = np.diff(causes, axis=1, prepend=0.)
    none = 1 - causes[:, -1].sum(axis=1)
    atomic = np.column_stack((diff.reshape(len(diff), -1), none))
    assert (atomic > -2e-7).all()
    lifted = np.maximum(atomic, 1e-8)
    return lifted / lifted.sum(axis=1, keepdims=True), raw_nonmonotone


def atom_losses(losses):
    """Integrated score against each possible time bin and cause."""
    weighted = losses * WEIGHT[None, :, None]
    all_survive = weighted[:, :, 2].sum(axis=1)
    additional = weighted[:, :, :2] - weighted[:, :, 2:3]
    by_bin = np.cumsum(additional[:, ::-1], axis=1)[:, ::-1]
    return np.column_stack((all_survive[:, None] + by_bin.reshape(len(losses), -1), all_survive))


def with_period(frame, phase):
    if phase == "gate":
        yield "2017", frame.index.to_numpy()
    else:
        yield "all", frame.index.to_numpy()
        for y, rows in frame.groupby("year", sort=True):
            yield str(y), rows.index.to_numpy()


def calibration(fully_seen, known, probs, frame, label):
    rows = []
    n_dead = len(r.DEADLINES)
    all_weights = r.wave.weights(frame.date_id)
    for j in (r.DEADLINES.index(15), r.DEADLINES.index(30), n_dead - 1):
        observed = known[:, j]
        for cause, outcome in enumerate((*OUTCOMES, "any_contact")):
            values = probs[:, j, cause] if cause < 3 else 1 - probs[:, j, 2]
            hit = observed == cause if cause < 3 else (observed >= 0) & (observed != 2)
            bins = np.minimum((values * 10).astype(int), 9).clip(0)
            for b in range(10):
                cohort = bins == b
                graded = cohort & fully_seen[:, j]
                n = int(graded.sum())
                if not cohort.any():
                    continue
                w = all_weights[graded]
                rows.append({
                    **label, "deadline": r.DEADLINES[j], "cause": outcome, "bin": b,
                    "rows": int(cohort.sum()), "graded": n, "weight": float(w.sum()),
                    "predicted": np.average(values[graded], weights=w) if n else np.nan,
                    "observed": np.average(hit[graded], weights=w) if n else np.nan,
                    "predicted_all_filled": np.average(values[cohort], weights=all_weights[cohort]),
                })
    return rows


def score_market(market, phase, scorecards, rel, support, comparisons, series):
    origin = "GATE_" if phase == "gate" else ""
    calls = r.read_parquet(r.ROOT / f"{origin}CALLS_{market}.parquet")
    labels = r.read_parquet(r.ROOT / f"{origin}LABELS_{market}.parquet")
    np.testing.assert_array_equal(calls[r.KEY].to_numpy(), labels[r.KEY].to_numpy())
    frame = pd.concat([calls, labels[r.LABELS]], axis=1)
    assert not (frame.mask_60.gt(0) & ~frame.issued).any()
    for off, population in frame.groupby("offset", sort=True):
        known_fill = population.mask_60.gt(0)
        base = {"market": market, "phase": phase, "offset": int(off)}
        for year, ids in with_period(population, phase):
            view = population.loc[ids]
            s = view[view.mask_60.gt(0)]
            support.append({
                **base, "year": year, "side_views": len(view), "decision_clocks": len(view) // 2,
                "calendar_days_with_clocks": view.date_id.nunique(),
                "missing_decision_close": int((~view.seen).sum()),
                "missing_scale_only": int((view.seen & ~view.scale_available).sum()),
                "issued": int(view.issued.sum()), "missing_fill": int((view.issued & view.mask_60.eq(0)).sum()),
                "confirmed_fill": len(s), "matched_indicator_clock": int(view.native_match.sum()),
                **{f"resolved_{d}": int((r.classes(s[f"mask_{d}"].to_numpy()) >= 0).sum()) for d in r.DEADLINES},
            })
        if not known_fill.any():
            continue
        f = population[known_fill].reset_index(drop=True)
        masks = f[r.LABELS].to_numpy(np.uint8)
        feasible = at_risk_paths(masks)
        single = feasible.sum(axis=1) == 1
        exact_atom = feasible.argmax(axis=1)
        coherent = np.column_stack([
            np.any(feasible & (ATOM_CLASSES[:, j] == c), axis=1)
            for j in range(len(r.DEADLINES)) for c in range(3)
        ]).reshape(len(f), len(r.DEADLINES), 3)
        exact = coherent.argmax(axis=2)
        full = coherent.sum(axis=2) == 1
        rows = np.arange(len(f))
        dates = f.date_id.to_numpy()
        names = (*r.MODELS, r.TRANSFER) if r.probability_columns(r.TRANSFER)[0] in f else r.MODELS
        prediction_cache = {}
        for name in names:
            p = f[r.probability_columns(name)].to_numpy(dtype="float64").reshape(-1, len(r.DEADLINES), 3)
            p /= p.sum(axis=2, keepdims=True)
            losses = one_hot_losses(p)
            time_l = atom_losses(losses)
            net_loss = time_l[rows, exact_atom]
            atomic, nonmonotone = as_atoms(p, direct=name.startswith("direct"))
            observed_joint = -np.log(atomic[rows, exact_atom])
            brier = np.take_along_axis(losses, exact[:, :, None], axis=-1).squeeze(-1)
            log_loss = -np.log(np.maximum(np.take_along_axis(p, exact[:, :, None], axis=-1).squeeze(-1), 1e-8))
            for year, ids in with_period(f, phase):
                stamp = {**base, "year": year, "model": name}
                subset = ids[single[ids]]
                scorecards.append({
                    **stamp, "target": "integrated", "resolved": len(subset), "paid_fill": len(ids),
                    "days": len(np.unique(dates[subset])),
                    "brier": mean(dates[subset], net_loss[subset]),
                    "log_loss": mean(dates[subset], observed_joint[subset]),
                    "raw_incoherent_curves": int(nonmonotone[ids].sum()),
                })
                for j, d in enumerate(r.DEADLINES):
                    eligible = ids[full[ids, j]]
                    scorecards.append({
                        **stamp, "target": str(d), "resolved": len(eligible), "paid_fill": len(ids),
                        "days": len(np.unique(dates[eligible])),
                        "brier": mean(dates[eligible], brier[eligible, j]),
                        "log_loss": mean(dates[eligible], log_loss[eligible, j]),
                        "raw_incoherent_curves": int(nonmonotone[ids].sum()),
                        "predicted_any_contact": mean(dates[eligible], 1 - p[eligible, j, 2]),
                        "observed_any_contact": mean(dates[eligible], exact[eligible, j] != 2),
                    })
            rel.extend(calibration(full, np.where(full, exact, -1), p, f, {**base, "model": name}))
            if phase == "forward":
                prediction_cache[name] = (losses, time_l)
        if phase != "forward":
            continue
        pairs = list(PAIRS)
        if r.TRANSFER in names:
            pairs += [(r.TRANSFER, "direct_price"), (r.TRANSFER, "hazard_price")]
        for challenger, control in pairs:
            l, t = prediction_cache[challenger]
            o, u = prediction_cache[control]
            tag = {**base, "challenger": challenger, "control": control}
            targets = [("integrated", u - t, feasible, single, exact_atom)]
            for j, d in enumerate(r.DEADLINES):
                targets.append((str(d), o[:, j] - l[:, j], coherent[:, j], full[:, j], exact[:, j]))
            for target, gain, possible, graded, actual in targets:
                pnt = gain[rows, actual]
                decisions = {
                    "resolved": daily(dates[graded], pnt[graded]),
                    "adverse": daily(dates, np.min(np.where(possible, gain, np.inf), axis=1)),
                    "favorable": daily(dates, np.max(np.where(possible, gain, -np.inf), axis=1)),
                }
                for scenario, vector in decisions.items():
                    comparisons.append({
                        **tag, "target": target, "scenario": scenario,
                        "rows": int(graded.sum()) if scenario == "resolved" else len(f),
                        "unresolved_paths": int((~graded).sum()),
                    })
                    series.append(vector)


def views(data, calendar, phase):
    for key, subset in with_period(data, phase):
        days = calendar.date_id.to_numpy() if key == "all" else calendar.loc[
            calendar.year.eq(int(key)), "date_id"
        ].to_numpy()
        yield key, data.loc[subset].copy(), days


def economic_market(market, phase, output, pairs, series, cutoffs):
    origin = "GATE_" if phase == "gate" else ""
    book = r.read_parquet(r.ROOT / f"{origin}BOOK_{market}.parquet")
    shortlist = r.read_parquet(
        r.ROOT / f"{origin}CALLS_{market}.parquet",
        columns=r.KEY + [c for name in ("hazard_indicators", "time_vol") for c in r.probability_columns(name)],
    )
    book = book.merge(shortlist, on=r.KEY, validate="one_to_one").sort_values(r.KEY).reset_index(drop=True)
    model = r.joblib.load(r.ROOT / f"MODELS_{market}.joblib")
    quiet = book.vol60.fillna(book.vol15)
    book["quiet"] = quiet.notna() & quiet.le(model["quiet_vol"])
    book["quiet_unknown"] = quiet.isna()
    today = r.sessions(market)
    assert (book.t.mod(60) == 30).all()
    assert not book.duplicated(["date_id", "t"]).any()
    today = today[r.gate_mask(today)] if phase == "gate" else today[today.year.ge(2018)]
    a = r.wait_score(book, "hazard_indicators")
    b = r.wait_score(book, "time_vol")
    assert a.notna().equals(book.issued) and b.notna().equals(book.issued)
    plan = pd.DataFrame({
        "fixed_15": np.full(len(book), 15),
        "fixed_60": np.full(len(book), 60),
        "learned_expiry": np.where(a < cutoffs["hazard_indicators"]["cutoff"], 15, 60),
        "time_vol_expiry": np.where(b < cutoffs["time_vol"]["cutoff"], 15, 60),
    })
    book["wait_score_hazard"], book["wait_score_time_vol"] = a, b
    books = [c for c in book if c not in shortlist or c in r.KEY]
    final_book = book[books].join(plan.add_prefix("expiry_"))
    r.write_parquet(f"EXPIRY_{phase}_{market}.parquet", final_book)
    for cost in ("net", "stress"):
        cash = pd.DataFrame({
            name: np.where(book.issued, np.where(plan[name].eq(15), book[f"{cost}_15"], book[f"{cost}_60"]), 0.)
            for name in plan
        })
        for name, planned in plan.items():
            price_col = np.where(planned.eq(15), book.price_15, book.price_60)
            exec_col = np.where(planned.eq(15), book.exit_15, book.exit_60)
            reason = np.where(planned.eq(15), book.reason_15, book.reason_60)
            activity = book.assign(price=price_col, release=exec_col, reason=reason,
                                   payoff=cash[name], expiry=planned)
            for year, sub, days in views(activity, today, phase):
                # Quiet is an ex-ante stratum; the full calendar remains the denominator.
                for band, subset in (("all", sub), ("quiet", sub[sub.quiet]), ("other_observed_vol", sub[
                    ~sub.quiet & ~sub.quiet_unknown
                ]), ("unknown_vol", sub[sub.quiet_unknown])):
                    amount = subset.payoff.sum()
                    priced = subset.issued & subset.payoff.notna()
                    nofill = subset.issued & subset.fill.isna()
                    norders = int(subset.issued.sum())
                    missing = int((subset.issued & subset.payoff.isna()).sum())
                    prices = subset.loc[priced, "payoff"]
                    output.append({
                        "market": market, "phase": phase, "year": year, "band": band, "cost": cost,
                        "policy": name, "eligible_sessions": len(days), "sessions_with_opportunities": subset.date_id.nunique(),
                        "sessions_without_orders": len(days) - subset.loc[subset.issued, "date_id"].nunique(),
                        "eligible_intents": len(subset), "orders": norders, "missing_fill_quotes": int(nofill.sum()),
                        "confirmed_fills": int((subset.issued & subset.fill.notna()).sum()), "priced": int(priced.sum()),
                        "unknown_payoffs": missing, "short_orders": int((subset.issued & subset.expiry.eq(15)).sum()),
                        "short_expiries_priced": int((priced & subset.expiry.eq(15) & subset.reason.eq(2)).sum()),
                        "timed_out_at_60_priced": int((priced & subset.expiry.eq(60) & subset.reason.eq(2)).sum()),
                        "known_subtotal_bps": amount, "known_bps_per_session": amount / len(days),
                        "known_bps_per_intent": amount / len(subset) if len(subset) else np.nan,
                        "bps_per_priced_fill": prices.mean(),
                        "median_elapsed_min": (subset.loc[priced, "release"] - subset.loc[priced, "t"] - 1).median()
                        if priced.any() else np.nan,
                    })
        for challenger, control in (
            ("learned_expiry", "fixed_60"), ("learned_expiry", "fixed_15"), ("learned_expiry", "time_vol_expiry"),
        ):
            same_expiry = plan[challenger].eq(plan[control])
            identical_hit = book.reason_60.eq(1) & book.exit_60.le(book.t + 15)
            certainly_same = same_expiry | identical_hit | ~book.issued
            delta = (cash[challenger] - cash[control]).mask(certainly_same, 0.)
            settled = book.issued & cash[challenger].notna() & cash[control].notna()
            release_differs = settled & ~certainly_same & book.exit_15.ne(book.exit_60)
            records = book.assign(delta=delta, jointly_priced=settled, release_differs=release_differs,
                                  distinct_action=~certainly_same)
            if phase != "forward":
                continue
            for band, subset in (("all", records), ("quiet", records[records.quiet])):
                all_days = today.date_id.to_numpy()
                observed = subset.groupby("date_id").delta.sum().reindex(all_days, fill_value=0.)
                missing = int(subset.delta.isna().sum())
                total = float(observed.sum())
                d = subset.loc[subset.jointly_priced, "delta"]
                eligible_unknown = subset[subset.delta.isna()]
                pairs.append({
                    "market": market, "band": band, "cost": cost, "challenger": challenger, "control": control,
                    "eligible_intents": len(subset), "orders": int(subset.issued.sum()),
                    "jointly_priced": int(subset.jointly_priced.sum()), "different_action_or_unknown": int(subset.distinct_action.sum()),
                    "priced_different_release": int(subset.release_differs.sum()),
                    "sessions_without_priced_release_change": len(all_days) - subset.loc[subset.release_differs, "date_id"].nunique(),
                    "unknown_delta": missing, "sessions_with_unknown_delta": eligible_unknown.date_id.nunique(),
                    "break_even_mean_unknown_bps": -total / missing if missing else np.nan,
                    "known_subtotal_delta_bps": total, "paired_bps_per_jointly_priced_fill": d.mean(),
                    "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                })
                series.append(observed)


def score():
    r.verify("LABEL_LOCK.json")
    training = r.read_json(r.ROOT / "TRAINING.json")
    forecasts, calibration_rows, support, contrasts, time_series = [], [], [], [], []
    economic, economic_pairs, economic_series = [], [], []
    for m in r.MARKETS:
        for phase in ("gate", "forward"):
            score_market(m, phase, forecasts, calibration_rows, support, contrasts, time_series)
            economic_market(m, phase, economic, economic_pairs, economic_series, training[m]["choices"]["selected"])
        print("scored", m, flush=True)
    calibration_book = pd.DataFrame(calibration_rows)
    calibration_book["absolute_gap_weighted"] = (
        calibration_book.predicted.sub(calibration_book.observed).abs() * calibration_book.weight
    )
    calibration_summary = calibration_book.groupby(
        ["market", "phase", "offset", "model", "deadline", "cause"], as_index=False
    ).agg(graded=("graded", "sum"), weight=("weight", "sum"), ece_sum=("absolute_gap_weighted", "sum"))
    calibration_summary["ece"] = calibration_summary.ece_sum / calibration_summary.weight
    tables = {
        "SCORECARD.csv": pd.DataFrame(forecasts),
        "COVERAGE.csv": pd.DataFrame(support),
        "CALIBRATION.csv": calibration_book,
        "CALIBRATION_SUMMARY.csv": calibration_summary,
        "PAIRED_TIMING.csv": r.wave.interval_table(contrasts, time_series, "forward"),
        "ECONOMICS.csv": pd.DataFrame(economic),
        "PAIRED_ECONOMICS.csv": r.wave.interval_table(economic_pairs, economic_series, "forward"),
    }
    for name, data in tables.items():
        data.to_csv(r.ROOT / name, index=False, mode="x")
    r.seal("SCORE_LOCK.json", ["LABEL_LOCK.json", *tables, *(
        f"EXPIRY_{phase}_{m}.parquet" for m in r.MARKETS for phase in ("gate", "forward")
    )], forecast_pair_rows=len(contrasts), economy_pair_rows=len(economic_pairs), draws=8192)


if __name__ == "__main__":
    score()
