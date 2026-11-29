"""Join frozen calls to permitted terminal endpoints and score paired forecasts."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import memory_data as d
import memory_fit as model
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

PRIORITIES = (
    ("volatility", "unsigned", "clock"),
    ("sign", "signed", "unsigned"),
    ("sign", "signed", "sign_null"),
    ("order", "ordered", "bag"),
    ("order", "ordered", "order_null"),
    ("indicator", "indicator_path", "signed"),
)
PERIODS = ("all", 2018, 2019, 2020, 2021)
BOOT_REP = 4000
BLOCK_DAYS = 28
BLOCK_ORIGIN = d.OUT_FIRST // 1440
BOOT_SEED = 1815229
MIN_BLOCKS = 8
P_FIELDS = ("p_down", "p_flat", "p_up")
PREFIXES = ("SCORECARD", "SUPPORT", "PAIRED", "SHARED_SUPPORT", "SHARED_PAIRED", "MISSING_DAYS",
            "MISSING_RUNS", "PRIOR_MATCH", "DAILY_CALENDAR", "DAILY_SENSITIVITY")


@dataclass
class Contrast:
    metadata: dict
    daily: pd.Series
    opportunities: pd.Series
    resolved: pd.Series
    raw_history: pd.Series
    low_range: pd.Series
    high_range: pd.Series


def save_csv(name, rows):
    path = d.ROOT / f"{name}.csv"
    if path.exists():
        raise FileExistsError(path)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def save_table(name, rows):
    path = d.ROOT / f"{name}.parquet"
    if path.exists():
        raise FileExistsError(path)
    rows.to_parquet(path, compression="zstd", index=False)


def days(series):
    return pd.to_datetime(np.asarray(series), unit="D")


def daily(values, rows, mask=None):
    use = np.ones(len(rows), dtype=bool) if mask is None else mask
    return pd.Series(values[use], index=rows.day.to_numpy()[use]).groupby(level=0).mean().dropna()


def loss_arrays(calls, prefix, endpoint, labels):
    if endpoint == "size":
        forecast = calls[f"{prefix}_size"].to_numpy(dtype=float)
        assert np.isfinite(forecast).all() and (forecast >= 0).all()
        loss = np.abs(forecast - labels.abs_bps.to_numpy())
        return loss, forecast
    by_class = calls[[f"{prefix}_{p}" for p in P_FIELDS]].to_numpy(dtype=float)
    assert (by_class > 0).all()
    np.testing.assert_allclose(by_class.sum(1), 1., rtol=0., atol=1.5e-7)
    logloss = -np.log(by_class)
    truth = labels["quote_direction" if endpoint == "quote_direction" else "direction"].to_numpy()
    fit = truth >= 0
    loss = np.full(len(labels), np.nan)
    loss[fit] = logloss[fit, truth[fit]]
    return loss, logloss


def contrast(meta, challenge, baseline, rows):
    tested, candidates = challenge
    control, comparators = baseline
    gain = control - tested
    known = np.isfinite(gain)
    if meta["endpoint"] == "size":
        cap = np.abs(candidates - comparators)
        worst, best = -cap, cap
    else:
        by_class = comparators - candidates
        worst, best = by_class.min(1), by_class.max(1)
    opportunity = rows.groupby("day").size()
    return Contrast(
        meta, daily(gain, rows), opportunity, rows.loc[known].groupby("day").size(),
        rows.loc[known & rows.core.to_numpy()].groupby("day").size(),
        daily(np.where(known, gain, worst), rows), daily(np.where(known, gain, best), rows),
    )


def arm_report(meta, calls, labels, losses):
    rows = []
    for (family, arm, endpoint), (loss, forecast) in losses.items():
        if endpoint == "size":
            average_prediction = forecast
            residuals = forecast - labels.abs_bps.to_numpy()
        else:
            average_prediction = np.exp(-forecast)[:, 2]
            residuals = average_prediction - labels[
                "quote_direction" if endpoint == "quote_direction" else "direction"].eq(2).to_numpy()
        for yr in PERIODS:
            mask = np.isfinite(loss)
            if yr != "all":
                mask &= calls.year.eq(yr).to_numpy()
            rows.append({
                **meta, "family": family, "arm": arm, "endpoint": endpoint, "period": yr,
                "rows": int(mask.sum()), "sessions": int(calls.day[mask].nunique()),
                "loss": daily(loss, calls, mask).mean(),
                "core_rows": int((mask & calls.core.to_numpy()).sum()),
                "mean_forecast": daily(average_prediction, calls, mask).mean(),
                "mean_signed_error": daily(residuals, calls, mask).mean(),
            })
    return rows


def summarize_support(meta, rows, labels, cal):
    records, missing, runs = [], [], []
    cal = cal[cal.year.ge(2018)]
    all_rows = pd.concat((rows, labels), axis=1)
    for year in PERIODS:
        g = all_rows if year == "all" else all_rows[all_rows.year.eq(year)]
        known = g.direction.ge(0)
        yr_cal = cal if year == "all" else cal[cal.year.eq(year)]
        records.append({
            **meta, "period": year, "calendar_admitted": len(yr_cal),
            "scheduled_sessions_with_calls": g.day.nunique(), "scheduled_decisions": len(g),
            "core_history": g.core.sum(), "complete_ohlc": g.ohlc.sum(),
            "complete_three_tuples": g.morphology.sum(), "macd_rads_ready": g.osc_ready.sum(),
            "adr_ready": g.adr_ready.sum(), "known_entries": g.entry_seen.sum(), "known_marks": g.mark_seen.sum(),
            "known_targets": known.sum(), "missing_targets": (~known).sum(),
            "known_with_core_history": (known & g.core).sum(), "known_days": g.day[known].nunique(),
            "mid_up": g.direction.eq(2).sum(), "mid_flat": g.direction.eq(1).sum(), "mid_down": g.direction.eq(0).sum(),
            "quote_up": g.quote_direction.eq(2).sum(), "quote_inside": g.quote_direction.eq(1).sum(),
            "quote_down": g.quote_direction.eq(0).sum(),
            "elapsed_mins_min": g.elapsed_minutes.min(), "elapsed_mins_median": g.elapsed_minutes.median(),
            "elapsed_mins_max": g.elapsed_minutes.max(),
        })
    coverage = all_rows.assign(known=all_rows.direction.ge(0)).groupby("day", sort=True).agg(
        opportunities=("decision", "size"), core=("core", "sum"), entry_seen=("entry_seen", "sum"),
        mark_seen=("mark_seen", "sum"), known=("known", "sum"),
    )
    dated = cal.set_index("date_id").session
    for date_id, q in coverage.iterrows():
        if q.core != q.opportunities or q.known != q.opportunities:
            missing.append({**meta, "date": dated.loc[date_id], **{k: int(v) for k, v in q.items()}})
    for field, status in (("known", "no_target"), ("core", "no_core_history")):
        absent = coverage[field].eq(0).to_numpy()
        indexes = np.flatnonzero(absent)
        changes = np.flatnonzero(np.diff(indexes) != 1) + 1
        for bunch in np.split(indexes, changes):
            if len(bunch):
                g = coverage.iloc[bunch]
                runs.append({**meta, "missing_type": status, "first_date": dated.loc[g.index[0]],
                             "last_date": dated.loc[g.index[-1]], "decision_days": len(g),
                             "scheduled_decisions": g.opportunities.sum()})
    return records, missing, runs


def interval_rows(specs, inference):
    records = []
    last = d.minute(d.LAST) // 1440
    for yr in PERIODS:
        a = BLOCK_ORIGIN if yr == "all" else d.minute(f"{yr}-01-01") // 1440
        b = last if yr in ("all", 2021) else (d.minute(f"{yr+1}-01-01") // 1440 - 1)
        lo_block, hi_block = (a - BLOCK_ORIGIN) // BLOCK_DAYS, (b - BLOCK_ORIGIN) // BLOCK_DAYS
        n_block = hi_block - lo_block + 1
        rng = np.random.default_rng(BOOT_SEED + (0 if yr == "all" else int(yr)))
        draws = rng.multinomial(n_block, np.repeat(1. / n_block, n_block), size=BOOT_REP)
        shape = (n_block, len(specs))
        sum_by_block = np.zeros(shape)
        count_by_block = np.zeros(shape)
        period = []
        for j, spec in enumerate(specs):
            df = spec.daily.loc[(spec.daily.index >= a) & (spec.daily.index <= b)]
            block = ((df.index.to_numpy() - BLOCK_ORIGIN) // BLOCK_DAYS - lo_block).astype(int)
            sum_by_block[:, j] = np.bincount(block, weights=df, minlength=n_block)
            count_by_block[:, j] = np.bincount(block, minlength=n_block)

            def during(s):
                return s.loc[(s.index >= a) & (s.index <= b)]

            period.append({
                **spec.metadata, "period": yr, "gain": df.mean(), "sessions": len(df),
                "blocks_with_labels": int(np.count_nonzero(count_by_block[:, j])),
                "eligible": int(during(spec.opportunities).sum()), "known": int(during(spec.resolved).sum()),
                "known_core": int(during(spec.raw_history).sum()),
                "worst_unknown": during(spec.low_range).mean(), "best_unknown": during(spec.high_range).mean(),
            })
        num = draws @ sum_by_block
        den = draws @ count_by_block
        val = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        grouped = defaultdict(list)
        for j, row in enumerate(period):
            group = (row["endpoint"], row["test_family"])
            if row["fit_supported"] and row["blocks_with_labels"] >= MIN_BLOCKS:
                grouped[group].append(j)
            row.update({"low95": np.nan, "high95": np.nan, "ci_type": "unavailable", "critical": np.nan})
        for indexes in grouped.values():
            values = val[:, indexes]
            if yr != "all" or inference == "shared":
                limits = np.nanquantile(values, [.025, .975], axis=0).T
                for j, (l, h) in zip(indexes, limits, strict=True):
                    period[j].update(low95=l, high95=h, ci_type="pointwise_28d")
            else:
                point = np.array([period[j]["gain"] for j in indexes])
                sigma = np.nanstd(values, axis=0, ddof=1)
                with_variation = sigma > 0.
                z = np.abs((values[:, with_variation] - point[with_variation]) / sigma[with_variation])
                critical = float(np.nanquantile(np.nanmax(z, axis=1), .95)) if z.shape[1] else 0.
                for j, g, scale in zip(indexes, point, sigma, strict=True):
                    period[j].update(low95=g - critical * scale, high95=g + critical * scale,
                                     ci_type="simultaneous_28d", critical=critical)
        records.extend(period)
    return records


def score_cell(tape, calendar, frame, horizon):
    name = model.artifact(tape.market, frame, horizon)
    calls = pq.read_table(d.ROOT / f"CALLS_{name}.parquet", use_threads=False).to_pandas()
    labels = d.target(tape, calls, frame, d.OUT)
    fit_status = d.load(d.ROOT / f"TRAIN_{name}.json")["fit_learned_comparison"]
    meta = {"market": tape.market, "frame": d.FRAME_LABELS[frame],
            "horizon": horizon if horizon else "1session", "fit_supported": fit_status}
    save_table(f"LABELS_{name}", pd.concat((calls[["day", "decision", "entry_minute", "mark_minute", "maturity"]], labels), axis=1))
    losses = {(family, arm, endpoint): loss_arrays(calls, f"{family}_{arm}", endpoint, labels)
              for family in model.FAMILIES for arm in d.ARMS for endpoint in ("mid_direction", "size")}
    if (frame, horizon) == (1, 1):
        for arm in ("unsigned", "signed"):
            losses[("linear", arm, "quote_direction")] = loss_arrays(calls, f"quote_linear_{arm}", "quote_direction", labels)
    scores = arm_report(meta, calls, labels, losses)
    comparisons = [contrast({
        **meta, "family": family, "endpoint": endpoint, "test_family": test, "test": arm, "control": baseline,
    }, losses[(family, arm, endpoint)], losses[(family, baseline, endpoint)], calls)
        for family in model.FAMILIES for endpoint in ("mid_direction", "size")
        for test, arm, baseline in PRIORITIES]
    if (frame, horizon) == (1, 1):
        comparisons.append(contrast({
            **meta, "family": "linear", "endpoint": "quote_direction", "test_family": "sign",
            "test": "signed", "control": "unsigned",
        }, losses[("linear", "signed", "quote_direction")], losses[("linear", "unsigned", "quote_direction")], calls))
    support, missing, runs = summarize_support(meta, calls, labels, calendar)
    print(f"Scored {name}: {labels.direction.ge(0).sum():,}/{len(labels):,} paired endpoints", flush=True)
    return (calls, labels, fit_status), scores, comparisons, support, missing, runs


def shared_market(market, frames):
    summaries, comparisons, identities = [], [], []
    for fine, coarse in combinations((1, 15, 60), 2):
        fc, fy, fit_fine = frames[fine]
        cc, cy, fit_coarse = frames[coarse]
        common = pd.Index(fc.decision).intersection(pd.Index(cc.decision))
        fi, ci = pd.Index(fc.decision).get_indexer(common), pd.Index(cc.decision).get_indexer(common)
        f, c = fc.iloc[fi].reset_index(drop=True), cc.iloc[ci].reset_index(drop=True)
        yf, yc = fy.iloc[fi].reset_index(drop=True), cy.iloc[ci].reset_index(drop=True)
        pd.testing.assert_frame_equal(f[["day", "decision", "entry_minute", "mark_minute", "maturity"]],
                                      c[["day", "decision", "entry_minute", "mark_minute", "maturity"]])
        pd.testing.assert_frame_equal(yf, yc)
        known = yf.direction.ge(0)
        match_history = f.core & c.core
        meta = {"market": market, "fine": d.FRAME_LABELS[fine], "coarse": d.FRAME_LABELS[coarse], "horizon": 60,
                "fit_supported": fit_fine and fit_coarse}
        for yr in PERIODS:
            ok = np.ones(len(f), dtype=bool) if yr == "all" else f.year.eq(yr).to_numpy()
            summaries.append({**meta, "period": yr, "shared_decisions": int(ok.sum()),
                              "known_targets": int((ok & known).sum()), "both_have_core": int((ok & match_history).sum()),
                              "known_and_both_core": int((ok & known & match_history).sum()),
                              "endpoint_and_label_identity": True})
        identities.append(f[["day", "decision", "entry_minute", "mark_minute", "maturity"]].assign(
            market=market, fine=d.FRAME_LABELS[fine], coarse=d.FRAME_LABELS[coarse],
            known=known, both_have_core=match_history,
        ))
        for population, use in (("all_shared", np.ones(len(f), dtype=bool)), ("both_core", match_history.to_numpy())):
            ff, cf, yf0 = [x.loc[use].reset_index(drop=True) for x in (f, c, yf)]
            ff["core"] = match_history.to_numpy()[use]
            for family in model.FAMILIES:
                for endpoint in ("mid_direction", "size"):
                    for arm in ("unsigned", "signed", "bag", "ordered"):
                        if not len(ff):
                            continue
                        p = f"{family}_{arm}"
                        comparisons.append(contrast({
                            **meta, "family": family, "endpoint": endpoint, "test_family": "clock_transfer",
                            "population": population, "test": f"{arm}_{d.FRAME_LABELS[coarse]}",
                            "control": f"{arm}_{d.FRAME_LABELS[fine]}",
                        }, loss_arrays(cf, p, endpoint, yf0), loss_arrays(ff, p, endpoint, yf0), ff))
                        if arm not in ("signed", "ordered"):
                            continue
                        baseline_name = "unsigned" if arm == "signed" else "bag"
                        for chart, subset in ((d.FRAME_LABELS[fine], ff), (d.FRAME_LABELS[coarse], cf)):
                            comparisons.append(contrast({
                                **meta, "family": family, "endpoint": endpoint, "test_family": "within_shared",
                                "population": population, "chart": chart, "test": arm, "control": baseline_name,
                            }, loss_arrays(subset, p, endpoint, yf0),
                               loss_arrays(subset, f"{family}_{baseline_name}", endpoint, yf0), ff))
    return summaries, comparisons, identities


def daily_calendar(market, pack):
    calls, labels, fit_status = pack
    roster = pq.read_table(d.OLD / f"SESSIONS_{market}.parquet", use_threads=False).to_pandas()
    # A cash half-day still counts as a scheduled session when excluded from the model calendar.
    closed = roster.calendar_status.isin(("documented_closed", "exchange_cash_closed"))
    scheduled = roster.loc[~closed & roster.close_minute.gt(0)].reset_index(drop=True)
    pos = pd.Index(scheduled.close_minute).get_indexer(calls.decision)
    stop = pd.Index(scheduled.close_minute).get_indexer(calls.maturity)
    assert (pos >= 0).all() and (stop > pos).all()
    next_expected = scheduled.close_minute.iloc[pos + 1].to_numpy()
    skipped_count = stop - pos - 1
    same = skipped_count == 0
    assert np.array_equal(same, next_expected == calls.maturity.to_numpy())
    known = labels.direction.ge(0).to_numpy()
    meta = {"market": market, "frame": "1D", "horizon": "1session", "fit_supported": fit_status}
    records = []
    for period in PERIODS:
        mask = np.ones(len(calls), dtype=bool) if period == "all" else calls.year.eq(period).to_numpy()
        records.append({
            **meta, "period": period, "issued": int(mask.sum()), "unbroken": int((mask & same).sum()),
            "known_unbroken": int((mask & same & known).sum()), "crossed_calendar_exclusions": int((mask & ~same).sum()),
            "known_on_cross_exclusion": int((mask & ~same & known).sum()),
            "total_scheduled_exclusions_crossed": int(skipped_count[mask].sum()),
        })
    use = calls.loc[same].reset_index(drop=True)
    y0 = labels.loc[same].reset_index(drop=True)
    paired = []
    for family in model.FAMILIES:
        for endpoint in ("mid_direction", "size"):
            losses = {arm: loss_arrays(use, f"{family}_{arm}", endpoint, y0) for arm in d.ARMS}
            for test, arm, baseline in PRIORITIES:
                paired.append(contrast({
                    **meta, "family": family, "endpoint": endpoint, "test_family": test,
                    "test": arm, "control": baseline, "population": "unbroken_calendar",
                }, losses[arm], losses[baseline], use))
    flags = calls[["day", "year", "decision", "entry_minute", "mark_minute", "maturity"]].assign(
        market=market, immediate_next_scheduled_close=next_expected, scheduled_exclusions_crossed=skipped_count,
        label_known=known,
    )
    return records, paired, flags


def compare_previous(calendar, fresh):
    calls, labels, fit_status = fresh
    hashes = d.load(d.WAVE / "DELIVERY.json")["files"]
    fwd = d.WAVE / "FORWARD_USTech_15.parquet"
    prior = d.WAVE / "CALLS_USTech_15.parquet"
    for path in (fwd, prior):
        assert d.digest(path) == hashes[path.name]
    keys = ["date_id", "t", "side"]
    y0 = pq.read_table(fwd, columns=keys + ["terminal_abs"], use_threads=False).to_pandas()
    p0 = pq.read_table(prior, columns=keys + ["unsigned_mag", "signed_mag"], use_threads=False).to_pandas()
    day_open = calendar.set_index("date_id").open_minute
    old = p0.merge(y0, on=keys, validate="one_to_one").dropna()
    old["decision"] = old.date_id.map(day_open) + old.t
    old["wave_unsigned_loss"] = np.abs(old.unsigned_mag - old.terminal_abs)
    old["wave_signed_loss"] = np.abs(old.signed_mag - old.terminal_abs)
    fields = ["terminal_abs", "wave_unsigned_loss", "wave_signed_loss"]
    old = old.groupby("decision").agg({**{field: "mean" for field in fields}, "side": "size"}).reset_index()
    fresh_errors = pd.DataFrame({"decision": calls.decision, "day": calls.day, "year": calls.year, "abs_bps": labels.abs_bps})
    for family in model.FAMILIES:
        for a in ("unsigned", "signed"):
            fresh_errors[f"{family}_{a}_loss"] = np.abs(calls[f"{family}_{a}_size"] - labels.abs_bps)
    comparison = old.merge(fresh_errors, on="decision", validate="one_to_one")
    comparison["outcome_agrees"] = np.isclose(comparison.terminal_abs, comparison.abs_bps, atol=1e-7, rtol=1e-8)
    rec = []
    for period in PERIODS:
        m = comparison if period == "all" else comparison[comparison.year.eq(period)]
        a = m[m.outcome_agrees & m.side.eq(2)]
        for family in ("wave", *model.FAMILIES):
            gain = a[f"{family}_unsigned_loss"] - a[f"{family}_signed_loss"]
            record = {
                "market": "USTech", "frame": "15m", "horizon_mins": 59, "period": period, "family": family,
                "fit_supported": fit_status, "shared_decisions": len(m), "agree_and_two_prior_sides": len(a),
                "known_in_both_but_different": int((m.abs_bps.notna() & ~m.outcome_agrees).sum()),
                "decisions_with_prior_one_side": int(m.side.eq(1).sum()), "sessions": a.day.nunique(),
                "unsigned_mae": daily(a[f"{family}_unsigned_loss"].to_numpy(), a).mean(),
                "signed_mae": daily(a[f"{family}_signed_loss"].to_numpy(), a).mean(),
                "signed_gain": daily(gain.to_numpy(), a).mean(),
            }
            rec.append(record)
    return rec


def register():
    d.seal("SCORER_SEAL.json", [d.ROOT / "memory_score.py", d.ROOT / "SCORE_ADDENDUM.md"],
           forward_labels_opened=0, bootstrap_draws=BOOT_REP,
           paired_day_block_length=BLOCK_DAYS, simultaneous_axis=["endpoint", "test_family"])


def score():
    d.verify("DESIGN_SEAL.json")
    d.verify("SCORER_SEAL.json")
    d.verify("FORECAST_LOCK.json")
    d.verify_sources()
    out, grades, shared, comparisons, identities = defaultdict(list), [], [], [], []
    daily_checks, daily_flags = [], []
    for market in d.MARKETS:
        tape, cal = d.Tape(market), d.sessions(market)
        assert tape.receipt == d.load(d.ROOT / f"SOURCE_{market}.json")
        h60 = {}
        for fr in d.FRAMES:
            for h in model.experiment_horizons(market, fr):
                (pack, scores, paired, support, missing, runs) = score_cell(tape, cal, fr, h)
                grades.extend(paired)
                for key, rows in (("SCORECARD", scores), ("SUPPORT", support),
                                  ("MISSING_DAYS", missing), ("MISSING_RUNS", runs)):
                    out[key].extend(rows)
                if h == 60:
                    h60[fr] = pack
                if market == "USTech" and fr == 15 and h == 59:
                    out["PRIOR_MATCH"].extend(compare_previous(cal, pack))
                if fr == 1440:
                    cals, daily_pairs, flags = daily_calendar(market, pack)
                    out["DAILY_CALENDAR"].extend(cals)
                    daily_checks.extend(daily_pairs)
                    daily_flags.append(flags)
        summary, pair, clocks = shared_market(market, h60)
        shared.extend(summary)
        comparisons.extend(pair)
        identities.extend(clocks)
    out["PAIRED"] = interval_rows(grades, "main")
    out["SHARED_SUPPORT"], out["SHARED_PAIRED"] = shared, interval_rows(comparisons, "shared")
    out["DAILY_SENSITIVITY"] = interval_rows(daily_checks, "shared")
    for key in PREFIXES:
        save_csv(key, out[key])
    save_table("SHARED_CLOCKS", pd.concat(identities, ignore_index=True))
    save_table("DAILY_CLOCKS", pd.concat(daily_flags, ignore_index=True))
    produced = sorted([*(d.ROOT / f"{key}.csv" for key in PREFIXES), d.ROOT / "SHARED_CLOCKS.parquet",
                       d.ROOT / "DAILY_CLOCKS.parquet",
                       *d.ROOT.glob("LABELS_*.parquet")])
    d.seal("SCORE_SEAL.json", produced, forecast_lock_sha256=d.digest(d.ROOT / "FORECAST_LOCK.json"),
           reserve_opened=False, phase="2018–2021 reused development", max_session=d.LAST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "score"))
    with threadpool_limits(limits=1):
        if parser.parse_args().stage == "register":
            register()
        else:
            score()
