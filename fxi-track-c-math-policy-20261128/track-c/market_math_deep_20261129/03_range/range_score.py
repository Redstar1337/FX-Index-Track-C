"""Score frozen central range intervals and the retained symmetric price corridor."""
import argparse
from collections import defaultdict

import range_inputs as s
import range_fit as f
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PAIR = (("trailing", "clock"), ("ewma", "trailing"), ("har", "clock"), ("har", "trailing"),
        ("har", "ewma"), ("har_context", "har"), ("tree", "har"), ("tree_context", "tree"),
        ("tree_context", "trailing"), ("tree_path", "tree_context"))
US_PAIRS = (("stock_pooled", "stock_local_matched"), ("stock_leave_one_out", "stock_local_matched"))
YEARS = ("all", 2018, 2019, 2020, 2021)
FILES = ("SCORECARD", "PAIRED", "COVERAGE", "PRIOR_USTECH", "US_MATCH", "WEEKLY_SUPPORT")
SEED, BLOCK, DRAWS = 29112930, 28, 3000
ORIGIN = s.old.OUT_FIRST // 1440


def csv(name, rows):
    path = s.ROOT / f"{name}.csv"
    if path.exists():
        raise FileExistsError(path)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def score_interval(y, lo, hi):
    return hi - lo + 10. * (np.maximum(lo - y, 0.) + np.maximum(y - hi, 0.))


def pin80(y, q):
    return np.maximum(.8 * (y - q), .2 * (q - y))


def bands(rows, arm):
    return tuple(rows[f"{arm}_{q}"].to_numpy(dtype=float) for q in s.QUANTILES)


def daily(var, rows):
    return pd.Series(var, index=rows.day.to_numpy()).groupby(level=0).mean().dropna()


def period_mask(rows, period):
    return np.ones(len(rows), dtype=bool) if period == "all" else rows.year.eq(period).to_numpy()


def numeric_metrics(rows, meta, arm):
    y = rows.y.to_numpy()
    lo, md, q80, hi = bands(rows, arm)
    issued = np.isfinite(hi)
    if issued.any():
        assert np.isfinite(lo[issued]).all() and (lo[issued] <= md[issued]).all()
        assert (md[issued] <= q80[issued]).all() and (q80[issued] <= hi[issued]).all()
    out = []
    subsets = [(yr, "all", period_mask(rows, yr)) for yr in YEARS]
    if meta["population"] == "available":
        subsets.extend(("all", r, rows.regime.eq(r).to_numpy()) for r in ("low", "middle", "high", "missing"))
    for period, regime, sub in subsets:
        use = sub & issued & np.isfinite(y)
        eligible = int(sub.sum())
        if not eligible:
            continue
        g = rows.loc[use]
        lo0, hi0, y0 = lo[use], hi[use], y[use]
        out.append({
            **meta, "arm": arm, "period": period, "regime": regime, "eligible": eligible,
            "issued": int((sub & issued).sum()), "resolved": len(g), "days": g.day.nunique(),
            "interval_score_bps": daily(score_interval(y0, lo0, hi0), g).mean(),
            "coverage": daily((lo0 <= y0) & (y0 <= hi0), g).mean(),
            "under_lower": daily(y0 < lo0, g).mean(), "above_upper": daily(y0 > hi0, g).mean(),
            "width_bps": daily(hi0 - lo0, g).mean(), "median_absolute_error_bps": daily(np.abs(y0 - md[use]), g).mean(),
            "q80_pinball_bps": daily(pin80(y0, q80[use]), g).mean(), "q80_coverage": daily(y0 <= q80[use], g).mean(),
        })
    return out


def contrast(rows, meta, arm, base, metric="interval_score_bps"):
    y = rows.y.to_numpy()
    if metric == "interval_score_bps":
        a, _, _, b = bands(rows, arm)
        x, _, _, z = bands(rows, base)
        include = np.isfinite(b) & np.isfinite(z)
        diff = lambda v: score_interval(v, x, z) - score_interval(v, a, b)
        breakpoints = [np.zeros(len(rows)), a, b, x, z]
    else:
        a = rows[f"{arm}_p80"].to_numpy(dtype=float)
        b = rows.legacy_q80.to_numpy(dtype=float)
        div = rows.b.to_numpy() if metric.endswith("normalized") else np.ones(len(rows))
        include = np.isfinite(a) & np.isfinite(b) & (div > 0.)
        diff = lambda v: (pin80(v, b) - pin80(v, a)) / div
        breakpoints = [np.zeros(len(rows)), a, b]
    delta = diff(y)
    extremal = np.stack([diff(v) for v in breakpoints])
    low = np.where(np.isfinite(y), delta, extremal.min(axis=0))
    high = np.where(np.isfinite(y), delta, extremal.max(axis=0))
    resolved = include & np.isfinite(y)
    return dict(
        meta={**meta, "test": arm, "control": base, "metric": metric}, gain=daily(delta[resolved], rows.loc[resolved]),
        worst=daily(low[include], rows.loc[include]), best=daily(high[include], rows.loc[include]),
        eligible=rows.loc[include].groupby("day").size(), known=rows.loc[resolved].groupby("day").size(),
    )


def intervals(tests):
    record = []
    final = s.d(s.LAST) // 1440
    for year in YEARS:
        lower = ORIGIN if year == "all" else s.d(f"{year}-01-01") // 1440
        upper = final if year in ("all", 2021) else s.d(f"{year}-12-31") // 1440
        b0, b1 = (lower - ORIGIN) // BLOCK, (upper - ORIGIN) // BLOCK
        blocks = b1 - b0 + 1
        draws = np.random.default_rng(SEED + (0 if year == "all" else year)).multinomial(
            blocks, [1. / blocks] * blocks, size=DRAWS)
        num = np.zeros((blocks, len(tests)))
        den = np.zeros_like(num)
        output, families = [], defaultdict(list)
        for i, ts in enumerate(tests):
            section = lambda v: v.loc[(v.index >= lower) & (v.index <= upper)]
            gains = section(ts["gain"])
            known, eligible = section(ts["known"]).sum(), section(ts["eligible"]).sum()
            hi, lo = section(ts["best"]).mean(), section(ts["worst"]).mean()
            pos = (gains.index.to_numpy() - ORIGIN) // BLOCK - b0
            num[:, i] = np.bincount(pos, gains, minlength=blocks)
            den[:, i] = np.bincount(pos, minlength=blocks)
            meta = ts["meta"]
            nblocks = int(np.count_nonzero(den[:, i]))
            output.append({**meta, "period": year, "gain": gains.mean(), "known": int(known), "eligible": int(eligible),
                           "sessions": len(gains), "blocks": nblocks, "worst_missing": lo, "best_missing": hi,
                           "low95": np.nan, "high95": np.nan})
            if nblocks >= 8 and meta["fit_supported"]:
                families[(meta["target"], meta["metric"], meta["population"])].append(i)
        denominator = draws @ den
        samples = np.divide(draws @ num, denominator, out=np.full((DRAWS, len(tests)), np.nan),
                            where=denominator > 0)
        for inds in families.values():
            val = samples[:, inds]
            if year == "all":
                mean = np.array([output[i]["gain"] for i in inds])
                sig = np.nanstd(val, axis=0, ddof=1)
                useful = sig > 0
                if useful.any():
                    z = np.abs((val[:, useful] - mean[useful]) / sig[useful])
                    critical = np.nanpercentile(np.nanmax(z, axis=1), 95.)
                else:
                    critical = 0.
                lo, hi = mean - critical * sig, mean + critical * sig
            else:
                lo, hi = np.nanpercentile(val, [2.5, 97.5], axis=0)
            for i, l, h in zip(inds, lo, hi, strict=True):
                output[i].update(low95=l, high95=h)
        record.extend(r for r in output if r["eligible"])
    return record


def attributes(market, frame, target, supported, population="available"):
    return {"market": market, "frame": frame, "target": target, "fit_supported": supported,
            "population": population}


def assess(rows, meta, metrics, paired, pairs=PAIR, arms=f.ARMS):
    for arm in arms:
        metrics.extend(numeric_metrics(rows, meta, arm))
    paired.extend(contrast(rows, meta, arm, control) for arm, control in pairs)


def coverage(rows, meta):
    results = []
    for year in YEARS:
        g = rows.loc[period_mask(rows, year)]
        if not len(g):
            continue
        know = g.y.notna()
        gap_days = g.groupby("day").y.count()
        days = pd.to_datetime(gap_days.index[gap_days.eq(0)], unit="D")
        results.append({
            **meta, "period": year, "eligible": len(g), "known_target": int(know.sum()),
            "missing_target": int((~know).sum()), "model_ready": int(g.support.sum()),
            "matched_archive_or_indicator_ready": int(g.project_exact.sum()), "strict_trailing20": int(g.strict20.sum()),
            "known_model_ready": int((g.support & know).sum()), "issued_clock": int(g.clock_p90.notna().sum()),
            "days_full_target_gap": len(days), "first_full_gap": str(days[0].date()) if len(days) else None,
            "last_full_gap": str(days[-1].date()) if len(days) else None,
        })
    return results


def cell(market, frame, target, price, metrics, paired, supports, clocks):
    tag = f.name(market, frame, target)
    rows = s.pq.read_table(s.ROOT / f"CALL_{tag}.parquet", use_threads=False).to_pandas()
    details = s.load(s.ROOT / f"TRAIN_{tag}.json")
    y = s.join_mature(price, rows, "out")
    rows["y"] = y
    assert ((y >= 0) | ~np.isfinite(y)).all()
    key = ["market", "frame", "target", "decision", "maturity", "day", "y"]
    s.parquet(s.ROOT / f"LABEL_{tag}.parquet", rows[key])
    meta = attributes(market, frame, target, details["fitted"])
    assess(rows, meta, metrics, paired)
    supports.extend(coverage(rows, meta))
    if frame in ("5m", "15m"):
        key = market, target
        know = rows[["decision", "maturity", "day", "y"]]
        if key in clocks:
            pd.testing.assert_frame_equal(know, clocks[key])
        else:
            clocks[key] = know
        legacy = s.pq.read_table(s.ZETA / f"FORWARD_{market}.parquet",
                                  columns=["decision_ms", "max15", "range15", "rv15"], use_threads=False).to_pandas()
        field = {"excursion15": "max15", "span15": "range15", "sigma15": "rv15"}[target]
        historical = pd.Series(legacy[field].to_numpy(), index=legacy.decision_ms // s.old.MILLIS)
        aligned = rows.decision.map(historical)
        np.testing.assert_allclose(y, np.sqrt(aligned) if field == "rv15" else aligned, rtol=1e-10, atol=1e-9, equal_nan=True)
    if target == "excursion15":
        known = rows.legacy_q80.notna() & rows.y.notna()
        z = rows.loc[known].copy()
        for yr in YEARS:
            g = z.loc[period_mask(z, yr)]
            metrics.append({**meta, "arm": "retained_symmetric", "period": yr, "regime": "all", "eligible": len(g),
                            "issued": len(g), "resolved": len(g), "days": g.day.nunique(),
                            "q80_pinball_bps": daily(pin80(g.y.to_numpy(), g.legacy_q80.to_numpy()), g).mean(),
                            "q80_coverage": daily(g.y.le(g.legacy_q80).to_numpy(), g).mean(),
                            "width_bps": 2. * daily(g.legacy_q80.to_numpy(), g).mean()})
        m = {**meta, "population": "retained_corridor"}
        for arm in ("clock", "trailing", "ewma", "har", "har_context", "tree", "tree_context", "tree_path"):
            for metric in ("symmetric_pinball_bps", "symmetric_pinball_normalized"):
                paired.append(contrast(rows, m, arm, "retained_symmetric", metric))
    print(f"Scored {tag}: {np.isfinite(y).sum()}/{len(y)} outcomes", flush=True)
    return rows


def prior_study(datasets, metrics, paired):
    old = s.pq.read_table(s.WAVE / "DAILY_pilot_CALLS.parquet", use_threads=False).to_pandas()
    old = old[old.year.ge(2018)].copy()
    names = {v: k for k, v in s.STOCKS.items()}
    old["market"] = old.member.map(names).fillna(old.member)
    native = pd.concat([df[["market", "day", "decision", "maturity", "y"]]
                        for (market, target), df in datasets.items() if target == "daily"], ignore_index=True)
    native["u"] = native.maturity // 1440
    old = old.merge(native, left_on=["market", "date_id", "u"], right_on=["market", "day", "u"],
                    how="left", validate="one_to_one")
    graded = old.dropna(subset=["y", "local_lo", "local_hi", "all_lo", "all_hi"])
    full = graded.loc[graded.market.eq("USTech")]
    assert len(full) == 565
    common = graded.loc[graded.year.le(2020) & graded.u.le(s.d("2020-12-31") // 1440)]
    sets = [set(zip(g.date_id, g.u)) for _, g in common.groupby("region")]
    exact = set.intersection(*sets)
    assert len(exact) == 393
    out = []
    for pop, g in (("old_565", full), ("common_393", full.loc[[tuple(k) in exact for k in zip(full.date_id, full.u)]])):
        sample = datasets[("USTech", "daily")]
        keep = sample.loc[sample.decision.isin(g.decision)].sort_values("decision")
        old_sorted = g.sort_values("decision")
        np.testing.assert_array_equal(keep.decision, old_sorted.decision)
        np.testing.assert_array_equal(keep.maturity, old_sorted.maturity)
        assert keep.strict20.all()
        meta = attributes("USTech", "1D", "daily", True, pop)
        assess(keep, meta, metrics, paired)
        for arm in ("emp", "local", "all"):
            lo, hi = old_sorted[f"{arm}_lo"] * 10000., old_sorted[f"{arm}_hi"] * 10000.
            y = old_sorted.y
            out.append({"population": pop, "model": f"wave_{arm}", "rows": len(y),
                        "score_bps": score_interval(y, lo, hi).mean(), "coverage": ((lo <= y) & (y <= hi)).mean(),
                        "width_bps": (hi - lo).mean()})
        for arm in f.ARMS:
            lo, _, _, hi = bands(keep, arm)
            out.append({"population": pop, "model": arm, "rows": len(keep),
                        "score_bps": score_interval(keep.y, lo, hi).mean(),
                        "coverage": ((lo <= keep.y) & (keep.y <= hi)).mean(), "width_bps": (hi - lo).mean()})
    return out


def stock_study(datasets, metrics, paired):
    support = []
    for target in ("daily", "weekly"):
        trio = [datasets[(name, target)] for name in s.STOCKS]
        good = [d.loc[d.stock_local_matched_p90.notna() & d.y.notna()] for d in trio]
        common, n = f.intersect(good)
        for stock, rows, orig in zip(s.STOCKS, common, trio, strict=True):
            support.append({"market": stock, "target": target, "available": len(orig), "known": int(orig.y.notna().sum()),
                            "matched_known": n})
            meta = attributes(stock, orig.frame.iat[0], target, len(rows) > 0, "stock_matched")
            assess(rows, meta, metrics, paired, US_PAIRS, f.POOL)
        full = pd.concat(common, ignore_index=True)
        meta = attributes("US_three", trio[0].frame.iat[0], target, len(full) > 0, "stock_matched")
        assess(full, meta, metrics, paired, US_PAIRS, f.POOL)
    return support


def register():
    s.seal("SCORER_SEAL.json", [s.ROOT / "range_score.py"], bootstrap_draws=DRAWS, block_calendar_days=BLOCK,
           forward_labels_opened=0)


def run():
    for seal in ("DESIGN_SEAL.json", "SCORER_SEAL.json", "FORECAST_LOCK.json"):
        s.verify(seal)
    s.source_pins()
    scores, paired, supports, clocks, longer = [], [], [], {}, {}
    for market in s.MARKETS:
        tape = s.old.Tape(market)
        cal = s.calendar(market)
        for frame in ("5m", "15m"):
            for target in s.TRACKS[:3]:
                cell(market, frame, target, tape, scores, paired, supports, clocks)
        for spec, (_, target) in s.native_longer(s.session_prices(tape, cal), market).items():
            frame = "1D" if spec == "daily" else "1W"
            longer[(market, spec)] = cell(market, frame, spec, target, scores, paired, supports, clocks)
    stocks, _ = s.stock_sources(s.calendar("USA500"))
    for market, tab in stocks.items():
        for spec, (_, target) in s.native_longer(tab, market).items():
            frame = "1D" if spec == "daily" else "1W"
            longer[(market, spec)] = cell(market, frame, spec, target, scores, paired, supports, clocks)
    previous = prior_study(longer, scores, paired)
    us = stock_study(longer, scores, paired)
    intervals_out = intervals(paired)
    for filename, rows in zip(FILES, (scores, intervals_out, supports, previous, us,
                                     [row for row in supports if row["target"] == "weekly"]), strict=True):
        csv(filename, rows)
    fk = s.verify("FORECAST_LOCK.json")
    check = {
        "status": "PASS", "forecast_lock_sha256": s.digest(s.ROOT / "FORECAST_LOCK.json"),
        "cells": len(list(s.ROOT.glob("CALL_*.parquet"))), "forecasts": sum(x["eligible"] for x in supports if x["period"] == "all"),
        "known_targets": sum(x["known_target"] for x in supports if x["period"] == "all"),
        "shared_exact_15m_target_pairs": sum(len(v) for v in clocks.values()),
        "shared_unique_intraday_decisions": sum(len(v) for k, v in clocks.items() if k[1] == "excursion15"),
        "legacy_565_and_393_reproduced": True, "tape_15m_outcomes_read_back": True,
        "gcc_primary_labels": s.load(s.ROOT / "GCC_METADATA.json")["fit_rehearsal_development_pairs"],
        "us_source_latest": "2020-12-31", "reserve_opened": fk["reserve_opened"],
    }
    s.save(s.ROOT / "VERIFICATION.json", check)
    s.seal("SCORE_SEAL.json", [s.ROOT / (p + ".csv") for p in FILES]
           + sorted(s.ROOT.glob("LABEL_*.parquet")) + [s.ROOT / "VERIFICATION.json"],
           forecast_lock_sha256=check["forecast_lock_sha256"], reserve_opened=False)
    print(check, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "score"))
    with threadpool_limits(limits=1):
        {"register": register, "score": run}[parser.parse_args().action]()
