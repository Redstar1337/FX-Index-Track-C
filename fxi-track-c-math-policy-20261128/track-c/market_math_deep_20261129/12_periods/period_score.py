"""Calendar-block scores, exact clock transfers and adverse ambiguity bounds."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations

import period_data as d
import period_models as m
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

YEARS = ("all", 2018, 2019, 2020, 2021)
BLOCK, DRAWS, SEED = 28, 4000, 291129122
ORIGIN = d.old.OUT_FIRST // 1440
CSV = ("SCORECARD", "PAIRED", "MONTHLY_SUPPORT", "RANDOM_LIBRARY", "RANDOM_RANKS",
       "CLOCK_OVERLAP", "ORIGIN_OVERLAP", "CALIBRATION")


def write(name, records):
    p = d.ROOT / (name + ".csv")
    if p.exists():
        raise FileExistsError(p)
    pd.DataFrame(records).to_csv(p, index=False, lineterminator="\n", float_format="%.12g")


def mask(rows, year):
    return np.ones(len(rows), bool) if year == "all" else rows.year.eq(year).to_numpy()


def by_day(x, rows):
    return pd.Series(x, index=rows.day.to_numpy()).groupby(level=0).mean().dropna()


def arm_score(rows, metadata, model):
    p = rows[model].to_numpy(dtype=float)
    y = rows.truth.to_numpy()
    has = np.isfinite(p)
    assert ((p[has] > 0) & (p[has] < 1)).all()
    table = []
    for year in YEARS:
        schedule = mask(rows, year)
        issued = schedule & has
        known = issued & (y >= 0)
        sel = rows.loc[known]
        l = -np.where(y[known] == 1, np.log(p[known]), np.log1p(-p[known]))
        brier = (p[known] - y[known])**2
        if schedule.any():
            table.append({**metadata, "year": year, "arm": model, "eligible": int(schedule.sum()),
                          "issued": int(issued.sum()), "known": int(known.sum()), "days": sel.day.nunique(),
                          "log_loss": by_day(l, sel).mean(), "brier": by_day(brier, sel).mean(),
                          "mean_probability": by_day(p[known], sel).mean(), "event_rate": by_day(y[known], sel).mean()})
    return table


def contrast(rows, meta, test, control, family, lp=None, rp=None):
    a = rows[test].to_numpy(dtype=float) if lp is None else lp
    b = rows[control].to_numpy(dtype=float) if rp is None else rp
    include = np.isfinite(a) & np.isfinite(b)
    y = rows.truth.to_numpy()
    hit, no_hit = np.log(a/b), np.log1p(-a)-np.log1p(-b)
    diff = np.where(y == 1, hit, no_hit)
    observed = include & (y >= 0)
    lower = np.where(y >= 0, diff, np.minimum(hit, no_hit))
    upper = np.where(y >= 0, diff, np.maximum(hit, no_hit))
    return {
        "m": {**meta, "test": test, "control": control, "family": family},
        "g": by_day(diff[observed], rows.loc[observed]),
        "worst": by_day(lower[include], rows.loc[include]),
        "best": by_day(upper[include], rows.loc[include]),
        "issued": rows.loc[include].groupby("day").size(),
        "known": rows.loc[observed].groupby("day").size(),
    }


def intervals(specs):
    all_metrics = []
    final_day = d.old.minute(d.LAST) // 1440
    for period in YEARS:
        lowday = ORIGIN if period == "all" else d.old.minute(f"{period}-01-01") // 1440
        highday = final_day if period in ("all", 2021) else (d.old.minute(f"{period+1}-01-01") // 1440 - 1)
        b0, b1 = (lowday - ORIGIN)//BLOCK, (highday - ORIGIN)//BLOCK
        total = b1-b0+1
        banks = np.random.default_rng(SEED + (0 if period == "all" else period)).multinomial(
            total, [1./total]*total, size=DRAWS)
        n = np.zeros((total, len(specs)))
        top = np.zeros_like(n)
        metrics, family = [], defaultdict(list)
        for j, h in enumerate(specs):
            sub = lambda v: v.loc[(v.index >= lowday) & (v.index <= highday)]
            delta = sub(h["g"])
            block = (delta.index.to_numpy(dtype=int) - ORIGIN)//BLOCK-b0
            n[:, j] = np.bincount(block, minlength=total)
            top[:, j] = np.bincount(block, weights=delta, minlength=total)
            days = len(delta)
            nb = int(np.count_nonzero(n[:, j]))
            metrics.append({**h["m"], "year": period, "gain": delta.mean(), "days": days, "blocks": nb,
                            "issued": int(sub(h["issued"]).sum()), "known": int(sub(h["known"]).sum()),
                            "worst_ambiguous": sub(h["worst"]).mean(), "best_ambiguous": sub(h["best"]).mean(),
                            "lo95": np.nan, "hi95": np.nan})
            if nb >= 8:
                family[(h["m"]["family"], h["m"]["population"])].append(j)
        denom = banks @ n
        all_sample = np.divide(banks @ top, denom, out=np.full((DRAWS, len(specs)), np.nan), where=denom>0)
        for indices in family.values():
            values = all_sample[:, indices]
            if period == "all":
                point = np.array([metrics[i]["gain"] for i in indices])
                se = np.nanstd(values, axis=0, ddof=1)
                ok = se > 0.
                if ok.any():
                    q = (values[:, ok] - point[ok]) / se[ok]
                    critical = np.nanpercentile(np.nanmax(abs(q), axis=1), 95.)
                else:
                    critical = 0.
                lo, hi = point - critical*se, point + critical*se
            else:
                lo, hi = np.nanpercentile(values, [2.5, 97.5], axis=0)
            for a, b, k in zip(lo, hi, indices, strict=True):
                metrics[k].update(lo95=a, hi95=b)
        all_metrics.extend(metrics)
    return all_metrics


def labels_meta(market, frame, branch, population="local"):
    return {"market": market, "frame": frame, "branch": branch, "population": population}


def library_tab(meta, scores, kind):
    # All names are frozen before outcome scores. Rank one is the strongest observed loss.
    all_rows, ranks = [], []
    for year in YEARS:
        data = {row["arm"]: row["log_loss"] for row in scores if row["year"] == year}
        nominal = data[f"{kind}_named"]
        controls = np.array([data[f"{kind}_random_{j:02d}"] for j in range(len(d.BANK))])
        if not np.isfinite(nominal):
            continue
        for j, val in enumerate(controls):
            all_rows.append({**meta, "year": year, "kind": kind, "seeded_index": j,
                             "frequency_translation": d.BANK[j], "nominee_loss": nominal,
                             "control_log_loss": val, "nominee_gain": val - nominal})
        ranks.append({**meta, "year": year, "kind": kind, "rank_among_20": 1 + int((controls < nominal).sum()),
                      "beats_of_19": int((controls > nominal).sum()), "nominee_log_loss": nominal,
                      "mean_placebo_log_loss": controls.mean(), "median_placebo_log_loss": np.median(controls),
                      "best_placebo_log_loss": controls.min(), "worst_placebo_log_loss": controls.max()})
    return all_rows, ranks


def monthly(rows, meta):
    records = []
    dates = pd.to_datetime(rows.day, unit="D").dt.to_period("M").astype(str)
    for month, g in rows.groupby(dates):
        issued = g.ordinary.notna()
        records.append({**meta, "month": month, "eligible": len(g), "days": g.day.nunique(),
                        "known_price_coordinate": int(g.barrier_bps.notna().sum()), "issued": int(issued.sum()),
                        "known_truth": int((issued & g.truth.ge(0)).sum()),
                        "missing_or_ambiguous": int((issued & g.truth.lt(0)).sum()),
                        "positive_with_incomplete_path": int((issued & g.truth.eq(1) & ~g.full_future).sum()),
                        "project_exact_among_issued": int((issued & g.known_project).sum()),
                        "known_break_clock": int(g.break_clock.ge(0).sum())})
    return records


def reliability(rows, meta):
    out = []
    for head in ("ordinary", "period_named", "period_random_selected", "decay_named", "transfer_period_named"):
        if head not in rows:
            continue
        g = rows.loc[rows.truth.ge(0) & rows[head].notna()]
        for k, q in g.groupby((g[head]*10).astype(int)):
            out.append({**meta, "arm": head, "bin_low": k/10., "bin_high": (k+1)/10.,
                        "known": len(q), "date_count": q.day.nunique(),
                        "probability": by_day(q[head].to_numpy(), q).mean(),
                        "event_rate": by_day(q.truth.to_numpy(), q).mean()})
    return out


def score_cell(tape, market, frame, branch):
    ref = m.name(market, frame, branch)
    rows = d.pq.read_table(d.ROOT / f"CALLS_{ref}.parquet", use_threads=False).to_pandas()
    rows["year"] = pd.to_datetime(rows.day, unit="D").dt.year
    selected = rows.loc[rows.ordinary.notna() & rows.known_project].iloc[0]
    lab = d.endpoints(tape, rows, "out")
    rows = pd.concat((rows, lab), axis=1)
    d.table(f"LABELS_{ref}.parquet", rows[["day", "decision", "maturity", "truth", "full_future",
                                           "first_witness_minute", "future_minutes_observed"]])
    arms = [a for a in rows if a in m.COMMON_TYPES or a.startswith(("period_", "decay_", "transfer_", "boost_"))]
    meta = labels_meta(market, frame, branch)
    scores = [q for arm in arms for q in arm_score(rows, meta, arm)]
    pairs = [contrast(rows, meta, v, "price", "ordinary") for v in ("fourier", "cyclic", "ordinary")]
    pairs += [contrast(rows, meta, "period_named", "ordinary", "period_increment")]
    if "boost_named" in rows:
        pairs += [contrast(rows, meta, "boost_named", "boost_ordinary", "period_increment")]
    lib, ranks = [], []
    for kind in ("period", "decay"):
        name = f"{kind}_named"
        if name not in rows:
            continue
        prefs = [f"{kind}_{tag}" for tag in ("near_low", "near_high", "random_selected", "grid_selected")]
        prefs += [f"{kind}_random_{j:02d}" for j in range(len(d.BANK))]
        if kind == "decay":
            prefs += ["decay_ordinary"]
            pairs += [contrast(rows, meta, name, "ordinary", "decay_increment")]
        comparisons = [contrast(rows, meta, name, base, kind + "_specificity") for base in prefs]
        pairs.extend(comparisons)
        lis, rng = library_tab(meta, scores, kind)
        lib.extend(lis)
        ranks.extend(rng)
    if branch == "session":
        section = labels_meta(market, frame, branch, "frozen_EURUSD5_transfer")
        for arm in ("period_named", "period_random_selected", "decay_named"):
            pairs.append(contrast(rows, section, "transfer_" + arm, "transfer_ordinary", "frozen_transfer"))
        pairs.append(contrast(rows, section, "transfer_ordinary", "ordinary", "recalibration_gap"))
        if frame == 1:
            non_native = rows.loc[rows.elapsed.mod(5).ne(0)]
            section = {**section, "population": "7min_times_off_5min_lattice"}
            for arm in ("period_named", "period_random_selected", "decay_named"):
                pairs.append(contrast(non_native, section, "transfer_" + arm, "transfer_ordinary", "frozen_transfer"))
    k = int(selected.name)
    witness = {**meta, "decision_utc": pd.Timestamp(int(selected.decision), unit="m", tz="UTC").isoformat(),
               "origin_utc": pd.Timestamp(int(selected.open_minute), unit="m", tz="UTC").isoformat(),
               "barrier_bps": float(selected.barrier_bps), "anchor_mid": float(selected.anchor),
               "clock_origin_age": float(selected.coordinate), "ordinary_probability": float(selected.ordinary),
               "nominated_period_probability": float(selected.period_named), "earlier_selected_probability": float(selected.period_random_selected),
               "truth": int(rows.truth.iat[k]), "first_closed_crossing_witness_minute": int(rows.first_witness_minute.iat[k])}
    if branch in ("break", "break_var"):
        witness["origin_utc"] = pd.Timestamp(int(selected.break_clock), unit="m", tz="UTC").isoformat()
    issued = rows.ordinary.notna()
    print(f"Scored {ref}: {(issued & rows.truth.ge(0)).sum():,}/{issued.sum():,} issued labels", flush=True)
    return rows, scores, pairs, lib, ranks, witness


def exact_pairs(a, b, who):
    keys = pd.Index(a.decision).intersection(pd.Index(b.decision))
    xa = a.set_index("decision", drop=False).loc[keys].reset_index(drop=True)
    xb = b.set_index("decision", drop=False).loc[keys].reset_index(drop=True)
    assert len(keys) == len(xa) == len(xb)
    checks = ["day", "decision", "maturity", "anchor", "barrier_bps", "truth", "future_minutes_observed"]
    pd.testing.assert_frame_equal(xa[checks], xb[checks])
    shared_history = xa.ordinary.notna() & xb.ordinary.notna()
    return xa, xb, shared_history


def transfers(market, matrices, paired):
    exact, origin = [], []
    for chart_a, chart_b in combinations(d.FRAMES, 2):
        a, b = matrices[(chart_a, "session")], matrices[(chart_b, "session")]
        xa, xb, good = exact_pairs(a, b, market)
        meta = labels_meta(market, f"{chart_a}/{chart_b}", "session", "exact_shared_lattice")
        for year in YEARS:
            use = mask(xa, year)
            exact.append({**meta, "year": year, "shared_decisions": int(use.sum()),
                          "issued_by_both": int((use & good).sum()), "known_both": int((use & good & xa.truth.ge(0)).sum()),
                          "all_chart_a": int(mask(a, year).sum()), "all_chart_b": int(mask(b, year).sum()),
                          "endpoints_identical": True})
        for variant in ("ordinary", "period_named"):
            paired.append(contrast(xa, meta, f"{variant}_{chart_b}", f"{variant}_{chart_a}", "chart_transfer",
                                   xb[variant].to_numpy(dtype=float), xa[variant].to_numpy(dtype=float)))
        for numeric, p in ((chart_a, xa), (chart_b, xb)):
            paired.append(contrast(p.loc[good].reset_index(drop=True), {**meta, "evaluated_frame": numeric},
                                   "period_named", "ordinary", "within_shared_lattice"))
    if market in d.EXTRA_MARKETS:
        for first, second in (("session", "break"), ("session", "session_var"), ("break", "break_var")):
            a, b = matrices[(5, first)], matrices[(5, second)]
            xa, xb, good = exact_pairs(a, b, market)
            meta = labels_meta(market, 5, f"{first}/{second}", "exact_shared_origin_support")
            for year in YEARS:
                sub = mask(xa, year)
                origin.append({**meta, "year": year, "shared_decisions": int(sub.sum()), "both_origin_ready": int((sub & good).sum()),
                               "known_both": int((sub & good & xa.truth.ge(0)).sum())})
            for variant in ("ordinary", "period_named"):
                paired.append(contrast(xa, meta, f"{variant}_{second}", f"{variant}_{first}", "origin_transfer",
                                       xb[variant].to_numpy(dtype=float), xa[variant].to_numpy(dtype=float)))
    return exact, origin


def register():
    d.seal("SCORER_SEAL.json", [d.ROOT / "period_score.py"], horizon_minutes=d.HORIZON, bootstrap_draws=DRAWS,
           common_calendar_block_days=BLOCK, forward_outcomes_opened=0)


def run():
    for key in ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json", "SCORER_SEAL.json", "FORECAST_LOCK.json"):
        d.verify(key)
    d.inputs()
    score, paired, month, library, rank, exact, origin, rel, traces = ([] for _ in range(9))
    for market in d.MARKETS:
        tape = d.old.Tape(market)
        assert tape.receipt == d.read(d.ROOT / f"SOURCE_{market}.json")["tape"]
        matrices = {}
        for frame in d.FRAMES:
            for branch in m.branches(market, frame):
                rows, scores, pairs, lib, ranks, tracer = score_cell(tape, market, frame, branch)
                meta = labels_meta(market, frame, branch)
                matrices[(frame, branch)] = rows
                score.extend(scores)
                paired.extend(pairs)
                month.extend(monthly(rows, meta))
                library.extend(lib)
                rank.extend(ranks)
                rel.extend(reliability(rows, meta))
                traces.append(tracer)
        x, z = transfers(market, matrices, paired)
        exact.extend(x)
        origin.extend(z)
    for key, records in zip(CSV, (score, intervals(paired), month, library, rank, exact, origin, rel), strict=True):
        write(key, records)
    d.save(d.ROOT / "PROBABILITY_EXAMPLES.json", traces)
    paths = [d.ROOT / (n + ".csv") for n in CSV] + sorted(d.ROOT.glob("LABELS_*.parquet"))
    d.seal("SCORE_SEAL.json", paths + [d.ROOT / "PROBABILITY_EXAMPLES.json"],
           forecast_lock_sha256=d.digest(d.ROOT / "FORECAST_LOCK.json"), reserve_opened=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "score"))
    with threadpool_limits(limits=1):
        {"register": register, "score": run}[parser.parse_args().stage]()
