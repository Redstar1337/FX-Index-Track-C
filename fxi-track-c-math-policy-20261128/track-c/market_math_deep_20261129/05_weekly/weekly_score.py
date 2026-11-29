"""Compare issued weekly rules on known and censored outcomes."""
import weekly_data as d
import numpy as np
import pandas as pd

from weekly_fit import GATE_CUT, MEMBERS

PAIRS = [(arm, "ordinary") for arm in ("awr10", "awr14", "awr20", "p80")]
PAIRS += [("awr14", arm) for arm in ("awr10", "awr20", "p80")]
PAIRS += [("hgb_awr14", "hgb_ordinary")]
BASE_PAIRS = [("core_linear", "empirical"), ("hgb_ordinary", "ordinary")]


def score_input():
    d.verify("REGISTRATION.json")
    d.verify("INPUTS.json")
    d.verify("FORECAST_LOCK.json")
    frames = []
    for phase in ("prior", "forward"):
        d.verify(f"OUTCOMES_{phase}.json")
        frames.append(d.read_frame(d.ROOT/f"OUTCOMES_{phase}.parquet"))
    y = pd.concat(frames, ignore_index=True)
    x = d.read_frame(d.ROOT/"CALLS.parquet")
    f = x.merge(y, on=d.KEY, how="left", validate="one_to_one", indicator=True)
    assert f._merge.eq("both").all()
    f["year"] = f.week.str[:4].astype(int)
    late = f.phase.eq("gate") & f.mature_minute.ge(GATE_CUT)
    f.loc[late, "state"] = "post_rehearsal_cut"
    f.loc[late, ["y_lo", "y_hi", "extension_up", "extension_down"]] = np.nan
    f.loc[late, "barrier"] = -1
    return f.drop(columns="_merge")


def pinball(q, y, level=.80):
    return np.maximum(level*(y-q), (1-level)*(q-y))


def pinball_delta(p, q, lo, hi):
    """Gain of p over q with exact/one-sided support for true extension."""
    concrete = pinball(q, lo)-pinball(p, lo)
    at_p = np.maximum(lo, p)
    at_q = np.maximum(lo, q)
    candidates = np.stack((concrete, pinball(q, at_p)-pinball(p, at_p),
                           pinball(q, at_q)-pinball(p, at_q)), axis=1)
    known = lo == hi
    return np.where(known, concrete, np.nan), np.where(known, concrete, candidates.min(axis=1)), np.where(
        known, concrete, candidates.max(axis=1))


def quant_scores(g, arm):
    has = g[f"{arm}_q80"].notna()
    priced = g[has & g.y_lo.notna()]
    hi = priced[f"{arm}_q90"].to_numpy()
    mid = priced[f"{arm}_q80"].to_numpy()
    lo = priced[f"{arm}_q10"].to_numpy()
    assert (hi >= mid).all() and (mid >= lo).all() and (lo >= 0).all()
    y = priced.y_lo.to_numpy()
    exact = priced.state.eq("complete").to_numpy()
    hit = (lo <= y) & (y <= hi)
    probability = g[has & g.y_lo.notna() & g[f"{arm}_p"].notna()]
    p = probability[f"{arm}_p"].to_numpy()
    yy = probability.barrier.to_numpy()
    resolved = yy >= 0
    return {
        "calls": int(has.sum()), "graded_q": int(exact.sum()), "censored_q": int((~exact).sum()),
        "call_without_observed_lower": int(has.sum())-len(priced),
        "pinball80": pinball(mid[exact], y[exact]).mean() if exact.any() else np.nan,
        "interval_score": (hi[exact]-lo[exact]+10*np.maximum(0, lo[exact]-y[exact])+
                           10*np.maximum(0, y[exact]-hi[exact])).mean() if exact.any() else np.nan,
        "mean_band_width": (hi-lo).mean() if len(y) else np.nan,
        "band_coverage": hit[exact].mean() if exact.any() else np.nan,
        "band_coverage_lower": (hit & exact).mean() if len(y) else np.nan,
        "band_coverage_upper": ((hit & exact) | (~exact & (hi >= y))).mean() if len(y) else np.nan,
        "q80_coverage": (y[exact] <= mid[exact]).mean() if exact.any() else np.nan,
        "prob_calls": len(yy), "prob_resolved": int(resolved.sum()), "prob_witnessed": int((yy == 1).sum()),
        "barrier_brier": ((p[resolved]-yy[resolved])**2).mean() if resolved.any() else np.nan,
        "barrier_rate_lo": (yy == 1).mean() if len(yy) else np.nan,
        "barrier_rate_hi": (yy != 0).mean() if len(yy) else np.nan,
        "mean_p": p.mean() if len(p) else np.nan,
    }


def pool_support(g, cohort, row, support, path):
    support.append({
        **row, "cohort": cohort, "roster_weeks": len(g), "clock_available": int(g.available.sum()),
        "awr14_available": int((g.available & g.awr14.notna()).sum()), "all_rulers": int((g.available & g.matched).sum()),
        "complete_targets": int(g.state.eq("complete").sum()), "lower_only": int(g.state.isin(["censored","missing_horizon"]).sum()),
        "empirical_calls": int(g.empirical_q80.notna().sum()), "scale_calls": int(g.awr14_q80.notna().sum()),
        **{reason: int(g.issue_status.eq(reason).sum()) for reason in (
            "no_scheduled_checkpoint", "out_of_analysis_cut", "blocked_decision_calendar", "short_session_clock",
            "native_guard_prefix", "native_guard_target", "missing_prefix", "missing_adr14",
        )},
    })
    exact = g[g.state.eq("complete")]
    lower = g[g.y_lo.notna()]
    path.append({
        **row, "cohort": cohort, "known_lower": len(lower), "complete": len(exact),
        "lower_mean_total": lower.y_lo.mean(), "known_mean_total": exact.y_lo.mean(),
        "q80_total": exact.y_lo.quantile(.8), "median_up": exact.extension_up.median(),
        "median_down": exact.extension_down.median(), "mean_up": exact.extension_up.mean(),
        "mean_down": exact.extension_down.mean(), "barrier_positive": int(lower.barrier.eq(1).sum()),
        "barrier_unknown": int(lower.barrier.lt(0).sum()),
    })


def paired(g, phase, series, checkpoint, horizon, info, primary):
    for trial, control in PAIRS+BASE_PAIRS:
        cols = [f"{arm}_q80" for arm in (trial, control)]
        pair = g[g[cols].notna().all(axis=1) & g.y_lo.notna()]
        if pair.empty:
            continue
        outcomes = pinball_delta(pair[cols[0]].to_numpy(), pair[cols[1]].to_numpy(),
                                 pair.y_lo.to_numpy(), pair.y_hi.to_numpy())
        weeks = pair.week.to_numpy("datetime64[D]").astype(int)
        assert len(np.unique(weeks)) == len(weeks)
        exact, lower, upper = [pd.Series(a, index=weeks) for a in outcomes]
        row = dict(series=series, checkpoint=checkpoint, horizon=horizon, challenger=trial, baseline=control, phase=phase)
        is_primary = phase == "forward" and checkpoint.startswith("S3") and horizon == "W" and (trial, control) in PAIRS
        info.append({**row, "paired": len(pair), "resolved": int(exact.notna().sum()),
                     "gain": exact.mean(), "worst_gain": lower.mean(), "best_gain": upper.mean(),
                     "primary": is_primary, **{
                         f"gain_{y}": exact[pair.year.to_numpy() == y].mean() for y in range(2017, 2022)
                     }})
        if is_primary:
            primary.append((row, exact, lower, upper))


def run():
    x = score_input()
    scores, calibration, supports, path, diffs, primary = [], [], [], [], [], []
    for (series, checkpoint, horizon, phase), g in x.groupby(["series", "checkpoint", "horizon", "phase"], sort=False):
        paired(g, phase, series, checkpoint, horizon, diffs, primary)
        fixed = dict(series=series, checkpoint=checkpoint, horizon=horizon, phase=phase)
        cohorts = [(0, g)] + list(g.groupby("year"))
        for yr, z in cohorts:
            row = {**fixed, "year": int(yr)}
            pool_support(z, "all", row, supports, path)
            for cohort, w in (("all", z), ("matched", z[z.matched & z.available])):
                if cohort == "matched":
                    pool_support(w, cohort, row, supports, path)
                for arm in MEMBERS:
                    if cohort == "all" and arm not in ("empirical", "core_linear"):
                        continue
                    stats = quant_scores(w, arm)
                    scores.append({**row, "cohort": cohort, "arm": arm, **stats})
                    if yr != 0 or phase != "forward" or not stats["prob_calls"]:
                        continue
                    known = w[w[f"{arm}_p"].notna() & w.y_lo.notna()]
                    p = known[f"{arm}_p"].to_numpy()
                    y = known.barrier.to_numpy()
                    index = (p*10).astype("int16").clip(0, 9)
                    for k in range(10):
                        ii = index == k
                        if ii.any():
                            calibration.append({
                                **row, "cohort": cohort, "arm": arm, "bin": k, "rows": int(ii.sum()),
                                "mean_probability": p[ii].mean(), "rate_lo": (y[ii] == 1).mean(),
                                "rate_hi": (y[ii] != 0).mean(),
                            })
    items, exact, lower, upper = zip(*primary, strict=True)
    out = pd.DataFrame(items)
    for i, (tag, vals) in enumerate(zip(("exact", "worst", "best"), (exact, lower, upper), strict=True)):
        result = d.wave.interval_table(items, list(vals), "forward", seed=291105+i)
        out = pd.concat((out, result.drop(columns=list(items[0])).add_prefix(tag+"_")), axis=1)
    out["retained"] = (out.exact_days >= 40) & (out.exact_low > 0) & (out.worst_low > 0) & (out.exact_positive_years >= 3)
    tables = {"SCORECARD.csv": scores, "SUPPORT.csv": supports, "EXTENSIONS.csv": path,
              "CONTRASTS.csv": diffs, "CALIBRATION.csv": calibration, "PRIMARY_INTERVALS.csv": out}
    for filename, rows in tables.items():
        d.write(filename, pd.DataFrame(rows))
    d.seal("SCORES.json", ["FORECAST_LOCK.json", "OUTCOMES_forward.json", *tables],
           primary_tests=len(out), retained=int(out.retained.sum()), forward_period_reused=True)
    print("scored", len(x), "rows and", len(out), "primary contrasts", flush=True)


if __name__ == "__main__":
    run()
