"""Matched first-passage, calibrated bins, grid reach and changed-action readback."""
import fibonacci_data as d
import numpy as np
import pandas as pd

from fibonacci_fit import ARMS, EQ, HEADS, key

PAIRS = (("continuous", "price"), ("exact", "continuous"), *[("exact", s) for s in d.GRID[1:]])
ALLOWED = np.array([1, 2, 4], dtype="uint8")
TRUTH = np.eye(3)


def daily(values, dates):
    return pd.Series(values, copy=False).groupby(dates, sort=True).mean()


def probabilities(f, family, horizon, arm):
    a = f[[key(family, horizon, arm, i) for i in range(3)]].to_numpy("float64")
    assert np.isfinite(a).all() and np.allclose(a.sum(axis=1), 1.)
    return a


def allowed(b):
    assert np.isfinite(b).all()
    q = (b.astype("uint8")[:, None] & ALLOWED) != 0
    assert q.any(axis=1).all()
    return q


def loss_delta(a, b, mask, dates):
    known = mask.sum(axis=1) == 1
    delta = np.sum(b*b-a*a, axis=1)[:, None] + 2*(a-b)
    v = delta[np.arange(len(delta)), mask.argmax(axis=1)]
    lo = np.where(mask, delta, np.inf).min(axis=1)
    hi = np.where(mask, delta, -np.inf).max(axis=1)
    return daily(np.where(known, v, np.nan), dates).dropna(), daily(lo, dates), daily(hi, dates)


def annual(s):
    stamp = pd.to_datetime(s.index, unit="D").year
    return {f"y{y}": float(s[stamp == y].mean()) for y in range(2018, 2022)}


def calibration(g, prob, mask, meta):
    out = []
    assured = mask.sum(axis=1) == 1
    for cls, title in enumerate(("favorable", "adverse", "expiry_or_neither")):
        bins = np.floor(prob[:, cls]*10).astype(int).clip(0, 9)
        for k in np.unique(bins):
            keep = bins == k
            out.append({**meta, "class": title, "bin": int(k), "rows": int(keep.sum()),
                        "mean_p": prob[keep, cls].mean(),
                        "rate_lo": (assured[keep] & mask[keep, cls]).mean(),
                        "rate_hi": mask[keep, cls].mean()})
    return out


def grade_scores(f, market, frame, output, calibrations, deltas, primary):
    for cohort, g in (("all", f), ("visits", f[f.first_visit]), ("visits_aligned", f[f.first_visit & f.side_aligned.eq(1)])):
        dates = g.date_id.to_numpy()
        for model, horizon in HEADS:
            mask = allowed(g[EQ[horizon]].to_numpy())
            n = mask.sum(axis=1)
            known = n == 1
            meta = dict(market=market, frame=frame, cohort=cohort, model=model, horizon=horizon)
            p = {name: probabilities(g, model, horizon, name) for name in ARMS}
            for arm, prob in p.items():
                v = (prob**2).sum(axis=1) + 1-2*prob[np.arange(len(prob)), mask.argmax(axis=1)]
                losses = daily(np.where(known, v, np.nan), dates)
                output.append({
                    **meta, "arm": arm, "graded_sides": int(known.sum()), "all_sides": len(known),
                    "days": len(losses), "brier": losses.mean(),
                    "definite_favorable": int((known & mask[:, 0]).sum()),
                    "definite_adverse": int((known & mask[:, 1]).sum()),
                    "definite_neither": int((known & mask[:, 2]).sum()),
                    "mean_favorable": prob[:, 0].mean(), "mean_adverse": prob[:, 1].mean(),
                    **annual(losses),
                })
                if cohort == "visits" and horizon == 60:
                    calibrations.extend(calibration(g, prob, mask, {**meta, "arm": arm}))
            for trial, control in PAIRS:
                exact, lower, upper = loss_delta(p[trial], p[control], mask, dates)
                pair = {**meta, "challenger": trial, "benchmark": control}
                deltas.append({
                    **pair, "sides": len(g), "resolved_sides": int(known.sum()), "days": len(exact),
                    "gain": exact.mean(), "worst_gain": lower.mean(), "best_gain": upper.mean(), **annual(exact),
                })
                if cohort == "visits" and horizon == 60:
                    primary.append((pair, exact, lower, upper))


def action_cash(a, longs, shorts):
    return np.where(a == 1, longs, np.where(a == -1, shorts, 0.))


def action_scores(actions, f, market, frame, output, annual_delta):
    cols = d.CLOCK_KEY+["net", "stress", "entry_status"]
    joined = actions.merge(f.loc[f.side.eq(1), cols], on=d.CLOCK_KEY, validate="one_to_one")
    joined = joined.merge(f.loc[f.side.eq(-1), cols], on=d.CLOCK_KEY, validate="one_to_one", suffixes=("_long","_short"))
    assert len(joined) == len(actions)
    for cohort, a in (("all", joined), ("visits", joined[joined.first_visit])):
        dates = a.date_id.to_numpy()
        for mdl in ("hgb", "linear"):
            for trial, control in PAIRS:
                s, b = a[f"{mdl}_{trial}"].to_numpy(), a[f"{mdl}_{control}"].to_numpy()
                changed = s != b
                cash_a = action_cash(s, a.net_long.to_numpy(), a.net_short.to_numpy())
                cash_b = action_cash(b, a.net_long.to_numpy(), a.net_short.to_numpy())
                delta = np.where(changed, cash_a-cash_b, 0.)
                stress_a = action_cash(s, a.stress_long.to_numpy(), a.stress_short.to_numpy())
                stress_b = action_cash(b, a.stress_long.to_numpy(), a.stress_short.to_numpy())
                stress = np.where(changed, stress_a-stress_b, 0.)
                priced = changed & np.isfinite(delta)
                unresolved = int((changed & ~np.isfinite(delta)).sum())
                subtotal = np.nansum(delta)
                annual_gain = daily(np.nan_to_num(delta, nan=0), dates)
                row = dict(market=market, frame=frame, cohort=cohort, family=mdl, challenger=trial, benchmark=control)
                output.append({
                    **row, "clocks": len(a), "changed": int(changed.sum()), "priced_changed": int(priced.sum()),
                    "unpriced_changed": unresolved, "trial_long": int((s == 1).sum()), "trial_short": int((s == -1).sum()),
                    "benchmark_long": int((b == 1).sum()), "benchmark_short": int((b == -1).sum()),
                    "changed_to_long": int((changed & (s == 1)).sum()), "changed_to_short": int((changed & (s == -1)).sum()),
                    "changed_to_pass": int((changed & (s == 0)).sum()),
                    "normal_known_sum_bp": subtotal, "stress_known_sum_bp": np.nansum(stress),
                    "trial_priced_mean_bp": np.nanmean(cash_a), "benchmark_priced_mean_bp": np.nanmean(cash_b),
                    "known_mean_bp_per_clock": subtotal/len(a),
                    "known_bp_per_priced_change": delta[priced].mean() if priced.any() else np.nan,
                    "mean_unknown_delta_to_erase_bp": -subtotal/unresolved if unresolved else np.nan,
                    **annual(annual_gain),
                })
                if cohort == "visits":
                    annual_delta.append((row, annual_gain))
    return joined


def support_rows(m, fr, roster, f, visits, support, indicator_support, reach):
    feature_file = d.load(d.ROOT/f"FEATURES_{m}_{fr}.parquet",
                          columns=["year", "project_match", "context_match", *d.PROJECT, *d.CONTEXT_FIELDS])
    for years, group in roster.groupby("year"):
        v = visits[visits.year.eq(years)]
        if years >= 2018:
            o = f[f.year.eq(years)]
            n_resolved = int(np.isin(o.eqmask, ALLOWED).sum())
        else:
            n_resolved = np.nan
        support.append(dict(
            market=m, frame=fr, year=years, scheduled=len(group), first_visit=int(v.first_visit.sum()),
            resolved_forward_sides=n_resolved, bases=v.confirm_minute.nunique(),
            **{title: int(group.state.eq(i).sum()) for i, title in enumerate(d.STATES)}
        ))
        ins = feature_file[feature_file.year.eq(years)]
        indicator_support.append({
            "market": m, "frame": fr, "year": years, "active_sides": len(ins),
            "project_join": int(ins.project_match.sum()), "context_join": int(ins.context_match.sum()),
            **{title: int(ins[title].notna().sum()) for title in (*d.PROJECT, *d.CONTEXT_FIELDS)},
        })
        for grid in d.GRID:
            counters = v[[f"visited_{grid}_{i}" for i in range(6)]].to_numpy()
            at_exact = v[[f"visited_exact_{i}" for i in range(6)]].any(axis=1).to_numpy()
            at_grid = counters.any(axis=1)
            overlaps = int((at_exact & at_grid).sum())
            reach.append({
                "market": m, "frame": fr, "year": years, "grid": grid, "active": len(v), "visits": int(at_grid.sum()),
                "both_exact_and_this": overlaps, "bases": v.confirm_minute.nunique(),
                **{f"level{i}": int(counters[:, i].sum()) for i in range(6)},
            })


def intervals(series, stem, seed0):
    if stem == "economic":
        a, x = zip(*series, strict=True)
        return d.wave.interval_table(a, list(x), "forward", seed=seed0)
    tags, a, lo, hi = zip(*series, strict=True)
    out = pd.DataFrame(tags)
    for i, (label, vals) in enumerate(zip(("exact", "worst", "best"), (a, lo, hi), strict=True)):
        x = d.wave.interval_table(tags, list(vals), "forward", seed=seed0+i)
        out = pd.concat((out, x.drop(columns=list(tags[0])).add_prefix(label+"_")), axis=1)
    out["supported_positive"] = (out.exact_low > 0) & (out.worst_low > 0) & (out.exact_positive_years >= 3)
    return out


def run():
    d.verify("REGISTRATION.json")
    lock = d.verify("FORECAST_LOCK.json")
    assert lock["new_forward_labels_joined"] == 0
    output, bins, contrasts, primary, actions_core, economics, support, indicators, reach = [[] for _ in range(9)]
    bound_labels = []
    for market in d.MARKETS:
        for frame in d.FRAMES:
            tag = f"{market}_{frame}"
            calls = d.load(d.ROOT/f"CALLS_{tag}.parquet")
            path = d.wave.bound(d.WAVE, f"FORWARD_{tag}.parquet")
            bound_labels.append(path)
            label = d.load(path, columns=d.KEY+list(EQ.values())+["net", "stress", "entry_status"])
            f = calls.merge(label, on=d.KEY, validate="one_to_one", how="left", indicator=True)
            assert f._merge.eq("both").all() and f.year.between(2018, 2021).all()
            grade_scores(f, market, frame, output, bins, contrasts, primary)
            a = d.load(d.ROOT/f"ACTIONS_{tag}.parquet")
            joined = action_scores(a, f, market, frame, actions_core, economics)
            d.write(f"SCORED_ACTIONS_{tag}.parquet", joined)
            roster = d.load(d.ROOT/f"ROSTER_{tag}.parquet")
            visits = d.load(d.ROOT/f"VISITS_{tag}.parquet")
            support_rows(market, frame, roster, f, visits, support, indicators, reach)
            print(market, frame, "scored", len(f), "sides", int(a.first_visit.sum()), "first-visit clocks", flush=True)
    p = intervals(primary, "probability", 291110)
    e = intervals(economics, "economic", 291114)
    a = pd.DataFrame(actions_core)
    disposition = []
    for (market, frame, model), g in p.groupby(["market","frame","model"]):
        tests = g[g.challenger.eq("exact") & ~g.benchmark.eq("origin_scale")]
        changed = a[a.market.eq(market) & a.frame.eq(frame) & a.cohort.eq("visits") & a.family.eq("hgb") &
                    a.challenger.eq("exact") & a.benchmark.eq("round")]
        assert len(changed) == 1
        every = bool(tests.supported_positive.all())
        disposition.append({"market": market, "frame": frame, "model": model,
                            "all_specificity_controls_clear": every, "min_priced_hgb_changes_vs_round": int(changed.priced_changed.iloc[0]),
                            "exact_retained": every and int(changed.priced_changed.iloc[0]) >= 40})
    typed = {
        "SCORECARD.csv": pd.DataFrame(output), "CALIBRATION.csv": pd.DataFrame(bins), "CONTRASTS.csv": pd.DataFrame(contrasts),
        "PRIMARY_INTERVALS.csv": p, "ACTIONS.csv": a, "ECONOMIC_INTERVALS.csv": e, "SUPPORT.csv": pd.DataFrame(support),
        "FEATURE_SUPPORT.csv": pd.DataFrame(indicators), "GRID_VISITS.csv": pd.DataFrame(reach),
        "DISPOSITION.csv": pd.DataFrame(disposition),
    }
    for name, table in typed.items():
        d.write(name, table)
    filenames = [f"SCORED_ACTIONS_{m}_{fr}.parquet" for m in d.MARKETS for fr in d.FRAMES]
    d.seal("SCORES.json", ["FORECAST_LOCK.json", *bound_labels, *typed, *filenames],
           primary=len(p), exact_retained=sum(x["exact_retained"] for x in disposition), reused_development=True)


if __name__ == "__main__":
    run()
