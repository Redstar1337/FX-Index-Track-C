"""Evaluate the sealed calls with physical-event-week inference."""

from build_events import (
    CUT_DATA, EVENT_GEOMETRIES, GEOMETRIES, KEY, MARKETS, ROOT, c, calendar, seal, settle, verify, write_json, write_table,
)
from model_events import HEADS, label_paths, merge_path, original_and_balanced, probability_col
import numpy as np
import pandas as pd
from scipy.stats import norm, t

DRAWS = 10_000
SEED = 704831
MENU = (
    ("expansion", "calendar", "price", "primary_calendar"),
    ("expansion", "calendar", "historical", "model_sensitivity"),
    ("expansion", "price", "historical", "model_sensitivity"),
    ("expansion", "momentum", "momentum_control", "model_sensitivity"),
    ("expansion", "gap", "gap_control", "opening_gap"),
    ("expansion", "event_jump", "heavy", "model_sensitivity"),
    ("terminal_tail", "calendar", "price", "tail_and_barrier"),
    ("barrier", "calendar", "price", "tail_and_barrier"),
)


def forecast_matrix(f, head, arm):
    return f[[probability_col(head, arm, k) for k in HEADS[head]]].to_numpy(float)


def row_loss(p, y, head):
    good = np.isfinite(y) & np.isfinite(p).all(axis=1)
    if head == "barrier":
        result = np.full(len(y), np.nan)
        idx = np.flatnonzero(good)
        result[good] = (p[good] ** 2).sum(axis=1) + 1 - 2 * p[idx, y[good].astype(int)]
        return result
    return np.where(good, (p[:, 1] - y) ** 2, np.nan)


def row_logloss(p, y):
    okay = np.isfinite(p).all(axis=1) & np.isfinite(y)
    result = np.full(len(y), np.nan)
    ix = np.flatnonzero(okay)
    result[okay] = -np.log(p[ix, y[okay].astype(int)].clip(1e-12))
    return result


def expected(calls, roster, name, phase):
    match = roster.loc[roster.year.eq(2017) if phase == "gate" else roster.year.ge(2018)]
    m = []
    for r in match.itertuples(index=False):
        for date_type, day in (("event", r.event_date), ("ordinary", r.control_date)):
            for market in MARKETS:
                for geo in GEOMETRIES:
                    m.append({"event_date": r.event_date, "week": r.event_week, "event_year": int(r.year), "roster": name,
                              "phase": phase, "date": day, "date_type": date_type, "market": market, "geometry": geo})
    ledger = pd.DataFrame(m)
    physical = calls.loc[calls.part.eq(phase)].copy()
    out = ledger.merge(physical, on=KEY, how="left", validate="many_to_one")
    assert len(out) == len(match) * 2 * len(MARKETS) * len(GEOMETRIES)
    out["feature_support"] = out.feature_support.fillna(False).astype(bool)
    return out


def panel_scores(f):
    rows = []
    for (roster, phase, market, geo, dt), g in f.groupby(["roster", "phase", "market", "geometry", "date_type"], sort=True):
        arms = {head: sorted(k.split("__")[1] for k in g if k.startswith(head + "__") and k.endswith("__0")) for head in HEADS}
        for (year, sub) in [("period", g), *g.groupby("event_year", sort=True)]:
            for head in HEADS:
                y = sub[head].to_numpy(float)
                for arm in arms[head]:
                    p = forecast_matrix(sub, head, arm)
                    is_called = np.isfinite(p).all(axis=1)
                    is_known = is_called & np.isfinite(y)
                    metric = row_loss(p, y, head)
                    nll = row_logloss(p, y)
                    entry = {
                        "roster": roster, "phase": phase, "market": market, "geometry": geo, "date_type": dt, "year": year,
                        "head": head, "arm": arm, "physical_dates": len(sub), "forecast_rows": int(is_called.sum()),
                        "graded_rows": int(is_known.sum()), "missing_target_on_calls": int((is_called & ~np.isfinite(y)).sum()),
                        "brier": np.nanmean(metric) if is_known.any() else np.nan,
                        "log_loss": np.nanmean(nll) if is_known.any() else np.nan,
                    }
                    if head != "barrier" and is_known.any():
                        entry.update({
                            "mean_forecast": float(p[is_known, 1].mean()), "prevalence": float(y[is_known].mean()),
                            "calibration_gap": float((p[is_known, 1] - y[is_known]).mean()),
                        })
                    rows.append(entry)
    return pd.DataFrame(rows)


def pair_table(f, head, test, control, family):
    y = f[head].to_numpy(float)
    p, q = forecast_matrix(f, head, test), forecast_matrix(f, head, control)
    pgood = np.isfinite(p).all(axis=1)
    qgood = np.isfinite(q).all(axis=1)
    if not (pgood & qgood).any():
        return pd.DataFrame()
    test_brier = row_loss(p, y, head)
    control_brier = row_loss(q, y, head)
    observed = control_brier - test_brier
    unknown = ~np.isfinite(y)
    max_loss = 2. if head == "barrier" else 1.
    y_k = np.arange(len(HEADS[head]))
    alternate = np.stack([
        row_loss(q, np.full(len(f), k), head) - row_loss(p, np.full(len(f), k), head)
        for k in y_k
    ])
    pred_both = pgood & qgood
    low = np.full(len(f), -max_loss)
    high = np.full(len(f), max_loss)
    low[pred_both] = np.where(unknown[pred_both], alternate[:, pred_both].min(axis=0), observed[pred_both])
    high[pred_both] = np.where(unknown[pred_both], alternate[:, pred_both].max(axis=0), observed[pred_both])
    a = f[["event_date", "week", "event_year", "date_type", "date"]].copy()
    a["gain"] = observed
    a["all_lower"] = low
    a["all_upper"] = high
    a["known_forecasts"] = pred_both
    a["test_brier"] = test_brier
    a["control_brier"] = control_brier
    a["nll_gain"] = row_logloss(q, y) - row_logloss(p, y)
    a["outcome"] = y
    wide = a.pivot(index=["event_date", "week", "event_year"], columns="date_type").reset_index()
    out = pd.DataFrame({k: wide[(k, "")] for k in ("event_date", "week", "event_year")})
    out["gain"] = (wide[("gain", "event")] + wide[("gain", "ordinary")]) / 2
    out["paired_log_loss_gain"] = (wide[("nll_gain", "event")] + wide[("nll_gain", "ordinary")]) / 2
    out["event_gain"] = wide[("gain", "event")]
    out["ordinary_gain"] = wide[("gain", "ordinary")]
    out["event_date_test_brier"] = wide[("test_brier", "event")]
    out["event_date_control_brier"] = wide[("control_brier", "event")]
    out["ordinary_date_test_brier"] = wide[("test_brier", "ordinary")]
    out["ordinary_date_control_brier"] = wide[("control_brier", "ordinary")]
    out["lower_full"] = (wide[("all_lower", "event")] + wide[("all_lower", "ordinary")]) / 2
    out["upper_full"] = (wide[("all_upper", "event")] + wide[("all_upper", "ordinary")]) / 2
    paired_calls = wide[("known_forecasts", "event")] & wide[("known_forecasts", "ordinary")]
    out["paired_calls"] = paired_calls
    out["lower_issued"] = out.lower_full.where(paired_calls)
    out["upper_issued"] = out.upper_full.where(paired_calls)
    out["head"] = head
    out["test"] = test
    out["control"] = control
    out["family"] = family
    return out


def pairs(f):
    contrasts = []
    for (roster, phase, market, geo), a in f.groupby(["roster", "phase", "market", "geometry"], sort=True):
        for head, test, control, family in MENU:
            allowed = (geo != "opening_20") or (
                head == "expansion" and ((test == "gap" and control == "gap_control") or (test == "price" and control == "historical"))
            )
            if not allowed:
                continue
            k = pair_table(a, head, test, control, family)
            if len(k):
                group = family if roster == "calendar" else "balance_" + family
                contrasts.append(k.assign(roster=roster, phase=phase, market=market, geometry=geo, family=group))
    return pd.concat(contrasts, ignore_index=True)


def draw_weeks(f, rng):
    unique = f[["week", "event_year"]].drop_duplicates().sort_values(["event_year", "week"])
    delta = []
    for _, years in unique.groupby("event_year", sort=True):
        n = len(years)
        delta.append(rng.multinomial(n, np.full(n, 1. / n), size=DRAWS))
    return unique.week.to_list(), np.column_stack(delta)


def coverage_points(g, vec):
    y = vec.dropna()
    if not len(y):
        return {}
    point = y.mean()
    if len(y) > 1:
        leave = (y.sum() - y) / (len(y) - 1)
        low, high = leave.min(), leave.max()
    else:
        low = high = np.nan
    annual = pd.Series(vec.to_numpy(), index=g.event_year).groupby(level=0).mean()
    return {
        "point": float(point), "paired_days": len(y), "positive_years": int(annual.gt(0).sum()),
        "leave_one_event_min": low, "leave_one_event_max": high, **{str(k): v for k, v in annual.items()},
    }


def intervals(p):
    outputs = []
    for (phase, family), rows in p.groupby(["phase", "family"], sort=True):
        weeks, draw = draw_weeks(rows, np.random.default_rng(SEED))
        results, sigma = [], []
        group = ["roster", "market", "geometry", "head", "test", "control"]
        for key, g in rows.groupby(group, sort=True):
            for assignment in ("resolved", "lower_issued", "upper_issued", "lower_full", "upper_full"):
                raw = g.gain if assignment == "resolved" else g[assignment]
                values = pd.Series(raw.to_numpy(), index=g.week).groupby(level=0).mean().reindex(weeks)
                keep = values.notna().to_numpy()
                record = {
                    "phase": phase, "family": family, **dict(zip(group, key, strict=True)), "assignment": assignment,
                    "planned_physical_pairs": len(g), "issued_paired_days": int(g.paired_calls.sum()),
                    "paired_graded_days": int(g.gain.notna().sum()), "gradeable_weeks": int(keep.sum()),
                    "event_loss_gain": g.event_gain.mean(), "ordinary_loss_gain": g.ordinary_gain.mean(),
                    "paired_log_loss_gain": g.paired_log_loss_gain.mean(), **coverage_points(g, raw),
                }
                values_np = values.fillna(0).to_numpy()
                n_d = draw @ keep.astype(float)
                d = np.divide(draw @ values_np, n_d, out=np.full(DRAWS, np.nan), where=n_d > 0)
                sd = float(np.nanstd(d, ddof=1)) if keep.sum() >= 2 else np.nan
                if np.isfinite(sd) and sd > 1e-12:
                    sigma.append(np.where(np.isfinite(d), np.abs((d - record["point"]) / sd), 0.))
                record["bootstrap_sd"] = sd
                results.append(record)
        mx = np.max(sigma, axis=0) if sigma else np.zeros(DRAWS)
        critical = float(np.quantile(mx, .95, method="higher"))
        for r in results:
            mu = r.get("point", np.nan)
            se = r["bootstrap_sd"]
            r.update({"simultaneous_critical": critical, "low": mu - critical * se, "high": mu + critical * se})
        outputs.extend(results)
    return pd.DataFrame(outputs)


def power(gate):
    rows = []
    base = gate.query("roster == 'calendar' and phase == 'gate' and family == 'primary_calendar'")
    for (market, geo), g in base.groupby(["market", "geometry"], sort=True):
        vals = g.gain.dropna()
        rate = len(vals) / len(g)
        prior_sd = vals.std(ddof=1) if len(vals) > 1 else np.nan
        implied = int(np.floor(31 * rate))
        alpha = .05 / 16

        def mde(n):
            return float((t.ppf(1 - alpha / 2, n - 1) + norm.ppf(.8)) * prior_sd / np.sqrt(n)) if n > 1 else np.nan

        rows.append({
            "market": market, "geometry": geo, "rehearsal_planned_physical_pairs": len(g),
            "rehearsal_graded_physical_pairs": len(vals), "rehearsal_gain": vals.mean(), "rehearsal_sd": prior_sd,
            "two_sided_alpha": alpha, "planned_forward_physical_pairs": 31, "80pct_MDE_Brier_31_pairs": mde(31),
            "projected_supported_pairs": implied, "80pct_MDE_Brier_projected_support": mde(implied),
        })
    return pd.DataFrame(rows)


def count_coverage(f):
    results = []
    for (roster, phase, market, geometry, dt), g in f.groupby(["roster", "phase", "market", "geometry", "date_type"], sort=True):
        for year, a in [("period", g), *g.groupby("event_year", sort=True)]:
            sup = a.feature_support
            seen = a.target_state.eq("resolved")
            got = sup & seen
            results.append({
                "roster": roster, "phase": phase, "market": market, "geometry": geometry, "date_type": dt, "year": year,
                "expected": len(a), "matched_date_exists": int(a.date.notna().sum()),
                "calendar_admitted": int(a.clock_allowed.eq(True).sum()), "feature_support": int(sup.sum()),
                "target_known": int(seen.sum()), "feature_and_target": int(got.sum()),
                "opening_gap": int(a.gap_source.eq("observed").sum()),
                "gap_and_features_and_target": int((got & a.gap_source.eq("observed")).sum()),
                "project_momentum_clock": int(a.project_clock_match.eq(True).sum()),
                "project_macd": int(a.macd.notna().sum()), "project_rads": int(a.rads_level.notna().sum()),
                "event_labels": int(a.expansion[got].sum()), "market_rows": int(a.market.notna().sum()),
            })
    return pd.DataFrame(results)


def observed_path_stats(f):
    out = []
    for key, a in f.groupby(["roster", "phase", "market", "geometry", "date_type"], sort=True):
        first_seen = a.after_release.notna()
        comparable = first_seen & a.terminal_bps.notna() & (a.after_release != 0)
        agreed = (a.after_release * a.terminal_bps) > 0
        out.append({
            **dict(zip(("roster", "phase", "market", "geometry", "date_type"), key, strict=True)),
            "dates": len(a), "resolved_targets": int(a.terminal_bps.notna().sum()),
            "mean_midpoint_path_range_bps": a.range_bps.mean(), "mean_absolute_terminal_bps": a.terminal_bps.abs().mean(),
            "mean_observed_absolute_initial_five_bps": a.after_release.abs().mean(),
            "full_initial_response": int(first_seen.sum()), "comparable_nonzero_first_response": int(comparable.sum()),
            "same_direction_count": int((comparable & agreed).sum()), "same_direction_rate": agreed[comparable].mean(),
        })
    return pd.DataFrame(out)


def isolated_forward(calls):
    take = calls.loc[calls.part.eq("forward")]
    results = []
    proof = c.load(ROOT / "DATA_SOURCES.json")["market_proof"]
    for market in MARKETS:
        tape = c.source.Tape(market)
        assert tape.receipt == proof[market]["paired_source"]
        result = settle(tape, take.loc[take.market.eq(market)], ("forward",))
        results.append(result)
        print("settled locked calls", market, len(result), flush=True)
    return pd.concat(results, ignore_index=True)


def run():
    verify("REGISTRATION.json")
    verify("FORECAST_LOCK.json")
    calls = pd.read_parquet(ROOT / "CALLS.parquet", use_threads=False)
    forward = isolated_forward(calls)
    earlier = pd.read_parquet(ROOT / "EARLY_PATHS.parquet", use_threads=False).query("part=='gate'")
    thresholds = pd.read_csv(ROOT / "THRESHOLDS.csv")
    p = label_paths(pd.concat((earlier, forward), ignore_index=True), thresholds)
    grade = merge_path(calls, p)
    fixed, balanced = original_and_balanced()
    frame = pd.concat(
        [expected(grade, r, name, phase) for name, r in (("calendar", fixed), ("balanced", balanced)) for phase in ("gate", "forward")],
        ignore_index=True,
    )
    ledger = pairs(frame)
    outcomes = intervals(ledger)
    write_table("FORWARD_PATHS.parquet", forward)
    write_table("SCORES.csv", panel_scores(frame))
    write_table("COVERAGE.csv", count_coverage(frame))
    write_table("PAIR_LOSSES.parquet", ledger)
    write_table("COMPARISONS.csv", outcomes)
    write_table("PRIOR_POWER.csv", power(ledger))
    write_table("OBSERVED_RESPONSE.csv", observed_path_stats(frame))
    write_table("DATED_ASSESSMENT.parquet", frame)
    seal("SCORE_LOCK.json", (
        "FORECAST_LOCK.json", "FORWARD_PATHS.parquet", "SCORES.csv", "COVERAGE.csv", "PAIR_LOSSES.parquet",
        "COMPARISONS.csv", "PRIOR_POWER.csv", "OBSERVED_RESPONSE.csv", "DATED_ASSESSMENT.parquet",
    ), inference="year-stratified shared event-week bootstrap", samples=DRAWS, primary_family=16,
         reserved_from="2022-01-01")


if __name__ == "__main__":
    run()
