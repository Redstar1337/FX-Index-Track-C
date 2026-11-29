"""Freeze, issue and score the earlier-only intercept recalibration."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow


HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[1]
ARCHIVE = "ustech_5m_discrete_taylor_nomination_20261129"
REVIEW_CARD = "taylor_opus_gptpro_review_20261129/NEXT_TEST.md"
PARENT_DIGESTS = {
    "PROTOCOL.md": "85f547dd8eddd15a6ad0e7840def1c755b4618919b93e9c5d679a14da20a772b",
    "FORECAST_LOCK.json": "4cd3410e52291e8f94ab1888bdccbcc611c1e4ad4df7cadf443d7274c62806ba",
    "FORWARD_LABEL_LOCK.json": "79be7468a439c138dd22f5cc76dd0e8f7ab3e285d04c58ab39a37b777c7a194d",
    "RESULTS_LOCK.json": "86fc041cfe7a9a163274dadc91c184c875508a3910093494a773e9423cb4badd",
    "FORECASTS.parquet": "9ee9c0affe7fea0b4ea7b7c36bee8c6cbd01c8c603ea8c67c73786864cb1207b",
    "FORWARD_LABELS.parquet": "dc6336508f526a3d109047242775a3dda0702c1d76d90beb910d1044577548b8",
    "PROBABILITY_LEVELS.csv": "1d5b5cba52762096d95a8763f027dff4d185851809946f42cf9814a8899ee69c",
    "DAILY_PROBABILITY_GAINS.parquet": "1a0e56d3156b35f475743b1a13b17d13f9d0f846d30bb82b950bcfb6f75cec5c",
}
SOURCES = {f"{ARCHIVE}/{name}": digest for name, digest in PARENT_DIGESTS.items()}
SOURCES[REVIEW_CARD] = "c53fb632ff2cc9d0b2246dfdb32b6469a942548c02e7cbe7fe3cbfbc58182475"
KEYS = ["date", "date_id", "year", "t"]
ARMS = tuple("ABCD")
YEARS = (2019, 2020, 2021)
PERIODS = ("2019–2021", *map(str, YEARS))
METRICS = ("brier", "logloss")
TREATMENTS = ("resolved", "adverse", "favorable")
COMPARISONS = [(f"{m}_corrected_vs_{m}_original", m, f"{m}_corrected") for m in ARMS]
COMPARISONS += [(f"C_corrected_vs_{m}_corrected", f"{m}_corrected", "C_corrected") for m in "ABD"]
EPS = 1e-12
BRACKET = 64.0
BISECTIONS = 52
SCORE_TOL = 1e-12
READBACK_TOL = 5e-14
FIRST = int(np.datetime64("2018-01-01", "D").astype(int))
END = int(np.datetime64("2021-12-20", "D").astype(int))
BLOCK_WIDTH = 28
BLOCKS = (END - FIRST) // BLOCK_WIDTH + 1
DRAWS = 8192
SEED = 291129
SE_FLOOR = 1e-15
QUANTILE = 0.95
DESIGN_FILES = ("PROTOCOL.md", "calibrate.py", "verify_calibration.py")
CALL_FILES = ("FITS.json", "CALLS.parquet", "CALL_LOCK.json")
RESULT_FILES = (
    "DAY_SCORES.parquet", "CONTRASTS.csv", "ADVERSE_INTERVALS.csv", "LEVELS.csv", "RELIABILITY.csv",
    "COVERAGE.csv", "BASELINE_READBACK.json", "RESULT.json", "REPORT.md",
)


def fail_unless(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_files(base, files):
    for name, expected in files.items():
        fail_unless(digest(base / name) == expected, f"source digest mismatch: {name}")


def load_json(path):
    return json.loads(path.read_bytes())


def settings():
    return {
        "score_years": list(YEARS), "first_fit_year": 2018, "maturity_offset_minutes": 32,
        "probability_epsilon": EPS, "bisection_bracket": [-BRACKET, BRACKET], "bisections": BISECTIONS,
        "mean_score_tolerance": SCORE_TOL, "archived_baseline_absolute_tolerance": READBACK_TOL,
        "block_anchor_utc": "2018-01-01", "last_session_utc": "2021-12-20", "block_days": BLOCK_WIDTH,
        "block_count": BLOCKS, "multipliers": "Rademacher", "draws": DRAWS, "seed": SEED,
        "higher_quantile": QUANTILE, "standard_error_floor": SE_FLOOR,
        "pooled_adverse_family": [row[0] for row in COMPARISONS],
    }


def verify_sources():
    verify_files(TRACK, SOURCES)
    parent = TRACK / ARCHIVE
    expected_members = {
        "FORECAST_LOCK.json": ["FORECASTS.parquet"],
        "FORWARD_LABEL_LOCK.json": ["FORWARD_LABELS.parquet", "FORECAST_LOCK.json"],
        "RESULTS_LOCK.json": ["FORECAST_LOCK.json", "FORWARD_LABEL_LOCK.json", "PROBABILITY_LEVELS.csv",
                              "DAILY_PROBABILITY_GAINS.parquet"],
    }
    for receipt, names in expected_members.items():
        members = load_json(parent / receipt)["files"]
        fail_unless(all(members[name] == PARENT_DIGESTS[name] for name in names), f"parent custody mismatch: {receipt}")


def output(name):
    destination = HERE / name
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists():
        raise FileExistsError(f"calibration artifact already exists: {name}")
    return partial, destination


def write_text(name, content):
    partial, destination = output(name)
    with partial.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    partial.rename(destination)


def write_json(name, content):
    write_text(name, json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_frame(name, frame):
    partial, destination = output(name)
    if name.endswith(".parquet"):
        with partial.open("xb") as stream:
            frame.to_parquet(stream, index=False, compression="zstd")
    else:
        with partial.open("x", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False, lineterminator="\n", float_format="%.17g")
    partial.rename(destination)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze():
    for name in ("DESIGN_LOCK.json", *CALL_FILES, *RESULT_FILES, "VERIFICATION.json", "DELIVERY.json"):
        output(name)
    verify_sources()
    write_json("DESIGN_LOCK.json", {
        "utc": stamp(), "settings": settings(), "source_paths_base": "track-c", "sources": SOURCES,
        "files": {name: digest(HERE / name) for name in DESIGN_FILES},
        "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
    })


def verify_design():
    lock = load_json(HERE / "DESIGN_LOCK.json")
    fail_unless(lock["settings"] == settings() and lock["sources"] == SOURCES, "design settings changed")
    fail_unless(set(lock["files"]) == set(DESIGN_FILES), "design lacks a code or protocol member")
    fail_unless((lock["numpy"], lock["pandas"], lock["pyarrow"]) == (np.__version__, pd.__version__, pyarrow.__version__),
                "calibration dependency versions changed")
    verify_files(HERE, lock["files"])
    verify_sources()


def utc_year_start(year):
    return int(np.datetime64(f"{year}-01-01", "m").astype(int))


def load_forecasts():
    f = pd.read_parquet(TRACK / ARCHIVE / "FORECASTS.parquet", columns=[*KEYS, "eligible", *ARMS])
    f = f.sort_values("t", ignore_index=True)
    fail_unless(len(f) == 69225 and int(f.eligible.sum()) == 64878, "archived forecast roster changed")
    fail_unless(f.date.min() == "2018-01-02" and f.date.max() == "2021-12-20", "forecast date limits changed")
    fail_unless(f.t.is_unique and f.eligible.dtype == bool and f.groupby("date_id").size().eq(71).all(), "invalid scheduled keys")
    fail_unless(np.array_equal(f.t // 1440, f.date_id), "UTC date key does not match minute key")
    days = pd.to_datetime(f.date_id, unit="D", utc=True)
    fail_unless(f.year.eq(days.dt.year).all() and f.date.eq(days.dt.strftime("%Y-%m-%d")).all(), "date or year key mismatch")
    p = f.loc[f.eligible, list(ARMS)].to_numpy(float)
    fail_unless(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "invalid eligible source forecast")
    return f


def load_labels(before_year=2022):
    f = pd.read_parquet(TRACK / ARCHIVE / "FORWARD_LABELS.parquet", columns=[*KEYS, "ylo", "yhi"],
                        filters=[("year", ">=", 2018), ("year", "<", before_year)])
    fail_unless(f.year.ge(2018).all() and f.year.lt(before_year).all(), "label read crossed its year boundary")
    fail_unless(f.t.is_unique and f.ylo.isin((0, 1)).all() and f.yhi.isin((0, 1)).all() and f.ylo.le(f.yhi).all(),
                "invalid label key or binary bounds")
    return f


def match(rows, labels):
    out = rows.merge(labels, on=KEYS, how="inner", validate="one_to_one", sort=False)
    fail_unless(len(out) == len(rows) == len(labels), "label and forecast clocks are not identical")
    return out


def logit(p):
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def logistic(z):
    return np.exp(-np.logaddexp(0.0, -z))


def fit_intercept(p, y, weights):
    z = logit(p)
    total = float(weights.sum())

    def score(intercept):
        return float(np.dot(weights, logistic(z + intercept) - y) / total)

    low, high = -BRACKET, BRACKET
    fail_unless(np.unique(y).size == 2 and score(low) < 0 < score(high), "intercept is not finitely bracketed")
    for _ in range(BISECTIONS):
        mid = (low + high) / 2
        if score(mid) < 0:
            low = mid
        else:
            high = mid
    value = (low + high) / 2
    gradient = score(value)
    fail_unless(abs(gradient) < SCORE_TOL, f"calibration score did not converge: {gradient}")
    return value, gradient


def issue():
    for name in CALL_FILES:
        output(name)
    verify_design()
    f = load_forecasts()
    folds, fits = [], []
    for year in YEARS:
        data = match(f[f.year.lt(year)], load_labels(before_year=year))
        maturity_limit = utc_year_start(year)
        mature = data.eligible & (data.t + 32).lt(maturity_limit)
        resolved = data.loc[mature & data.ylo.eq(data.yhi)]
        weights = 1.0 / resolved.groupby("date_id")["t"].transform("size").to_numpy()
        y = resolved.ylo.to_numpy(float)
        calls = f[f.year.eq(year)].copy()
        usable = calls.eligible.to_numpy()
        for arm in ARMS:
            fit_p = resolved[arm].to_numpy(float)
            shift, gradient = fit_intercept(fit_p, y, weights)
            old = calls.loc[usable, arm].to_numpy(float)
            calls.loc[usable, f"{arm}_corrected"] = logistic(logit(old) + shift)
            fits.append({
                "score_year": year, "arm": arm, "fit_years": list(range(2018, year)), "intercept": shift,
                "average_weighted_score_at_solution": gradient, "weighted_total": float(weights.sum()),
                "mature_eligible_rows": int(mature.sum()), "fit_resolved_rows": len(resolved),
                "fit_ambiguous_rows": int(mature.sum()) - len(resolved), "fit_dates": int(resolved.date_id.nunique()),
                "fit_events": int(y.sum()), "maturity_cutoff_utc_minute": maturity_limit,
                "last_fit_maturity_utc_minute": int(resolved.t.max()) + 32,
                "fit_floor_clipped": int((fit_p < EPS).sum()), "fit_ceiling_clipped": int((fit_p > 1 - EPS).sum()),
                "call_floor_clipped": int((old < EPS).sum()), "call_ceiling_clipped": int((old > 1 - EPS).sum()),
                "fit_mean_original": float(np.average(fit_p, weights=weights)),
                "fit_mean_corrected": float(np.average(logistic(logit(fit_p) + shift), weights=weights)),
                "fit_event_rate": float(np.average(y, weights=weights)),
            })
        folds.append(calls)
    out = pd.concat(folds, ignore_index=True)
    verify_design()
    write_frame("CALLS.parquet", out)
    write_json("FITS.json", {"fits": fits})
    write_json("CALL_LOCK.json", {
        "utc": stamp(), "files": {name: digest(HERE / name) for name in ("DESIGN_LOCK.json", "FITS.json", "CALLS.parquet")},
        "scheduled_rows": len(out), "eligible_rows": int(out.eligible.sum()),
        "forecast_years": list(YEARS), "base_refits": 0,
    })


def loss(p, y, metric):
    if metric == "brier":
        return (p - y) ** 2
    p = np.clip(p, EPS, 1 - EPS)
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def by_date(values, dates):
    return pd.Series(np.asarray(values), index=dates).groupby(level=0, sort=True).mean()


def day_mean(values, dates):
    return float(by_date(values, dates).mean())


def pair_days(eligible, comparisons):
    rows = []
    keys = eligible.groupby("date_id", sort=True)[["date", "year"]].first()
    dates = eligible.date_id.to_numpy()
    lo, hi = eligible.ylo.to_numpy(), eligible.yhi.to_numpy()
    resolved = lo == hi
    count = eligible.groupby("date_id", sort=True).size()
    known = eligible.loc[resolved].groupby("date_id").size().reindex(keys.index, fill_value=0)
    for metric in METRICS:
        for name, ref, candidate in comparisons:
            base = eligible[ref].to_numpy()
            new = eligible[candidate].to_numpy()
            bounds_lo = loss(base, lo, metric) - loss(new, lo, metric)
            bounds_hi = loss(base, hi, metric) - loss(new, hi, metric)
            treatments = (np.where(resolved, bounds_lo, np.nan), np.minimum(bounds_lo, bounds_hi),
                          np.maximum(bounds_lo, bounds_hi))
            for treatment, values in zip(TREATMENTS, treatments, strict=True):
                series = by_date(values, dates)
                rows.append(keys.assign(comparison=name, metric=metric, treatment=treatment, value=series,
                                        eligible_clocks=count, resolved_clocks=known).reset_index())
    return pd.concat(rows, ignore_index=True)


def periods(frame):
    yield PERIODS[0], frame
    for year in YEARS:
        yield str(year), frame[frame.year.eq(year)]


def gain_table(daily):
    rows = []
    for period, days in periods(daily):
        for (comparison, metric, treatment), g in days.groupby(["comparison", "metric", "treatment"], sort=False):
            valid = g[g.value.notna()]
            column = "resolved_clocks" if treatment == "resolved" else "eligible_clocks"
            rows.append({"period": period, "comparison": comparison, "metric": metric, "treatment": treatment,
                         "mean_gain": valid.value.mean(), "dates": len(valid), "clocks": int(valid[column].sum())})
    return pd.DataFrame(rows)


def adverse_intervals(days):
    d = days.loc[days.metric.eq("brier") & days.treatment.eq("adverse")]
    draws = np.random.default_rng(SEED).choice((-1.0, 1.0), size=(DRAWS, BLOCKS))
    entries, standardized = [], []
    for name, _, _ in COMPARISONS:
        g = d[d.comparison.eq(name)].sort_values("date_id")
        fail_unless(len(g) > 0 and g.value.notna().all() and g.date_id.is_unique, "invalid adverse dates")
        blocks = (g.date_id.to_numpy() - FIRST) // BLOCK_WIDTH
        fail_unless(((blocks >= 0) & (blocks < BLOCKS)).all(), "small-block axis mismatch")
        count = np.bincount(blocks, minlength=BLOCKS)
        sums = np.bincount(blocks, weights=g.value.to_numpy(), minlength=BLOCKS)
        mean = float(g.value.mean())
        used = int(np.count_nonzero(count))
        influence = (sums - mean * count) * np.sqrt(used / (used - 1)) / len(g) if used >= 2 else np.zeros(BLOCKS)
        se = float(np.linalg.norm(influence))
        standardized.append(influence / se if se > SE_FLOOR else np.zeros(BLOCKS))
        entries.append({"comparison": name, "adverse_gain": mean, "dates": len(g), "blocks": used, "se": se})
    stat = np.abs(draws @ np.stack(standardized).T).max(axis=1)
    critical = float(np.quantile(stat, QUANTILE, method="higher"))
    out = pd.DataFrame(entries).assign(critical=critical)
    out["lower"] = (out.adverse_gain - critical * out.se).where(out.blocks.ge(2))
    out["upper"] = (out.adverse_gain + critical * out.se).where(out.blocks.ge(2))
    out["adverse_lower_positive"] = out.lower.gt(0)
    return out


def forecast_levels(scored):
    levels, reliability, coverage = [], [], []
    for period, period_rows in periods(scored):
        g = period_rows[period_rows.eligible]
        lo, hi, dates = g.ylo.to_numpy(), g.yhi.to_numpy(), g.date_id.to_numpy()
        known = lo == hi
        date_counts = {
            "eligible_dates": int(g.date_id.nunique()), "resolved_dates": int(g.loc[known, "date_id"].nunique()),
        }
        counts = {"eligible_clocks": len(g), "resolved_clocks": int(known.sum()),
                  "ambiguous_clocks": len(g) - int(known.sum()), **date_counts}
        coverage.append({"period": period, "scheduled_clocks": len(period_rows),
                         "scheduled_dates": period_rows.date_id.nunique(), **counts,
                         "issued_fraction": len(g) / len(period_rows), "resolved_issued_fraction": float(known.mean()),
                         "known_events": int(lo[known].sum()), "event_count_low": int(lo.sum()), "event_count_high": int(hi.sum())})
        for column in (*ARMS, *(f"{arm}_corrected" for arm in ARMS)):
            p = g[column].to_numpy()
            fields = {"period": period, "arm": column[0], "version": "original" if len(column) == 1 else "corrected"}
            record = {**fields, **counts, "mean_p_issued": day_mean(p, dates), "mean_p_resolved": day_mean(p[known], dates[known]),
                      "observed_resolved": day_mean(lo[known], dates[known]),
                      "event_rate_low": day_mean(lo, dates), "event_rate_high": day_mean(hi, dates)}
            for metric in METRICS:
                loss_lo, loss_hi = loss(p, lo, metric), loss(p, hi, metric)
                record[f"{metric}_resolved"] = day_mean(loss_lo[known], dates[known])
                record[f"{metric}_low"] = day_mean(np.minimum(loss_lo, loss_hi), dates)
                record[f"{metric}_high"] = day_mean(np.maximum(loss_lo, loss_hi), dates)
            levels.append(record)
            decile = np.minimum(np.searchsorted(np.arange(11) / 10, p, side="right") - 1, 9)
            for i in range(10):
                issued = decile == i
                exact = issued & known
                reliability.append({
                    **fields, "decile": i, "low": i / 10, "high": (i + 1) / 10,
                    "issued_clocks": int(issued.sum()), "resolved_clocks": int(exact.sum()),
                    "ambiguous_clocks": int((issued & ~known).sum()), "issued_dates": int(np.unique(dates[issued]).size),
                    "resolved_dates": int(np.unique(dates[exact]).size), "mean_p_issued": day_mean(p[issued], dates[issued]),
                    "mean_p_resolved": day_mean(p[exact], dates[exact]), "observed_resolved": day_mean(lo[exact], dates[exact]),
                    "event_rate_low": day_mean(lo[issued], dates[issued]), "event_rate_high": day_mean(hi[issued], dates[issued]),
                })
    return pd.DataFrame(levels), pd.DataFrame(reliability), pd.DataFrame(coverage)


def baseline_readback(eligible, levels):
    archive = TRACK / ARCHIVE
    base = pd.read_csv(archive / "PROBABILITY_LEVELS.csv", dtype={"period": str})
    parent_annual = base[base.period.isin(list(map(str, YEARS)))].sort_values(["period", "arm"])
    current = levels.loc[levels.period.ne(PERIODS[0]) & levels.version.eq("original")].sort_values(["period", "arm"])
    checks = {"brier_resolved": "equal_session_brier", "logloss_resolved": "equal_session_logloss",
              "eligible_clocks": "issued", "resolved_clocks": "graded", "ambiguous_clocks": "unknown",
              "eligible_dates": "issued_dates", "resolved_dates": "graded_dates"}
    pd.testing.assert_frame_equal(current[["period", "arm"]].reset_index(drop=True),
                                  parent_annual[["period", "arm"]].reset_index(drop=True))
    errors = {}
    for fresh, archived in checks.items():
        a, b = current[fresh].to_numpy(), parent_annual[archived].to_numpy()
        np.testing.assert_allclose(a, b, atol=READBACK_TOL, rtol=0)
        errors[fresh] = float(np.abs(a - b).max())

    archive_days = pd.read_parquet(archive / "DAILY_PROBABILITY_GAINS.parquet",
                                  filters=[("date_id", ">=", utc_year_start(2019) // 1440)])
    columns = ["comparator", "metric", "treatment", "date_id", "value"]
    rebuilt = pair_days(eligible, [(arm, arm, "C") for arm in "ABD"]).rename(columns={"comparison": "comparator"})
    a, b = (frame[columns].sort_values(columns[:-1], ignore_index=True) for frame in (rebuilt, archive_days))
    pd.testing.assert_frame_equal(a[columns[:-1]], b[columns[:-1]])
    np.testing.assert_allclose(a.value, b.value, atol=READBACK_TOL, rtol=0, equal_nan=True)
    return {"annual_original_level_rows": len(current), "day_gain_rows": len(a), "absolute_tolerance": READBACK_TOL,
            "max_level_abs_differences": errors, "max_original_day_gain_abs_difference": float((a.value - b.value).abs().max())}


def make_report(intervals, gains, levels, coverage, verdict, baseline):
    r = ["# Earlier-only recalibration of USTech touch forecasts", "",
         "This comparison scores the frozen 25 bp, 30-minute forecasts in previously exposed 2019–2021 development years. "
         "Each corrected call uses a separate earlier-only intercept for its own arm.", ""]
    if verdict["arms_earning_further_validation"]:
        r.append("The adverse gate passed for corrected arms " + ", ".join(verdict["arms_earning_further_validation"]) + ".")
    else:
        r.append("No intercept correction earned further forecast validation under the pooled adverse gate.")
    r.append("Corrected Taylor cleared all three corrected controls." if verdict["taylor_specific_gate"]
             else "Corrected Taylor did not clear all three corrected controls.")
    r.extend(["", "Positive Brier gain favors the first method in each comparison. Intervals protect the seven pooled adverse comparisons.", "",
              "| Comparison | Resolved | Adverse | Favorable | Simultaneous 95% interval | 2019 adverse | 2020 adverse | 2021 adverse |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in intervals.itertuples(index=False):
        cell = gains.loc[gains.comparison.eq(row.comparison) & gains.metric.eq("brier")].set_index(["period", "treatment"]).mean_gain
        pooled = " | ".join(f"{cell[PERIODS[0], name]:+.6f}" for name in TREATMENTS)
        annual = " | ".join(f"{cell[str(year), 'adverse']:+.6f}" for year in YEARS)
        label = row.comparison.replace("_", " ")
        r.append(f"| {label} | {pooled} | [{row.lower:+.6f}, {row.upper:+.6f}] | {annual} |")
    r.extend(["", "## Absolute calibration", "",
              "The pooled table gives resolved, equal-session means. `LEVELS.csv` includes annual values and losses over both possible label bounds. "
              "`RELIABILITY.csv` reports all ten fixed deciles even when a decile is empty.", "",
              "| Arm | Forecast | Mean probability | Observed rate | Brier | Log loss |",
              "|---|---|---:|---:|---:|---:|"])
    for row in levels[levels.period.eq(PERIODS[0])].itertuples(index=False):
        r.append(f"| {row.arm} | {row.version} | {row.mean_p_resolved:.6f} | {row.observed_resolved:.6f} | "
                 f"{row.brier_resolved:.6f} | {row.logloss_resolved:.6f} |")
    r.extend(["", "## Coverage", "", "| Period | Scheduled | Eligible | Resolved | Ambiguous | Eligible dates |",
              "|---|---:|---:|---:|---:|---:|"])
    for row in coverage.itertuples(index=False):
        r.append(f"| {row.period} | {row.scheduled_clocks:,} | {row.eligible_clocks:,} | {row.resolved_clocks:,} | "
                 f"{row.ambiguous_clocks:,} | {row.eligible_dates:,} |")
    r.extend(["", f"The baseline reproduced {baseline['annual_original_level_rows']} archived annual arm rows and "
              f"{baseline['day_gain_rows']:,} archived day gains. `FITS.json` records learning support, cutoffs, shifts, clipping and residuals. "
              "`DAY_SCORES.parquet` retains each treatment and comparison on the session axis.", ""])
    return "\n".join(r)


def score():
    for name in RESULT_FILES:
        output(name)
    verify_design()
    call_lock = load_json(HERE / "CALL_LOCK.json")
    fail_unless(set(call_lock["files"]) == {"DESIGN_LOCK.json", "FITS.json", "CALLS.parquet"}, "invalid call lock")
    verify_files(HERE, call_lock["files"])
    f = pd.read_parquet(HERE / "CALLS.parquet")
    original = load_forecasts().query("year >= 2019").reset_index(drop=True)
    pd.testing.assert_frame_equal(f[original.columns], original)
    labels = load_labels()
    scored = match(f, labels[labels.year.ge(2019)])
    eligible = scored[scored.eligible]
    for arm in ARMS:
        p = f[f"{arm}_corrected"]
        fail_unless(p[f.eligible].notna().all() and p[~f.eligible].isna().all() and p.dropna().between(0, 1).all(),
                    f"corrected probabilities do not cover the original eligibility mask: {arm}")
    daily = pair_days(eligible, COMPARISONS)
    gains = gain_table(daily)
    intervals = adverse_intervals(daily)
    levels, reliability, coverage = forecast_levels(scored)
    baseline = baseline_readback(eligible, levels)
    passed = intervals.adverse_lower_positive.tolist()
    verdict = {"arms_earning_further_validation": [m for m, ok in zip(ARMS, passed[:4], strict=True) if ok],
               "taylor_specific_gate": all(passed[4:]), "seven_adverse_comparisons": len(passed),
               "default_baseline": "A additive", "years": list(YEARS), "prior_exposure": "forward development"}
    verify_design()
    verify_files(HERE, call_lock["files"])
    for name, frame in [("DAY_SCORES.parquet", daily), ("CONTRASTS.csv", gains), ("ADVERSE_INTERVALS.csv", intervals),
                        ("LEVELS.csv", levels), ("RELIABILITY.csv", reliability), ("COVERAGE.csv", coverage)]:
        write_frame(name, frame)
    write_json("BASELINE_READBACK.json", baseline)
    write_json("RESULT.json", verdict)
    write_text("REPORT.md", make_report(intervals, gains, levels, coverage, verdict, baseline))
    print(json.dumps(verdict), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "issue", "score"))
    command = parser.parse_args().stage
    {"freeze": freeze, "issue": issue, "score": score}[command]()
