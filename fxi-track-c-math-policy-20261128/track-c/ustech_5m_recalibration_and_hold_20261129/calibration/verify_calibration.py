"""Reconstruct the issued calibration by keys, date weights and direct loss differences."""

import numpy as np
import pandas as pd

import calibrate as study


def attempt_view():
    for name in ("VERIFICATION.json", "DELIVERY.json"):
        study.output(name)
    study.verify_design()
    call_lock = study.load_json(study.HERE / "CALL_LOCK.json")
    study.verify_files(study.HERE, call_lock["files"])
    files = ("DESIGN_LOCK.json", *study.DESIGN_FILES, *study.CALL_FILES, *study.RESULT_FILES)
    hashes = {name: study.digest(study.HERE / name) for name in files}
    return hashes


def verify_calls(original, labels, calls):
    saved = study.load_json(study.HERE / "FITS.json")["fits"]
    prior = original.loc[original.year.ge(2019)].reset_index(drop=True)
    pd.testing.assert_frame_equal(calls[prior.columns], prior)
    assert calls.columns.tolist() == [*prior.columns, *(f"{m}_corrected" for m in study.ARMS)]
    assert sorted((d["score_year"], d["arm"]) for d in saved) == [(y, m) for y in study.YEARS for m in study.ARMS]
    train = original.merge(labels, how="inner", on=study.KEYS, validate="one_to_one")
    assert len(train) == len(original) == len(labels)
    known = train.loc[train.eligible & train.ylo.eq(train.yhi)]
    max_residual = 0.0
    max_call_error = 0.0
    for fit in saved:
        year, arm, intercept = (fit[key] for key in ("score_year", "arm", "intercept"))
        cutoff = (pd.Timestamp(f"{year}-01-01", tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(minutes=1)
        fit_rows = known.loc[known.year.lt(year) & known.t.add(32).lt(cutoff)]
        assert len(fit_rows) == fit["fit_resolved_rows"]
        assert fit["fit_years"] == list(range(2018, year))
        assert int(fit_rows.t.max()) + 32 == fit["last_fit_maturity_utc_minute"] < cutoff
        assert cutoff == fit["maturity_cutoff_utc_minute"]
        assert fit_rows.date_id.nunique() == fit["fit_dates"]
        assert int(fit_rows.ylo.sum()) == fit["fit_events"]

        def calibrated(original_p):
            p = np.clip(original_p, study.EPS, 1 - study.EPS)
            odds_multiplier = np.exp(intercept)
            return odds_multiplier * p / (1 - p + odds_multiplier * p)

        fit_p = calibrated(fit_rows[arm].to_numpy())
        residual = pd.Series(fit_p - fit_rows.ylo.to_numpy()).groupby(fit_rows.date_id.to_numpy()).mean().mean()
        assert abs(residual) < study.SCORE_TOL
        assert abs(residual - fit["average_weighted_score_at_solution"]) <= study.READBACK_TOL
        assert abs(fit["weighted_total"] / fit["fit_dates"] - 1) <= study.READBACK_TOL
        assert abs(fit["fit_mean_corrected"] - fit["fit_event_rate"]) < study.SCORE_TOL
        max_residual = max(max_residual, abs(residual))
        fold = calls[calls.year.eq(year)]
        eligible = fold.eligible.to_numpy()
        actual = fold[f"{arm}_corrected"].to_numpy()
        expected = calibrated(fold.loc[eligible, arm].to_numpy())
        np.testing.assert_allclose(actual[eligible], expected, atol=study.READBACK_TOL, rtol=0)
        assert np.isnan(actual[~eligible]).all()
        max_call_error = max(max_call_error, float(np.abs(actual[eligible] - expected).max()))
    return {"intercepts": len(saved), "maximum_abs_equal_date_score": max_residual,
            "maximum_abs_probability_reconstruction_error": max_call_error,
            "forward_calls": len(calls), "eligible_forward_calls": int(calls.eligible.sum())}


def verify_daily(calls, labels, daily):
    eligible = calls[calls.eligible].merge(labels, on=study.KEYS, how="inner", validate="one_to_one")
    assert len(eligible) == int(calls.eligible.sum())
    dates, index = np.unique(eligible.date_id, return_inverse=True)
    lo, hi = eligible.ylo.to_numpy(), eligible.yhi.to_numpy()
    known = lo == hi
    assert len(daily) == len(dates) * len(study.COMPARISONS) * len(study.TREATMENTS) * len(study.METRICS)
    assert not daily.duplicated(["date_id", "comparison", "treatment", "metric"]).any()
    known_counts = np.bincount(index[known], minlength=len(dates))
    total_counts = np.bincount(index, minlength=len(dates))
    maximum = 0.0
    for name, ref, new in study.COMPARISONS:
        x, p = eligible[ref].to_numpy(), eligible[new].to_numpy()
        for metric in study.METRICS:
            if metric == "brier":
                zero, one = (x - p) * (x + p), (x - p) * (x + p - 2)
            else:
                q = np.clip(p, study.EPS, 1 - study.EPS)
                r = np.clip(x, study.EPS, 1 - study.EPS)
                zero, one = np.log1p(-q) - np.log1p(-r), np.log(q) - np.log(r)
            left = np.where(lo == 0, zero, one)
            right = np.where(hi == 0, zero, one)
            for treatment, selected, values, denom in (
                ("resolved", known, left, known_counts),
                ("adverse", np.ones(len(eligible), dtype=bool), np.minimum(left, right), total_counts),
                ("favorable", np.ones(len(eligible), dtype=bool), np.maximum(left, right), total_counts),
            ):
                g = daily.loc[daily.comparison.eq(name) & daily.metric.eq(metric) & daily.treatment.eq(treatment)]
                g = g.sort_values("date_id")
                actual = g.value.to_numpy()
                sums = np.bincount(index[selected], weights=values[selected], minlength=len(dates))
                expected = np.divide(sums, denom, out=np.full(len(dates), np.nan), where=denom > 0)
                np.testing.assert_array_equal(g.date_id, dates)
                np.testing.assert_array_equal(g.eligible_clocks, total_counts)
                np.testing.assert_array_equal(g.resolved_clocks, known_counts)
                np.testing.assert_allclose(actual, expected, atol=study.READBACK_TOL, rtol=0, equal_nan=True)
                maximum = max(maximum, float(np.nanmax(np.abs(expected - actual))))
    return {"day_gain_rows": len(daily), "max_day_gain_reconstruction_error": maximum}


def verify_intervals(daily):
    intervals = pd.read_csv(study.HERE / "ADVERSE_INTERVALS.csv")
    primary = daily[daily.metric.eq("brier") & daily.treatment.eq("adverse")]
    stats = []
    means = []
    errors = []
    names = [name for name, _, _ in study.COMPARISONS]
    assert intervals.comparison.tolist() == names
    for name in names:
        g = primary[primary.comparison.eq(name)]
        mean = float(g.value.mean())
        groups = (g.date_id - study.FIRST) // study.BLOCK_WIDTH
        total = g.value.sub(mean).groupby(groups).sum()
        assert len(total) >= 2
        corrected = total.reindex(range(study.BLOCKS), fill_value=0).to_numpy() * np.sqrt(len(total) / (len(total) - 1)) / len(g)
        err = float(np.sqrt(corrected @ corrected))
        stats.append(corrected / err if err > study.SE_FLOOR else np.zeros(study.BLOCKS))
        means.append(mean)
        errors.append(err)
    signs = np.random.default_rng(study.SEED).choice([-1.0, 1.0], size=(study.DRAWS, study.BLOCKS))
    draws = np.max(np.abs(np.asarray(stats) @ signs.T), axis=0)
    median_index = int(np.ceil(study.QUANTILE * (len(draws) - 1)))
    critical = float(np.sort(draws)[median_index])
    radius = critical * np.array(errors)
    np.testing.assert_allclose(intervals.adverse_gain, means, atol=study.READBACK_TOL, rtol=0)
    np.testing.assert_allclose(intervals.se, errors, atol=study.READBACK_TOL, rtol=0)
    np.testing.assert_allclose(intervals.critical, critical, atol=study.READBACK_TOL, rtol=0)
    np.testing.assert_allclose(intervals.lower, means - radius, atol=study.READBACK_TOL, rtol=0)
    np.testing.assert_allclose(intervals.upper, means + radius, atol=study.READBACK_TOL, rtol=0)
    np.testing.assert_array_equal(intervals.adverse_lower_positive, intervals.lower.gt(0))
    return {"intervals": len(intervals), "critical_reproduced": critical}


def main():
    files = attempt_view()
    calls = pd.read_parquet(study.HERE / "CALLS.parquet")
    original = study.load_forecasts()
    labels = study.load_labels()
    daily = pd.read_parquet(study.HERE / "DAY_SCORES.parquet")
    report = {**verify_calls(original, labels, calls), **verify_daily(calls, labels, daily), **verify_intervals(daily)}
    study.verify_files(study.HERE, files)
    study.verify_sources()
    study.write_json("VERIFICATION.json", {"utc": study.stamp(), **report})
    files["VERIFICATION.json"] = study.digest(study.HERE / "VERIFICATION.json")
    result = study.load_json(study.HERE / "RESULT.json")
    study.write_json("DELIVERY.json", {
        "utc": study.stamp(), "files": files, "sources": study.SOURCES, "source_paths_base": "track-c",
        "result": result, "design_lock_sha256": files["DESIGN_LOCK.json"],
        "call_lock_sha256": files["CALL_LOCK.json"],
    })
    print(report)


if __name__ == "__main__":
    main()
