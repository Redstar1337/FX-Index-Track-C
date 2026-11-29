"""Check all dated recalibration calls, levels, paired scores and the seven intervals."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_base import (
    PACKET, PARENT, LANE, EPS, LAST, bind_sources, verify_lock, assert_sha, sha, read, write,
    fit_delta, logit, logistic, losses, paired_gain, intervals, now,
)

HERE = PACKET / "calibration"
KEY = ["date", "date_id", "year", "t"]
ARMS = list("ABCD")
PAIRS = [(f"{m}_corrected_vs_{m}_original", m, f"{m}_corrected") for m in ARMS]
PAIRS += [(f"C_corrected_vs_{m}_corrected", f"{m}_corrected", "C_corrected") for m in "ABD"]
PERIODS = ("2019–2021", "2019", "2020", "2021")
METRICS = {"brier": "brier", "logloss": "log_loss"}


def close(a, b):
    np.testing.assert_allclose(a, b, atol=5e-14, rtol=0, equal_nan=True)


def assert_table(got, expected, key):
    x, y = (f[got.columns].sort_values(key).reset_index(drop=True) for f in (got, expected))
    pd.testing.assert_frame_equal(x, y, check_dtype=False, check_exact=False, atol=5e-14, rtol=0)


def prob_readback(archived, calls, outcome):
    keys = KEY + ["eligible", *ARMS]
    assert_table(calls[keys], archived.loc[archived.year.ge(2019), keys], KEY)
    stats = pd.DataFrame(read(HERE / "FITS.json")["fits"]).set_index(["score_year", "arm"], verify_integrity=True)
    assert len(stats) == 12
    source = archived.merge(outcome, on=KEY, validate="one_to_one")
    assert len(source) == len(outcome) == len(archived)
    max_delta = 0.
    max_prob = 0.
    for year in range(2019, 2022):
        cutoff = int(np.datetime64(f"{year}-01-01", "m").astype(int))
        eligible = source.eligible & source.year.lt(year) & source.t.add(32).lt(cutoff)
        train = source.loc[eligible & source.ylo.eq(source.yhi)]
        f = calls[calls.year.eq(year)]
        for arm in ARMS:
            old = train[arm].to_numpy()
            shift, target, balance = fit_delta(old, train.ylo.to_numpy(), train.date_id.to_numpy())
            ref = stats.loc[(year, arm)]
            assert ref.fit_years == list(range(2018, year))
            required = {"mature_eligible_rows": int(eligible.sum()), "fit_resolved_rows": len(train),
                        "fit_ambiguous_rows": int(eligible.sum())-len(train), "fit_dates": train.date_id.nunique(),
                        "fit_events": int(train.ylo.sum()), "maturity_cutoff_utc_minute": cutoff,
                        "last_fit_maturity_utc_minute": train.t.max()+32, "fit_floor_clipped": int((old<EPS).sum()),
                        "fit_ceiling_clipped": int((old>1-EPS).sum()),
                        "call_floor_clipped": int((f.loc[f.eligible, arm]<EPS).sum()),
                        "call_ceiling_clipped": int((f.loc[f.eligible, arm]>1-EPS).sum())}
            for name, value in required.items():
                assert ref[name] == value, (year, arm, name, ref[name], value)
            close(target, ref.fit_event_rate)
            close(shift, ref.intercept)
            assert abs(balance) <= EPS and abs(ref.average_weighted_score_at_solution) < EPS
            predicted = logistic(logit(f.loc[f.eligible, arm])+shift)
            published = f[f"{arm}_corrected"]
            assert published.loc[~f.eligible].isna().all()
            close(predicted, published.loc[f.eligible])
            max_delta = max(max_delta, abs(float(shift-ref.intercept)))
            max_prob = max(max_prob, float(np.max(np.abs(predicted-published.loc[f.eligible].to_numpy()))))
    return {"intercepts": len(stats), "issued_probabilities_checked": int(calls.eligible.sum())*4,
            "max_abs_intercept_difference": max_delta, "max_abs_probability_difference": max_prob}


def daily_pairs(issued, pairs):
    lo, hi = (issued[n].to_numpy() for n in ("ylo", "yhi"))
    group = issued.date_id.to_numpy()
    schedule = issued.groupby("date_id")[["date", "year"]].first()
    counts = issued.assign(known=lo==hi).groupby("date_id").known.agg(["size", "sum"])
    tables = []
    for name, base, current in pairs:
        for metric, spelling in METRICS.items():
            for treatment, gain in paired_gain(issued[base], issued[current], lo, hi, spelling).items():
                date_grade = pd.Series(gain, index=group).groupby(level=0).mean()
                tables.append(schedule.assign(comparison=name, metric=metric, treatment=treatment,
                                              value=date_grade, eligible_clocks=counts["size"], resolved_clocks=counts["sum"])
                              .reset_index())
    return pd.concat(tables, ignore_index=True)


def periods(f):
    yield PERIODS[0], f
    for tag in PERIODS[1:]:
        yield tag, f.loc[f.year.eq(int(tag))]


def levels_tables(f):
    profiles, calibration, coverage = [], [], []
    for period, z in periods(f):
        g = z.loc[z.eligible]
        dates, lo, hi = [g[name].to_numpy() for name in ("date_id", "ylo", "yhi")]
        exact = lo == hi
        counts = {"eligible_clocks": len(g), "resolved_clocks": int(exact.sum()),
                  "ambiguous_clocks": int((~exact).sum()), "eligible_dates": g.date_id.nunique(),
                  "resolved_dates": int(np.unique(dates[exact]).size)}
        coverage.append({"period": period, "scheduled_clocks": len(z), "scheduled_dates": z.date_id.nunique(), **counts,
                         "issued_fraction": len(g)/len(z), "resolved_issued_fraction": exact.mean(),
                         "known_events": int(lo[exact].sum()), "event_count_low": int(lo.sum()), "event_count_high": int(hi.sum())})

        def level(prob, mask):
            flags = mask & exact

            def mean(values, sample):
                return float(pd.Series(values[sample], index=dates[sample]).groupby(level=0).mean().mean())

            return {"mean_p_issued": mean(prob, mask), "mean_p_resolved": mean(prob, flags),
                    "observed_resolved": mean(lo, flags), "event_rate_low": mean(lo, mask), "event_rate_high": mean(hi, mask)}

        for arm in ARMS:
            for version in ("original", "corrected"):
                name = arm if version == "original" else f"{arm}_corrected"
                prob = g[name].to_numpy()
                keys = {"period": period, "arm": arm, "version": version}
                all_rows = np.ones(len(g), dtype=bool)
                row = {**keys, **counts, **level(prob, all_rows)}
                for metric, function in METRICS.items():
                    a, b = losses(prob, lo, function), losses(prob, hi, function)
                    for label, values in (("resolved", np.where(exact,a,np.nan)), ("low", np.minimum(a,b)),
                                          ("high", np.maximum(a,b))):
                        row[f"{metric}_{label}"] = pd.Series(values, index=dates).groupby(level=0).mean().mean()
                profiles.append(row)
                for i in range(10):
                    mask = (prob >= i/10) & ((prob < (i+1)/10) if i < 9 else (prob <= 1))
                    resolved = mask & exact
                    calibration.append({**keys, "decile": i, "low": i/10, "high": (i+1)/10,
                                        "issued_clocks": int(mask.sum()), "resolved_clocks": int(resolved.sum()),
                                        "ambiguous_clocks": int((mask & ~exact).sum()),
                                        "issued_dates": len(set(dates[mask])), "resolved_dates": len(set(dates[resolved])),
                                        **level(prob, mask)})
    return pd.DataFrame(profiles), pd.DataFrame(calibration), pd.DataFrame(coverage)


def study_gains(days):
    entries = []
    k = ["comparison", "metric", "treatment"]
    for period, block in periods(days):
        for (comparison, metric, treatment), part in block.groupby(k):
            f = part.loc[part.value.notna()]
            records = f.resolved_clocks if treatment == "resolved" else f.eligible_clocks
            entries.append({"period": period, "comparison": comparison, "metric": metric,
                            "treatment": treatment, "mean_gain": f.value.mean(), "dates": len(f), "clocks": int(records.sum())})
    return pd.DataFrame(entries)


def main():
    bind_sources()
    design = verify_lock(HERE / "DESIGN_LOCK.json")
    lock = verify_lock(HERE / "CALL_LOCK.json")
    verify_lock(HERE / "DELIVERY.json")
    assert lock["files"]["DESIGN_LOCK.json"] == sha(HERE / "DESIGN_LOCK.json")
    assert design["utc"] < lock["utc"] and lock["base_refits"] == 0
    expected_sources = design["sources"]
    for path in ("FORECASTS.parquet", "FORWARD_LABELS.parquet", "PROBABILITY_LEVELS.csv", "DAILY_PROBABILITY_GAINS.parquet"):
        assert_sha(PARENT/path, expected_sources[f"{PARENT.name}/{path}"])
    file = PARENT / "FORWARD_LABELS.parquet"
    meta = pq.ParquetFile(file)
    i = meta.schema.names.index("year")
    assert all(2018 <= meta.metadata.row_group(j).column(i).statistics.min
               <= meta.metadata.row_group(j).column(i).statistics.max <= 2021 for j in range(meta.num_row_groups))
    target = pd.read_parquet(file, columns=[*KEY, "ylo", "yhi"])
    assert target.date.max() == LAST.isoformat() and set(target.year) == {2018, 2019, 2020, 2021}
    assert target.ylo.isin([0,1]).all() and target.yhi.isin([0,1]).all() and target.ylo.le(target.yhi).all()
    archived = pd.read_parquet(PARENT/"FORECASTS.parquet", columns=[*KEY, "eligible", *ARMS])
    calls = pd.read_parquet(HERE/"CALLS.parquet")
    raw_calls = prob_readback(archived, calls, target)
    f = calls.merge(target, on=KEY, validate="one_to_one")
    assert len(f) == len(calls) == lock["scheduled_rows"] and f.eligible.sum() == lock["eligible_rows"]
    daily = daily_pairs(f[f.eligible], PAIRS)
    want = pd.read_parquet(HERE / "DAY_SCORES.parquet")
    day_key = ["comparison", "metric", "treatment", "date_id"]
    assert_table(daily, want, day_key)
    contrasts = study_gains(daily)
    assert_table(contrasts, pd.read_csv(HERE/"CONTRASTS.csv", dtype={"period": str}), ["period", *day_key[:-1]])
    grades = intervals({name: group.set_index("date_id").value for name, group in
                        daily.query("metric=='brier' and treatment=='adverse'").groupby("comparison")})
    summary = pd.DataFrame({"comparison": name, "adverse_gain": i["mean"], "dates": i["sessions"],
                            "blocks": i["blocks"], "se": i["se"], "critical": i["critical"],
                            "lower": i["low"], "upper": i["high"], "adverse_lower_positive": i["low"]>0}
                           for name, i in grades.items())
    assert_table(summary, pd.read_csv(HERE/"ADVERSE_INTERVALS.csv"), ["comparison"])
    levels, reliability, coverage = levels_tables(f)
    for name, calculated, index in (("LEVELS.csv", levels, ["period", "arm", "version"]),
                                    ("RELIABILITY.csv", reliability, ["period", "arm", "version", "decile"]),
                                    ("COVERAGE.csv", coverage, ["period"])):
        assert_table(calculated, pd.read_csv(HERE/name, dtype={"period":str}), index)
    frozen = pd.read_csv(PARENT/"PROBABILITY_LEVELS.csv", dtype={"period":str}).set_index(["period","arm"])
    fresh = levels.query("version=='original' and period!='2019–2021'").set_index(["period","arm"])
    for new, old in [("brier_resolved", "equal_session_brier"), ("logloss_resolved","equal_session_logloss")]:
        close(fresh[new], frozen.loc[fresh.index,old])
    day_cutoff = int(np.datetime64("2019-01-01", "D").astype(int))
    parent_daily = pd.read_parquet(PARENT/"DAILY_PROBABILITY_GAINS.parquet", filters=[("date_id", ">=", day_cutoff)])
    before = daily_pairs(f[f.eligible], [(x,x,"C") for x in "ABD"]).rename(columns={"comparison":"comparator"})
    fields = ["date_id","comparator","metric","treatment","value"]
    assert_table(before[fields], parent_daily[fields], fields[:-1])
    result = read(HERE/"RESULT.json")
    earned = [m for m in ARMS if grades[f"{m}_corrected_vs_{m}_original"]["low"]>0]
    taylor = all(grades[f"C_corrected_vs_{m}_corrected"]["low"]>0 for m in "ABD")
    assert result["arms_earning_further_validation"] == earned and result["taylor_specific_gate"] == taylor
    receipt = {"utc": now(), "across_same_dates": True, "source_custody": {
        "root_design_sha256": sha(PACKET/"DESIGN_LOCK.json"), "design_sha256": sha(HERE/"DESIGN_LOCK.json"),
        "call_lock_sha256": sha(HERE/"CALL_LOCK.json"), "archived_group_count": meta.num_row_groups,
        "earlier_rows_used_for_fit": True, "protected_2022_and_later_rows_opened": 0},
        "call_readback": raw_calls, "daily_score_rows": len(daily), "inherited_daily_rows": len(before),
        "level_rows": len(levels), "reliability_rows": len(reliability), "simultaneous_adverse_intervals": grades,
        "qualifying_calibration_arms": earned, "qualifying_taylor-specific_advantage": taylor,
        "verified_inputs": {name:sha(HERE/name) for name in ("ADVERSE_INTERVALS.csv", "RESULT.json", "DAY_SCORES.parquet")}}
    write("CALIBRATION_READBACK.json", receipt)
    print(json.dumps({"corrected_arms": earned, "taylor_specific": taylor, "daily_rows": len(daily),
                      "readback":raw_calls, "adverse_intervals": grades}, indent=2))


if __name__ == "__main__":
    main()
