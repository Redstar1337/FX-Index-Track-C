"""Independent probability, absence, timing, and invariance readback."""
import period_data as d
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def check():
    names = ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json", "SCORER_SEAL.json",
             "FORECAST_LOCK.json", "SCORE_SEAL.json")
    receipt = {key: d.verify(key) for key in names}
    assert receipt["FORECAST_LOCK.json"]["forward_outcomes_opened"] == 0
    assert receipt["SCORE_SEAL.json"]["forecast_lock_sha256"] == d.digest(d.ROOT / "FORECAST_LOCK.json")
    assert not receipt["SCORE_SEAL.json"]["reserve_opened"]
    assert receipt["FORECAST_LOCK.json"]["utc"] < receipt["SCORE_SEAL.json"]["utc"]
    assert all(receipt[key]["utc"] < receipt["FORECAST_LOCK.json"]["utc"] for key in names[:4])
    earlier = d.read(d.ROOT / "EARLIER_SEARCH.json")
    assert earlier["fit_last_maturity"] < d.INNER_CUT
    assert earlier["validation_last_maturity"] < d.old.FIT_CUT
    scores = pd.read_csv(d.ROOT / "PAIRED.csv")
    clocks = pd.read_csv(d.ROOT / "CLOCK_OVERLAP.csv")
    assert clocks.endpoints_identical.all()
    periods = d.read(d.ROOT / "FREQUENCIES.json")
    bands = np.array(periods["nominal_frequencies_per_base"]) + np.asarray(periods["random_translations"])[:, None]
    np.testing.assert_allclose(bands[:, 1] - bands[:, 0], periods["same_separation"], atol=1e-15, rtol=0.)
    maximum = {"float32_shift_probability": 0.}
    totals = {"scheduled": 0, "issued": 0, "known": 0, "indeterminate": 0, "positive_incomplete": 0}
    sample_points = []
    for path in sorted(d.ROOT.glob("CALLS_*.parquet")):
        call = d.pq.read_table(path, use_threads=False).to_pandas()
        end = d.pq.read_table(d.ROOT / path.name.replace("CALLS_", "LABELS_"), use_threads=False).to_pandas()
        keys = ["day", "decision", "maturity"]
        pd.testing.assert_frame_equal(call[keys], end[keys])
        assert (call.maturity == call.decision + d.HORIZON).all()
        assert (call.maturity <= call.close_minute).all() and (call.maturity < d.old.END).all()
        ar = call.period_named.to_numpy(dtype=float)
        q = call.ordinary.to_numpy(dtype=float)
        sh = call.period_shifted_equivalent.to_numpy(dtype=float)
        issued = np.isfinite(q)
        np.testing.assert_array_equal(issued, np.isfinite(ar))
        np.testing.assert_array_equal(issued, np.isfinite(sh))
        assert (issued == np.isfinite(call.coordinate)).all()
        assert (call.break_clock <= call.decision).all()
        t = end.truth.to_numpy()
        assert np.isin(t, (-1, 0, 1)).all()
        assert end.full_future.eq(end.future_minutes_observed.eq(d.HORIZON)).all()
        assert (end.first_witness_minute.gt(0) == end.truth.eq(1)).all()
        assert ((t != 0) | end.full_future.to_numpy()).all()
        delta = np.max(np.abs(ar[issued] - sh[issued]))
        maximum["float32_shift_probability"] = max(maximum["float32_shift_probability"], float(delta))
        assert delta <= 6e-8
        ok = issued & (t >= 0)
        scores_again = np.log(np.where(t[ok] == 1, ar[ok], 1.-ar[ok])
                              / np.where(t[ok] == 1, q[ok], 1.-q[ok]))
        by_day = pd.Series(scores_again, index=call.day[ok]).groupby(level=0).mean()
        same = scores.loc[scores.year.eq("all") & scores.branch.eq(call.branch.iat[0])
                          & scores.market.eq(call.market.iat[0]) & scores.frame.eq(str(call.frame.iat[0]))
                          & scores.population.eq("local") & scores.test.eq("period_named") & scores.control.eq("ordinary")]
        assert len(same) == 1
        np.testing.assert_allclose(by_day.mean(), same.gain.iat[0], rtol=1e-10, atol=1e-11)
        train = d.read(d.ROOT / path.name.replace("CALLS_", "TRAIN_").replace(".parquet", ".json"))
        assert train["last_fit_maturity"] < d.old.FIT_CUT and train["last_cal_maturity"] < d.old.CAL_CUT
        for k, v in train["equivalences"].items():
            if k != "origin_shift_minutes":
                maximum[k] = max(maximum.get(k, 0.), v)
        totals["scheduled"] += len(end)
        totals["issued"] += int(issued.sum())
        totals["known"] += int(ok.sum())
        totals["indeterminate"] += int((issued & (t < 0)).sum())
        totals["positive_incomplete"] += int((issued & (t == 1) & ~end.full_future.to_numpy()).sum())
        sample_points.append(path.name)
    source_audits = [d.read(d.ROOT / f"SOURCE_{market}.json") for market in d.MARKETS]
    tracer_count = sum(len(a["prefix_tracers"]) for a in source_audits)
    for audit in source_audits:
        assert audit["tape"]["latest_decoded_normalized_minute"][:10] < "2022-01-01"
        assert all(row["last_source_minute"] < row["decision"] for row in audit["prefix_tracers"])
    result = {"status": "PASS", "forecast_cells": len(sample_points), "independent_score_points": len(sample_points),
              "source_prefix_traces": tracer_count, "numerical_maxima": maximum, "view_counts": totals,
              "exact_shared_lattice_pair_rows": int(clocks.loc[clocks.year.eq("all"), "shared_decisions"].sum()),
              "reserve_opened": False}
    path = d.ROOT / "VERIFICATION.json"
    if path.exists():
        assert d.read(path) == result
    else:
        d.save(path, result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check()
