"""Readback of calls, endpoints, matched fallback and score points."""
from datetime import datetime, timezone

import memory_data as d
import memory_fit as fit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits


def verify():
    receipts = [d.verify(name) for name in (
        "DESIGN_SEAL.json", "SCORER_SEAL.json", "FORECAST_LOCK.json", "SCORE_SEAL.json",
    )]
    assert [r["utc"] for r in receipts] == sorted(r["utc"] for r in receipts)
    assert receipts[2]["forward_labels_opened"] == 0
    assert receipts[3]["forecast_lock_sha256"] == d.digest(d.ROOT / "FORECAST_LOCK.json")
    assert not (receipts[2]["reserve_opened"] or receipts[3]["reserve_opened"])
    d.verify_sources()
    supports = pd.read_csv(d.ROOT / "SUPPORT.csv")
    contrasts = pd.read_csv(d.ROOT / "PAIRED.csv")
    checked, traces, reserves, elapsed = [], [], {}, {}
    totals = np.zeros(5, dtype=np.int64)
    for market in d.MARKETS:
        src = d.load(d.ROOT / f"SOURCE_{market}.json")
        reserves[market] = src["latest_decoded_normalized_minute"]
        assert pd.Timestamp(reserves[market]) < pd.Timestamp("2022-01-01", tz="UTC")
        p = d.load(d.ROOT / f"PREFIX_{market}.json")
        assert len(p) == 4
        for row in p:
            assert row["last_source_minute"] == row["decision_minute"] - 1
            assert row["max_checked_feature_difference"] <= 2e-5
        traces.extend(p)
        for frame in d.FRAMES:
            for h in fit.experiment_horizons(market, frame):
                artifact = fit.artifact(market, frame, h)
                forecasts = pq.read_table(d.ROOT / f"CALLS_{artifact}.parquet", use_threads=False).to_pandas()
                settlement = pq.read_table(d.ROOT / f"LABELS_{artifact}.parquet", use_threads=False).to_pandas()
                cols = ["day", "decision", "entry_minute", "mark_minute", "maturity"]
                pd.testing.assert_frame_equal(forecasts[cols], settlement[cols])
                assert (forecasts.maturity < d.END).all()
                assert forecasts.decision.is_unique and forecasts.decision.is_monotonic_increasing
                if h:
                    assert (forecasts.mark_minute - forecasts.entry_minute == h).all()
                    assert (forecasts.entry_minute - forecasts.decision == 1).all()
                assert (forecasts.start_last_bar < forecasts.decision).all()
                early = d.load(d.ROOT / f"TRAIN_{artifact}.json")
                assert early["train"]["latest_known_maturity"] < d.FIT_CUT
                assert early["rehearsal"]["latest_known_maturity"] < d.CAL_CUT
                scale = 100000 if market in d.source.FX else 1000
                p0 = np.rint(settlement.entry_bid.to_numpy() * scale) + np.rint(settlement.entry_ask.to_numpy() * scale)
                p1 = np.rint(settlement.mark_bid.to_numpy() * scale) + np.rint(settlement.mark_ask.to_numpy() * scale)
                bps = 10_000. * np.log(p1 / p0)
                np.testing.assert_allclose(settlement.move_bps, bps, atol=1e-10, rtol=0., equal_nan=True)
                known = np.isfinite(bps)
                down, up = settlement.mark_ask.lt(settlement.entry_bid), settlement.mark_bid.gt(settlement.entry_ask)
                assert np.array_equal(settlement.quote_direction, np.where(known, np.where(up, 2, np.where(down, 0, 1)), -1))
                m = (supports.market.eq(market) & supports.frame.eq(d.FRAME_LABELS[frame]) & supports.period.eq("all")
                     & supports.horizon.eq(str(h) if h else "1session"))
                assert int(m.sum()) == 1
                support = supports.loc[m].iloc[0]
                assert support.scheduled_decisions == len(known) and support.known_targets == known.sum()
                static = forecasts.loc[~forecasts.core]
                metrics = ("p_down", "p_flat", "p_up", "size")
                for family in fit.FAMILIES:
                    fallback = static[[f"{family}_clock_{metric}" for metric in metrics]].to_numpy()
                    for arm in d.ARMS:
                        values = static[[f"{family}_{arm}_{metric}" for metric in metrics]].to_numpy()
                        np.testing.assert_array_equal(fallback, values)
                    base = forecasts[f"{family}_unsigned_size"].to_numpy(dtype=float)
                    challenger = forecasts[f"{family}_signed_size"].to_numpy(dtype=float)
                    difference = np.abs(base[known] - np.abs(bps[known])) - np.abs(challenger[known] - np.abs(bps[known]))
                    group = pd.Series(difference, index=forecasts.day[known]).groupby(level=0).mean()
                    c = contrasts.loc[(contrasts.market == market) & (contrasts.frame == d.FRAME_LABELS[frame])
                                      & (contrasts.horizon == support.horizon) & (contrasts.period == "all")
                                      & (contrasts.family == family) & (contrasts.endpoint == "size")
                                      & (contrasts.test == "signed") & (contrasts.control == "unsigned")]
                    assert len(c) == 1
                    np.testing.assert_allclose(c.gain.iat[0], group.mean(), atol=1e-9, rtol=0.)
                totals += [len(forecasts), int(known.sum()), len(static), int(forecasts.morphology.sum()), 1]
                checked.append(artifact)
                if frame == 1440:
                    elapsed[market] = [int(forecasts.elapsed_minutes.min()), int(forecasts.elapsed_minutes.max())]
    share = pd.read_csv(d.ROOT / "SHARED_SUPPORT.csv")
    exact = pq.read_table(d.ROOT / "SHARED_CLOCKS.parquet", use_threads=False).to_pandas()
    assert share.endpoint_and_label_identity.all() and (exact.mark_minute - exact.entry_minute == 60).all()
    assert len(exact) == share.loc[share.period.eq("all"), "shared_decisions"].sum()
    clock = pd.read_csv(d.ROOT / "DAILY_CALENDAR.csv")
    schedule = pq.read_table(d.ROOT / "DAILY_CLOCKS.parquet", use_threads=False).to_pandas()
    assert len(schedule) == clock.loc[clock.period.eq("all"), "issued"].sum()
    assert (schedule.scheduled_exclusions_crossed.eq(0)
            == schedule.immediate_next_scheduled_close.eq(schedule.maturity)).all()
    result = {
        "status": "PASS", "utc": datetime.now(timezone.utc).isoformat(), "hash_receipts_verified": 4,
        "forecast_cells": checked, "forecast_rows": int(totals[0]), "known_targets": int(totals[1]),
        "clock_fallback_rows": int(totals[2]), "complete_three_tuples": int(totals[3]),
        "prefix_tracers": len(traces), "size_gain_point_estimates_recomputed": int(totals[4] * 2),
        "cross_clock_identity_rows": int(len(exact)),
        "cross_exclusion_daily_calls": int(schedule.scheduled_exclusions_crossed.gt(0).sum()),
        "latest_decoded_minute_by_source": reserves, "daily_elapsed_minutes_min_max": elapsed,
    }
    receipt = d.ROOT / "VERIFICATION.json"
    if receipt.exists():
        previous = d.load(receipt)
        assert {k: v for k, v in result.items() if k != "utc"} == {k: v for k, v in previous.items() if k != "utc"}
    else:
        d.save_json(receipt, result)
    print(f"Verified {result['forecast_rows']:,} forecasts and {result['size_gain_point_estimates_recomputed']} paired points")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
