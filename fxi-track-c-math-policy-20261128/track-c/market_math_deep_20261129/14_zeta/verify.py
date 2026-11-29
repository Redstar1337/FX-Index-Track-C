"""Read back exact timing masks and paired score points from the sealed forecasts."""
import zeta_inputs as d
import zeta_models as m
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def manual_label(tape, row):
    quotes = d.old.marks(tape, int(row.decision) + np.arange(d.HORIZON))
    witnesses = set()
    for minute, price in enumerate(quotes):
        if not np.isfinite(price):
            witnesses.add(minute // d.STEP)
        elif abs(10000.*np.log(price / row.anchor)) >= row.barrier_bps:
            witnesses.add(minute // d.STEP)
            break
    else:
        witnesses.add(d.NSTEP)
    result = sum(1 << index for index in witnesses)
    if np.isfinite(quotes).all():
        previous = np.r_[row.anchor, quotes]
        variance = np.sum((10000.*np.diff(np.log(previous)))**2)
        mark = int(variance > 1.25 * max(1e-12, 60.*float(row.variance_rate)))
    else:
        mark = -1
    return result, mark


def readback():
    name = ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json", "SCORER_SEAL.json",
            "FORECAST_LOCK.json", "SCORE_SEAL.json")
    for key in name:
        d.verify(key)
    assert d.read(d.ROOT / name[-1])["forecast_lock_sha256"] == d.digest(d.ROOT / name[-2])
    assert not d.read(d.ROOT / name[-2])["reserve_opened"]
    earlier = d.read(d.ROOT / "EARLIER_SEARCH.json")
    assert earlier["training_last_maturity"] < d.old.INNER_CUT
    assert earlier["validation_last_maturity"] < d.old.old.FIT_CUT
    assert len(earlier["earlier_scores"]) == 2*d.NPLACEBO
    bank = d.library()
    score = pd.read_csv(d.ROOT / "PAIRED.csv")
    score = score[(score.year == "all") & (score.outcome == "timing") & (score.hypothesis == "representation")]
    cover = pd.read_csv(d.ROOT / "COVERAGE.csv")
    counts = {"issued":0, "ambiguous":0, "exact":0, "scheduled":0, "survived":0}
    spot_checks, point_count = [], 0
    for market in d.MARKETS:
        tape = d.old.old.Tape(market)
        for frame, clock in d.tags(market):
            tag = d.tag(market, frame, clock)
            calls = d.pq.read_table(d.ROOT / f"CALLS_{tag}.parquet", use_threads=False).to_pandas()
            lab = d.pq.read_table(d.ROOT / f"LABELS_{tag}.parquet", use_threads=False).to_pandas()
            keys = ["day", "decision", "maturity"]
            pd.testing.assert_frame_equal(calls[keys], lab[keys])
            assert (calls.decision + 60 == calls.maturity).all()
            assert (calls.maturity <= calls.close_minute).all() and (calls.maturity < d.old.old.END).all()
            assert (calls.loc[calls.ready, "break_clock"] <= calls.loc[calls.ready, "decision"]).all()
            g = pd.concat((calls, lab.drop(columns=keys)), axis=1)
            r = g.loc[g.ready].reset_index(drop=True)
            mask = d.masks_to_categories(r.possible_mask)
            known = mask.sum(1) == 1
            assert mask.any(1).all()
            take = list(np.flatnonzero(known)[:1]) + list(np.flatnonzero(~known)[:1])
            for j in take:
                row = r.iloc[j]
                count, mark = manual_label(tape, row)
                assert count == row.possible_mask and mark == row.mark
                spot_checks.append({"case":tag, "decision":int(row.decision), "possible_mask":count, "mark":mark})
            counts["issued"] += len(r)
            counts["ambiguous"] += int((~known).sum())
            counts["exact"] += int(known.sum())
            counts["scheduled"] += len(g)
            counts["survived"] += int((known & mask[:, -1]).sum())
            pack = joblib.load(d.ROOT / f"FIT_{tag}.joblib")
            with np.load(d.ROOT / f"BASE_{tag}.npz", allow_pickle=False) as z:
                for family in m.FAMILIES:
                    unit = pack[family]
                    common = z[family]
                    b = m.hazard_probability(common, unit["calibration"])
                    logits, cal = m.shifted_logits(common.ravel(), bank["zeta"], m.ages(r).ravel(), unit["add"]["zeta"])
                    a = m.hazard_probability(logits.reshape(common.shape), cal)
                    ii = mask.argmax(1)[known]
                    reduced = np.log(a[known, ii]/b[known, ii])
                    point = pd.Series(reduced, index=r.day[known]).groupby(level=0).mean().mean()
                    published = score.loc[(score.market == market)&(score.frame == frame)
                                          &(score.clock == clock)&(score.family == family)]
                    assert len(published) == 1
                    np.testing.assert_allclose(point, published.gain.iat[0], rtol=1e-10, atol=1e-11)
                    point_count += 1
    assert point_count == 32
    only = cover.loc[cover.year.eq("all")]
    mapping = {"issued":"issued", "ambiguous":"ambiguous_bin", "exact":"identified_bin",
               "scheduled":"eligible", "survived":"known_no_hit60"}
    assert all(counts[k] == only[v].sum() for k,v in mapping.items())
    result = {"status":"PASS", "numeric_score_points":point_count, "manual_quote_masks":spot_checks,
              "totals":counts, "safe_archive_reserve_opened":False}
    path = d.ROOT / "INDEPENDENT_READBACK.json"
    if path.exists():
        assert d.read(path) == result
    else:
        d.save(path, result)
    print({"points":point_count, "manual_masks":len(spot_checks), **counts}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        readback()
