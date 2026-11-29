"""Read back the ordinary and nominated predictions by frozen event age."""
import zeta_inputs as d
import zeta_models as m
import zeta_score as s
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def score():
    d.verify("FORECAST_LOCK.json")
    d.verify("SCORE_SEAL.json")
    bank = d.library()
    result = []
    for market in d.MARKETS:
        for frame, clock in d.tags(market):
            tag = d.tag(market, frame, clock)
            a = d.pq.read_table(d.ROOT / f"CALLS_{tag}.parquet", use_threads=False).to_pandas()
            b = d.pq.read_table(d.ROOT / f"LABELS_{tag}.parquet", use_threads=False).to_pandas()
            keys = ["day", "decision", "maturity"]
            pd.testing.assert_frame_equal(a[keys], b[keys])
            g = pd.concat((a, b.drop(columns=keys)), axis=1).loc[a.ready].reset_index(drop=True)
            e = s.Evidence(g)
            fits = joblib.load(d.ROOT / f"FIT_{tag}.joblib")
            hashes = d.read(d.ROOT / f"HASHES_{tag}.json")["branches"]
            n = m.ages(g).ravel()
            at_risk, y, _ = m.risk(g)
            for family in m.FAMILIES:
                with np.load(d.ROOT / f"BASE_{tag}.npz", allow_pickle=False) as z:
                    base = z[family]
                params = fits[family]
                update, cal = m.shifted_logits(base.ravel(), bank["zeta"], n, params["add"]["zeta"])
                for key, q in (("ordinary",m.hazard_probability(base, params["calibration"])),
                               ("zeta",m.hazard_probability(update.reshape(base.shape),cal))):
                    assert d.hash_values(q) == hashes[f"{family}.{key}"]["marginal"]
                    labels = s.meta(market, frame, clock, family)
                    exact_loss = -np.log(q[e.range,e.first].clip(s.TINY,1.))
                    surv = np.cumsum(q[:, ::-1],axis=1)[:, ::-1][:, :-1]
                    hazard = (q[:, :-1]/surv).ravel()[at_risk]
                    hazard = hazard.clip(s.TINY,1.-s.TINY)
                    loss = -np.where(y == 1,np.log(hazard),np.log1p(-hazard))
                    for lo, hi in zip(s.EARLY_AGE[:-1], s.EARLY_AGE[1:], strict=True):
                        episode = g.age0.ge(lo).to_numpy() & g.age0.lt(hi).to_numpy()
                        valid = episode & e.unique
                        interval = (n[at_risk] >= lo) & (n[at_risk] < hi)
                        if episode.any() or interval.any():
                            result.append({**labels, "arm":key, "age_lower":lo, "age_upper":hi,
                                           "scheduled_supported":int(episode.sum()), "known_timing":int(valid.sum()),
                                           "date_weighted_timing_loss":e.average(exact_loss,valid).mean(),
                                           "positive_timing_events":int((valid & (e.first < d.NSTEP)).sum()),
                                           "known_risk_intervals":int(interval.sum()),
                                           "interval_weighted_hazard_loss":loss[interval].mean() if interval.any() else None})
    s.csv("AGE_SCORES",result)
    d.seal("AGE_READBACK.json",[d.ROOT/"age_scores.py",d.ROOT/"AGE_SCORES.csv"],
           same_already_locked_distributions=True,forecast_lock_sha256=d.digest(d.ROOT/"FORECAST_LOCK.json"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        score()
