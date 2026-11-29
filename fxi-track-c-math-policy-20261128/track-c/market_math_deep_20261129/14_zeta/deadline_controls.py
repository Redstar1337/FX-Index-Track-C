"""Grade all already-locked matched curves at the three cumulative deadlines."""
import zeta_inputs as d
import zeta_models as m
import zeta_score as s
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def readback():
    d.verify("FORECAST_LOCK.json")
    d.verify("SCORE_SEAL.json")
    bank = d.library()
    source = joblib.load(d.ROOT / "FIT_EURUSD_5_physical.joblib")
    choices = d.read(d.ROOT / "EARLIER_SEARCH.json")["choices"]
    pending, ranks = [], []
    for market in d.MARKETS:
        for frame, clock in d.tags(market):
            name = d.tag(market, frame, clock)
            a = d.pq.read_table(d.ROOT / f"CALLS_{name}.parquet", use_threads=False).to_pandas()
            b = d.pq.read_table(d.ROOT / f"LABELS_{name}.parquet", use_threads=False).to_pandas()
            keys = ["day","decision","maturity"]
            pd.testing.assert_frame_equal(a[keys], b[keys])
            ready = pd.concat((a, b.drop(columns=keys)), axis=1).loc[a.ready].reset_index(drop=True)
            e = s.Evidence(ready)
            with np.load(d.ROOT / f"BASE_{name}.npz", allow_pickle=False) as inputs:
                raw = {q:inputs[q] for q in inputs.files}
            fits = joblib.load(d.ROOT / f"FIT_{name}.joblib")
            sealed = d.read(d.ROOT / f"HASHES_{name}.json")["branches"]
            qz = {}
            values = {}
            for family, variant, prob, _ in m.predict(ready, raw, fits, bank, choices,
                                                       source if clock == "physical" else None):
                assert d.hash_values(prob) == sealed[f"{family}.{variant}"]["marginal"]
                if variant == "zeta":
                    qz[family] = prob
                for h, (hit, no_hit) in e.deadlines.items():
                    v = prob[:, :h//5].sum(1).clip(s.TINY, 1.-s.TINY)
                    known = hit ^ no_hit
                    v = -np.where(hit, np.log(v), np.log1p(-v))
                    values[(family,h,variant)] = e.average(v, known).mean()
                    if variant in ("ordinary","zeta"):
                        continue
                    pending.append(s.gain(e,qz[family],prob,None,None,s.meta(market,frame,clock,family),
                                          "zeta",variant,f"hit{h}","already_locked_deadline_specificity"))
            for family in ("linear","boost","mixture"):
                for h in (15,30,60):
                    k = (family,h,"zeta")
                    if k not in values:
                        continue
                    z = values[k]
                    library = np.array([values[(family,h,f"placebo_{j:02d}")] for j in range(d.NPLACEBO)])
                    ranks.append({**s.meta(market,frame,clock,family), "deadline":h,
                                  "rank":int((library < z).sum()+1), "zeta_log_loss":z,
                                  "ordinary_log_loss":values[(family,h,"ordinary")],
                                  "best_placebo_log_loss":library.min()})
        print("Scored locked deadline library", market, flush=True)
    s.csv("DEADLINE_PAIRED", s.intervals(pending))
    s.csv("DEADLINE_RANKS", ranks)
    paths=[d.ROOT/n for n in ("deadline_controls.py","DEADLINE_CONTROL_NOTE.md","DEADLINE_PAIRED.csv","DEADLINE_RANKS.csv")]
    d.seal("DEADLINE_READBACK.json",paths,same_already_locked_distributions=True,
           forecast_lock_sha256=d.digest(d.ROOT/"FORECAST_LOCK.json"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        readback()
