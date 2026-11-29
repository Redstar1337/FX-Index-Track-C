"""Post-score controls, predeclared artificial null, and the preselected chart example."""
import history as h
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr, t as student


def synthetic():
    rng = np.random.default_rng(458120)
    sigma = 4.
    mean = -.5 * sigma**2 / 1e4
    moves = mean + sigma*rng.standard_normal((4096, 65))
    past, y = moves[:, :64][:, ::-1], moves[:, 64]
    vol = np.sqrt((past[:, :32]**2).mean(axis=1))
    x = h.encoded(past[:, 0], vol)["collatz_signed_endpoint"]
    digit = h.digit_array(past, 1)
    assert np.array_equal(digit, h.digit_array(past, 10))
    digits = np.stack([(digit == d).sum(axis=1) for d in range(1, 10)], axis=1)
    distance = (.5*abs((digits + 9*h.BEN)/73 - h.BEN)).sum(axis=1)
    gp = h.gp_history(past, vol, np.full(len(y), 24), 5)
    prices = np.exp(np.cumsum(moves / 1e4, axis=1))
    r1 = 1e4 * np.log(prices[:, 63] / prices[:, 62])
    r2 = 1e4 * np.log((prices[:, 63]*100) / (prices[:, 62]*100))
    c1, c2 = h.encoded(r1, vol), h.encoded(r2, vol)
    assert all(np.array_equal(c1[k], c2[k]) for k in c1)
    rows = []
    for name, values in (("Collatz signed endpoint", x), ("Zeta posterior mean", gp["zeta_mean"]),
                         ("Benford distance", distance), ("Trailing GBM drift", past[:, :32].mean(axis=1))):
        rows.append(dict(feature=name, signed_next_return_spearman=float(spearmanr(values, y).statistic)))
    h.save(h.ROOT/"SYNTHETIC_NULL.json", dict(seed=458120, paths=len(y), observed_up=float(np.mean(y>0)),
        analytic_up=float(ndtr(mean/sigma)), central80_coverage=float(np.mean(abs(y-mean)<=1.281551565545*sigma)),
        mean_simple_return_bps=float(np.mean(1e4*np.expm1(y/1e4))), mean_log_change_bps=float(y.mean()),
        digit1_fraction=float((digit==1).mean()), benford_prediction=float(h.BEN[0]),
        whole_decade_digit_mismatches=0, quote_rebase_seed_mismatches=0, associations=rows))


def paired_mean(v, times):
    blocks = (times // h.DAY - pd.Timestamp("2018-01-01",tz="UTC").value // 1_000_000 // h.DAY) // 28
    n = len(v)
    mean = np.mean(v)
    b = np.unique(blocks)
    se = np.sqrt(len(b)/(len(b)-1) * sum(np.sum(v[blocks==k] - mean)**2 for k in b)) / n
    return mean, mean-student.ppf(.975, len(b)-1)*se, mean+student.ppf(.975,len(b)-1)*se


def neutral_control():
    out, ages, traces = [], [], []
    for m in h.MARKETS:
        inputs = h.read_dataset("INPUT", m)
        past = h.read_dataset("PRIOR", m)
        future = h.read_dataset("FORWARD", m)
        for fr in h.FRAMES:
            inp = inputs[inputs.frame.eq(fr)].reset_index(drop=True)
            core = h.good_period(inp, 2013, 2015)
            cal = h.good_period(inp, 2016, 2016)
            py = past[past.frame.eq(fr)].set_index("decision_ms").reindex(inp.decision_ms)
            valid = inp.common & (py.direction.to_numpy() >= 0)
            cls = py.direction.to_numpy()
            core_p = np.bincount(cls[valid & core].astype(int), minlength=3) + .5
            core_p = core_p/core_p.sum()
            slots = []
            for j in range(4):
                sub = valid & core & inp.slot.eq(j)
                cnt = np.bincount(cls[sub].astype(int), minlength=3) + 20*core_p
                slots.append(cnt / cnt.sum())
            tie = ((cls[valid & cal] == 1).sum() + .5) / ((valid & cal).sum() + 1.5)
            calls = pd.read_parquet(h.ROOT/f"CALL_{m}_{fr}.parquet")
            x = calls[calls.year.ge(2018)].merge(future[future.frame.eq(fr)],on=["decision_ms","year"],validate="one_to_one")
            f = x[x.direction.ge(0)]
            truth = np.eye(3)[f.direction.to_numpy(int)]
            p = f[["gbm0.down","gbm0.tie","gbm0.up"]].to_numpy()
            local = f[["local.down","local.tie","local.up"]].to_numpy()
            def score(z):return ((z - truth)**2).sum(axis=1)
            base = score(p)
            arms = {"martingale_gbm":p,"equal_odds":np.tile([.5,0,.5],(len(f),1)),
                "equal_odds_2016_ties":np.tile([(1-tie)/2,tie,(1-tie)/2],(len(f),1)),
                "historical_slot":np.array(slots)[f.slot],
                "local_zero_tilt":np.column_stack([(1-local[:,1])/2,local[:,1],(1-local[:,1])/2]),
                "fitted_local":local}
            for arm, values in arms.items():
                loss = score(values)
                gain, low, hi = paired_mean(loss - base, f.decision_ms.to_numpy())
                out.append(dict(market=m,frame=fr,comparison=arm,n=len(f),brier=loss.mean(),
                    gbm_gain_vs_comparison=gain,exploratory_low=low,exploratory_high=hi,
                    mean_pup=values[:,2].mean(),minimum_pup=values[:,2].min(),maximum_pup=values[:,2].max(),
                    mean_ptie=values[:,1].mean(),observed_tie=truth[:,1].mean(),observed_up=truth[:,2].mean(),
                    modal_down_fraction=np.mean(values.argmax(axis=1)==0)))
            for low, high in ((0,0),(1,2),(3,5),(6,10),(11,63)):
                valid=x.age95.between(low,high)&x.event_magnitude.notna()&x.event_95_wigner.notna()
                a=x[valid]
                ages.append(dict(market=m,frame=fr,age_low=low,age_high=high,n=len(a),
                    event_rate=(a.event_magnitude>a.threshold95).mean(),
                    wigner=a.event_95_wigner.mean(),flexible=a.event_95_flexible.mean()))
            if m == "GBPUSD":
                k = h.load(h.ROOT/"PREFLIGHT.json")["example_decision_ms"]
                row = x.loc[x.decision_ms.eq(k)].iloc[0]
                for arm in ("gbm0","gbm_drift","collatz","zeta","standard_benford","local"):
                    traces.append(dict(market=m,frame=fr,arm=arm,decision_ms=k,mid=row.m0,
                        p_down=row[arm+".down"],p_tie=row[arm+".tie"],p_up=row[arm+".up"],
                        low_bps=row[arm+".q10"],median_bps=row[arm+".q50"],high_bps=row[arm+".q90"],
                        action=int(row[arm+".action"]),actual_bps=row.endpoint,
                        long_net_bps=row.long,short_net_bps=row.short))
    h.save_csv(h.ROOT/"NEUTRAL_BENCHMARKS.csv",pd.DataFrame(out))
    h.save_csv(h.ROOT/"EVENT_BY_AGE.csv",pd.DataFrame(ages))
    h.save_csv(h.ROOT/"EXAMPLE.csv",pd.DataFrame(traces))


if __name__ == "__main__":
    synthetic()
    neutral_control()
