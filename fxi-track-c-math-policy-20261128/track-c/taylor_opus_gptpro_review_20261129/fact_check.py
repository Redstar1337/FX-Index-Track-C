"""Check factual claims in the independent reviews without fitting or grading a new model."""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import file_digest
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
T=HERE.parent/"ustech_5m_discrete_taylor_nomination_20261129"
H=HERE.parent/"market_math_deep_20261129/07_hazard"


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def checked(folder,name):
    d=json.loads((folder/"DELIVERY.json").read_bytes())
    p=folder/name
    assert digest(p)==d["files"][name],p
    return p


def monotonic_check():
    threshold=json.loads(checked(T,"NOMINATIONS.json").read_bytes())["thresholds"]["C"]
    v=pd.read_parquet(checked(T,"CALIBRATION_2017_CALLS.parquet"),columns=["t","date_id","eligible","C","C_flag"])
    v=v[v.eligible].copy()
    f=pd.read_parquet(checked(T,"FORECASTS.parquet"),columns=["t","eligible","C","C_flag","session_end"])
    f=f[f.eligible].copy()
    m=lambda x:expit(logit(x)+.338)
    def compare(df):
        # The published deterministic t-based tie break is preserved for a strictly increasing map.
        p=df.C.to_numpy()
        old=df.C_flag.to_numpy(bool)
        shifted=(m(p)>m(threshold[0]))|((m(p)==m(threshold[0]))&old)
        assert np.array_equal(old,shifted)
        return int(np.count_nonzero(old!=shifted))
    b=pd.read_csv(checked(T,"RELIABILITY.csv"),float_precision="round_trip")
    b=b[(b.period=="all")&(b.arm=="C")&(b.known>0)]
    w=b.known.to_numpy()/b.known.sum()
    raw=w@((b.mean_p-b.observed)**2)
    illustrative=w@((m(b.mean_p)-b.observed)**2)
    # Fraction of pre-existing flagged clocks where same within-session opening is available by schedule.
    g=f[f.C_flag]
    full_h={k:int((g.t+k<g.session_end).sum()) for k in [31,61,91,181,361]}
    return {"rehearsal_flags_changed_under_same_strict_map":compare(v),"later_flags_changed_under_same_strict_map":compare(f),
        "later_flags":int(f.C_flag.sum()),"later_eligible":len(f),"binned_reliability_raw_count_weight":float(raw),
        "binned_reliability_after_reviewer_stated_hindsight_shift":float(illustrative),
        "transformed_bin_means_eval_only":True,"later_flags_with_full_horizon_by_end_minute":full_h,
        "2017_saved_call_columns":list(pd.read_parquet(T/"CALIBRATION_2017_CALLS.parquet").columns),
        "2017_target_file_in_study":any("2017" in p.name and "LABEL" in p.name for p in T.glob("*"))}


def coherence_potential():
    # Pure geometry of a single frozen set of rehearsal predictions; ignore every price/label/return column.
    deadlines=np.array([5,10,15,20,30,45,60]);weights=np.diff(np.r_[0,deadlines])/60
    names=[f"direct_price_{d}_{j}" for d in deadlines for j in range(3)]
    path=checked(H,"GATE_CALLS_USTech.parquet")
    df=pd.read_parquet(path,columns=["date_id","offset","issued",*names])
    df=df[df.issued].copy()
    p=df[names].to_numpy(dtype=float).reshape(-1,len(deadlines),3)
    assert np.isfinite(p).all() and (p>=0).all()
    p/=p.sum(axis=2,keepdims=True)
    causes=p[:,:,:2]
    rising=np.maximum.accumulate(causes,axis=1)
    drop=(rising-causes).max(axis=(1,2))
    # This q is a feasible witness for an upper bound on distance to the coherent set, not a proposed forecast.
    rising=rising/np.maximum(1,rising[:,-1,:].sum(axis=1))[:,None,None]
    alt=np.concatenate([rising,1-rising.sum(axis=2,keepdims=True)],axis=2)
    assert (np.diff(alt[:,:,:2],axis=1)>=-2e-15).all() and (alt>=-2e-15).all()
    dist=np.sqrt(np.einsum("nh,h->n",np.sum((alt-p)**2,axis=2),weights))
    worst=np.zeros(len(df))
    for start in range(len(deadlines)+1):
        for side in range(2):
            y=np.zeros((len(deadlines),3));y[:start,2]=1;y[start:,side]=1
            sq=np.einsum("nh,h->n",np.sum((p-y)**2,axis=2),weights)
            worst=np.maximum(worst,np.sqrt(sq))
    bound=2*worst*np.minimum(dist,worst)-np.minimum(dist,worst)**2
    tab=pd.DataFrame({"offset":df.offset.to_numpy(),"id":df.date_id.to_numpy(),"drop":drop,"bound":bound})
    groups=[]
    for off,g in tab.groupby("offset"):
        non=g[g["drop"]>1e-7]
        groups.append({"origin_offset":int(off),"issued_side_views":len(g),"violations_gt_1e_7":len(non),
            "fraction":len(non)/len(g),"median_max_cause_drop_among_violators":float(non["drop"].median()) if len(non) else None,
            "largest_drop":float(g["drop"].max()),"worst_possible_gain_upper_equal_session_all_issued":float(g.groupby("id").bound.mean().mean())})
    return {"source":str(path),"source_sha256":digest(path),"source_year":2017,"horizon_weights":weights.tolist(),
        "denominator":"all issued side forecasts at each offset, without conditioning on future fills or label resolution",
        "meaning":"An upper bound for any possible equal-date integrated Brier gain of the exact nearest joint projection on this rehearsal roster. Computed using a simple feasible envelope and max loss over possible coherent event paths. No projection fit, outcomes or measured scoring gain.",
        "offsets":groups}


if __name__=="__main__":
    m=monotonic_check()
    c=coherence_potential()
    out={"utc":datetime.now(timezone.utc).isoformat(),"calibration_and_budget":m,"first_passage_forecast_only":c,
         "script_sha256":digest(Path(__file__)),"new_fits":0,"new_price_paths":0}
    with (HERE/"FACT_CHECK.json").open("x",encoding="utf-8") as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps({"monotone_flags_changed":m["later_flags_changed_under_same_strict_map"],
               "reliability":[m["binned_reliability_raw_count_weight"],m["binned_reliability_after_reviewer_stated_hindsight_shift"]],
               "horizon_availability":m["later_flags_with_full_horizon_by_end_minute"],"rehearsal":c["offsets"]}))
