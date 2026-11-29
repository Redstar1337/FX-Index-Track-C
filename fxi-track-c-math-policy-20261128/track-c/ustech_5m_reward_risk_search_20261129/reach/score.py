"""Date-weighted reach and side comparisons on the frozen configurations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from reach_model import outcomes
from packet import ROOT,verify,read,seal,parquet_out,csv_out

HERE=Path(__file__).resolve().parent


def first_event_gain(lo,hi,p0,p1):
    # Comparator loss minus extended-model loss at the same unknown label.
    a=np.square(p0-lo)-np.square(p1-lo)
    b=np.square(p0-hi)-np.square(p1-hi)
    return np.where(lo==hi,a,np.nan),np.minimum(a,b),np.maximum(a,b)


def shared_rank_gain(truth,ordinary,augmented):
    coefficient=.5*(augmented-ordinary)
    known=np.isfinite(truth)
    exact=coefficient*truth
    return np.where(known,exact,np.nan),np.where(known,exact,-np.abs(coefficient)),np.where(known,exact,np.abs(coefficient))


def paired_intervals(per_date):
    first=np.datetime64("2019-12-30","D").astype(int)
    end=np.datetime64("2021-12-20","D").astype(int)
    nblocks=(end-first)//28+1
    rng=np.random.default_rng(291129)
    signs=rng.choice([-1.,1.],size=(8192,nblocks))
    all_results=[]
    for (family,treatment),group in per_date.groupby(["family","treatment"],sort=False):
        estimates=[]
        influences=[]
        for (cfg,contrast),sl in group.groupby(["config_id","contrast"],sort=False):
            val=sl[sl.value.notna()].sort_values("date_id")
            n=len(val)
            ids=(val.date_id.to_numpy(int)-first)//28
            assert np.all((ids>=0)&(ids<nblocks))
            cnt=np.bincount(ids,minlength=nblocks)
            sums=np.bincount(ids,weights=val.value.to_numpy(),minlength=nblocks)
            used=int((cnt>0).sum())
            mu=val.value.mean()
            influence=(sums-mu*cnt)*np.sqrt(used/(used-1))/n if used>=2 else np.zeros(nblocks)
            se=float(np.linalg.norm(influence))
            influences.append(influence/se if se>1e-15 else np.zeros(nblocks))
            yr=val.groupby("year").value.mean().to_dict()
            estimates.append(dict(family=family,treatment=treatment,config_id=cfg,contrast=contrast,days=n,
                           blocks=used,estimate=mu,se=se,year2020=yr.get(2020,np.nan),year2021=yr.get(2021,np.nan)))
        maxima=np.abs(signs@np.stack(influences).T).max(axis=1)
        c=float(np.quantile(maxima,.95,method="higher"))
        for row in estimates:
            row["family_critical"]=c
            row["low"]=row["estimate"]-c*row["se"] if row["blocks"]>=2 else np.nan
            row["high"]=row["estimate"]+c*row["se"] if row["blocks"]>=2 else np.nan
            all_results.append(row)
    return pd.DataFrame(all_results)


def dates(packed,config,family,contrast,frame,triplet):
    for name,value in zip(["resolved","adverse","favorable"],triplet,strict=True):
        sample=pd.DataFrame({"date_id":frame.date_id.to_numpy(),"year":frame.year.to_numpy(),"value":np.asarray(value)})
        daily=sample.groupby(["date_id","year"],as_index=False).value.mean()
        packed.append(daily.assign(config_id=config,family=family,contrast=contrast,treatment=name))


def metrics(frame):
    known=frame.lo.eq(frame.hi)
    paired=frame.long_net.notna()&frame.short_net.notna()
    r=frame.loc[known]
    d=frame.loc[paired]
    return {"eligible":len(frame),"sessions":int(frame.date_id.nunique()),"reach_known":len(r),
            "any_target_lower_count":int(frame.lo.sum()),"any_target_upper_count":int(frame.hi.sum()),
            "definite_long":int(frame.long_lo.sum()),"possible_long":int(frame.long_hi.sum()),
            "definite_short":int(frame.short_lo.sum()),"possible_short":int(frame.short_hi.sum()),
            "reach_base_rate_known":r.lo.mean(),"ordinary_brier":((r.ordinary-r.lo)**2).groupby(r.date_id).mean().mean(),
            "augmented_brier":((r.augmented-r.lo)**2).groupby(r.date_id).mean().mean(),
            "observed_rate_equal_day":r.groupby("date_id").lo.mean().mean(),
            "ordinary_mean_p_equal_day":r.groupby("date_id").ordinary.mean().mean(),
            "augmented_mean_p_equal_day":r.groupby("date_id").augmented.mean().mean(),
            "sides_paired":len(d),"side_unknown":int((~paired).sum()),"realized_payoff_ties":int(d.true.eq(0).sum()),
            "ordinary_side_accuracy_equal_day":((1+d.ord_rank*d.true)/2).groupby(d.date_id).mean().mean(),
            "augmented_side_accuracy_equal_day":((1+d.aug_rank*d.true)/2).groupby(d.date_id).mean().mean()}


def fixtures():
    q=first_event_gain(np.array([0,1,0]),np.array([0,1,1]),np.array([.5]*3),np.array([.8]*3))
    for i,w in enumerate([[-.39,.21,np.nan],[-.39,.21,-.39],[-.39,.21,.21]]):
        np.testing.assert_allclose(q[i],w,rtol=0,atol=1e-14,equal_nan=True)
    q=shared_rank_gain(np.array([1,-1,np.nan,np.nan,0]),np.array([-1,1,1,0,1]),np.array([1,1,1,-1,-1]))
    np.testing.assert_equal(q[1],np.array([1.,0.,0.,-.5,0.]))
    np.testing.assert_equal(q[2],np.array([1.,0.,0.,.5,0.]))
    return True


def run():
    assert fixtures()
    call=verify("EVAL_CALL_LOCK.json")
    ids=call["selected_config_ids"]
    x=pd.read_parquet(HERE/"REACH_FORECASTS.parquet")
    a=pd.read_parquet(ROOT/"learn/2020_2021_FORECASTS.parquet")
    k=["date_id","t","config_id"]
    df=x.merge(a[k+["ordinary_long_bps","ordinary_short_bps","plus_long_bps","plus_short_bps"]],on=k,validate="one_to_one")
    labels=pd.concat([outcomes(y,ids,net=True) for y in (2020,2021)],ignore_index=True)
    df=df.merge(labels,on=k,validate="one_to_one")
    assert len(df)==len(x)==len(a)==len(labels) and (df.path_ready==df.eligible).all()
    df=df[df.eligible].copy()
    df["true"]=np.sign(df.long_net-df.short_net)
    df["ord_rank"]=np.sign(df.ordinary_long_bps-df.ordinary_short_bps)
    df["aug_rank"]=np.sign(df.plus_long_bps-df.plus_short_bps)
    levels=[]
    daily=[]
    for i,frame in df.groupby("config_id"):
        dates(daily,i,"reach","augmented_minus_ordinary_brier",frame,first_event_gain(frame.lo,frame.hi,frame.ordinary,frame.augmented))
        z=np.zeros(len(frame))
        for name,base,arm in [("ordinary_minus_chance",z,frame.ord_rank),("augmented_minus_chance",z,frame.aug_rank),
                              ("augmented_minus_ordinary",frame.ord_rank,frame.aug_rank)]:
            dates(daily,i,"side",name,frame,shared_rank_gain(frame.true,base,arm))
        for period,g in [("all",frame),("2020",frame[frame.year==2020]),("2021",frame[frame.year==2021])]:
            levels.append({"config_id":int(i),"period":period,**metrics(g)})
    per_date=pd.concat(daily,ignore_index=True)
    interval=paired_intervals(per_date)
    csv_out(HERE/"SCORES.csv",pd.DataFrame(levels))
    csv_out(HERE/"INTERVALS.csv",interval)
    parquet_out(HERE/"DAILY.parquet",per_date)
    seal("reach/RESULTS.json",[HERE/n for n in ["score.py","SCORES.csv","INTERVALS.csv","DAILY.parquet","REACH_FORECAST_SEAL.json"]]+
         [ROOT/"EVAL_CALL_LOCK.json",ROOT/"paths/PATHS_2020.json",ROOT/"paths/PATHS_2021.json"],
         selected_config_ids=ids,graded="2020–2021 development",separate_families=["any-side Brier gain","side rank gains"])
    print(interval.query("treatment=='adverse'")[["family","contrast","estimate","low","high"]].to_string(index=False))


if __name__=="__main__":
    if sys.argv[1:]==["fixture"]:
        print("Fixtures",fixtures())
    else:
        run()
