"""Venue support and earlier size-matched and identity-shuffled daily pooling controls."""
import sys
import common as c
import daily as d
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def fit_models(tr,shuffle):
    if len(tr)<100 or tr.date_id.nunique()<50:return None
    n=tr.groupby(["region","date_id"]).r.transform("size")*tr.groupby("region").date_id.transform("nunique")
    wt=1/n;wt/=wt.mean()
    x=d.feature_set(tr);rng=np.random.default_rng(291129)
    flags=[k for k in x if k.startswith(("domain_","venue_"))]
    if shuffle:x.loc[:,flags]=x[flags].to_numpy()[rng.permutation(len(x))]
    return [HistGradientBoostingRegressor(loss="quantile",quantile=q,**c.OPT).fit(x,tr.y,sample_weight=wt) for q in (.1,.9)]

def fit(tag):
    p=f"DAILY_{tag}_";c.verify(p+"LOCK.json")
    data,_=d.source_roster()
    first=np.datetime64("2013-01-01","D").astype(int)
    g=data[data[d.COLS+["u"]].notna().all(axis=1)&data.date_id.ge(first)].copy()
    tr=g[g.u.lt(c.cutoff(2016))].copy();tr["y"]=d.join_target(tr,data);tr=tr.dropna(subset=["y"])
    calls=pd.read_parquet(c.ROOT/(p+"CALLS.parquet"))
    f=g.merge(calls[["date_id","member","region"]],on=["date_id","member","region"],validate="one_to_one")
    x=f[["region","venue","member","date_id","year","u"]].copy();logs=[]
    for population in ("all","equity"):
        base=tr if population=="all" else tr[tr.region.isin(["GCC","US"])]
        if base.region.nunique()<2:continue
        shuf=fit_models(base,True)
        for reg,local in base.groupby("region"):
            sub=f[f.region==reg]
            if len(local)<100 or local.date_id.nunique()<50 or not len(sub):continue
            rng=np.random.default_rng(291129);nf=len(local)
            dates=base.groupby(["region","date_id"]).r.transform("size");nd=base.groupby("region").date_id.transform("nunique")
            prob=1/(dates*nd);positions=rng.choice(len(base),size=nf,replace=False,p=prob/prob.sum())
            same=base.iloc[positions];sized=fit_models(same,False)
            for name,mod in (("size",sized),("shuffle",shuf)):
                if mod is None:continue
                a=np.sort(np.vstack([h.predict(d.feature_set(sub)) for h in mod]),axis=0).clip(0)
                x.loc[sub.index,population+"_"+name+"_lo"]=a[0];x.loc[sub.index,population+"_"+name+"_hi"]=a[1]
            logs.append(dict(population=population,region=reg,local_train=len(local),matched_pooled_train=len(same),available_pool=len(base)))
    c.save_table(p+"CONTROL_CALLS.parquet",x);c.save_table(p+"CONTROL_TRAIN.csv",pd.DataFrame(logs))
    c.seal(p+"CONTROLS_LOCK.json",[p+"LOCK.json","equity_controls.py",p+"CONTROL_CALLS.parquet",p+"CONTROL_TRAIN.csv"],new_forward_targets_joined=0)

def score(tag):
    p=f"DAILY_{tag}_";c.verify(p+"CONTROLS_LOCK.json");data,_=d.source_roster()
    x=pd.read_parquet(c.ROOT/(p+"CALLS.parquet")).merge(pd.read_parquet(c.ROOT/(p+"CONTROL_CALLS.parquet")),
            on=["region","venue","member","date_id","year","u"],validate="one_to_one")
    x["y"]=d.join_target(x,data)
    rows=[];vec=[];results=[]
    for reg,z in x[(x.year>=2018)&(x.u<=np.datetime64(c.LAST,"D").astype(int))].groupby("region"):
        for venue,sub in [("all",z)]+list(z.groupby("venue")):
            for key in ("all","equity"):
                if key+"_size_lo" not in sub:continue
                cols=["y","local_lo","local_hi",key+"_lo",key+"_hi",key+"_size_lo",key+"_size_hi",key+"_shuffle_lo",key+"_shuffle_hi"]
                g=sub.dropna(subset=cols)
                if not len(g):continue
                metrics={}
                for name in ("local",key,key+"_size",key+"_shuffle","emp"):
                    lo=g[name+"_lo"];hi=g[name+"_hi"];y=g.y
                    sc=hi-lo+10*((lo-y).clip(lower=0)+(y-hi).clip(lower=0));dt=sc.groupby(g.date_id).mean()
                    cal=((lo<=y)&(y<=hi)).groupby(g.date_id).mean()
                    metrics[name]=dt
                    results.append(dict(region=reg,venue=venue,pool=key,model=name,rows=len(g),members=g.member.nunique(),dates=len(dt),score=dt.mean(),
                      coverage=cal.mean(),width=(hi-lo).groupby(g.date_id).mean().mean()))
                for a,b in ((key,"local"),(key+"_size","local"),(key,key+"_shuffle")):
                    rows.append(dict(region=reg,venue=venue,test=a,control=b));vec.append(metrics[b]-metrics[a])
    c.save_table(p+"VENUES.csv",pd.DataFrame(results));c.save_table(p+"SIZE_IDENTITY.csv",c.interval_table(rows,vec,"forward"))
if __name__=="__main__":fit(sys.argv[2]) if sys.argv[1]=="fit" else score(sys.argv[2])
