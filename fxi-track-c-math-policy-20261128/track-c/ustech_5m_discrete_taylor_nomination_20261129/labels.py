"""Settle the registered 25 bp touch by exact rational barrier comparisons."""
from common import *
from source import Snapshot,midnight,roster,same_sources
from datetime import date
import sys
import numpy as np
import pandas as pd


def exact_marks(core,offsets):
    # Prices in twice-mid thousandths. A 0.25% move is exactly 1/400.
    valid=core[:,4]>core[:,0]
    ints=np.rint(np.nan_to_num(core[:,:8],nan=0.)*1000).astype(np.int64)
    bo,bh,bl,bc,ao,ah,al,ac=ints.T
    op=bo+ao; cl=bc+ac
    k_lo=np.minimum.reduce([bh+al,bl+ah,op,cl,2*al])
    k_hi=np.maximum.reduce([bh+al,bl+ah,op,cl,2*bh])
    p_lo=bl+al; p_hi=bh+ah
    entry=offsets+1;end=offsets+31
    inside=entry[:,None]+np.arange(30)[None,:]
    threshold_lo=399*op[entry];threshold_hi=401*op[entry]
    final=valid[end]&((400*op[end]<=threshold_lo)|(400*op[end]>=threshold_hi))
    sure_inside=valid[inside]&((400*k_lo[inside]<=threshold_lo[:,None])|(400*k_hi[inside]>=threshold_hi[:,None]))
    maybe_inside=valid[inside]&((400*p_lo[inside]<=threshold_lo[:,None])|(400*p_hi[inside]>=threshold_hi[:,None]))
    lower=valid[entry] & (final|sure_inside.any(axis=1))
    upper=(~valid[entry])|(~valid[end])|(~valid[inside]).any(axis=1)|final|maybe_inside.any(axis=1)|lower
    return lower.astype(np.int8),upper.astype(np.int8),np.where(valid[entry],op[entry]/2000.,np.nan),np.where(valid[end],op[end]/2000.,np.nan)


def fixtures():
    simple=np.tile([99.99,99.99,99.99,99.99,100.01,100.01,100.01,100.01,10.],(40,1))
    def test(core,truth):
        a,b,*_=exact_marks(core,np.array([5]))
        assert (int(a[0]),int(b[0]))==truth,((a,b),truth)
    test(simple,(0,0))
    x=simple.copy();x[30,:8]+=.25;test(x,(1,1)) # equality and reversal before the endpoint
    x=simple.copy();x[36,:8]+=.25;test(x,(1,1)) # exact endpoint opening
    x=simple.copy();x[36,1]=111.;x[36,5]=112.;test(x,(0,0)) # post-endpoint intraminute data
    x=simple.copy();x[11]=np.nan;test(x,(0,1))
    x[27,:8]-=.26;test(x,(1,1))
    x[6]=np.nan;test(x,(0,1))
    x=simple.copy();x[15,1]=100.20;x[15,5]=100.40;test(x,(0,1)) # asynchronous highs
    return 8


def settle(phase):
    verify("METHOD_LOCK.json");verify("PREFIX_LOCK.json")
    if phase=="train":
        years=range(2013,2017);dependency="METHOD_LOCK.json"
    elif phase=="forward":
        years=range(2018,2022);dependency="FORECAST_LOCK.json";verify(dependency)
    else:
        raise ValueError(phase)
    snap=Snapshot();g=roster();out=[]
    for r in g[g.year.isin(years)].itertuples(index=False):
        d=date.fromisoformat(r.session);i=r.ny_start-midnight(d)
        core=snap.day(d)[i:i+390];off=np.arange(5,356,5)
        lo,hi,a,b=exact_marks(core,off)
        out.append(pd.DataFrame({"date":r.session,"date_id":r.date_id,"year":r.year,"t":r.ny_start+off,"ylo":lo,"yhi":hi,"mid_entry":a,"mid_exit":b}))
    f=pd.concat(out,ignore_index=True);assert not f.t.duplicated().any() and (f.ylo<=f.yhi).all()
    assert same_sources(snap.inputs);pin(RAW/"SNAPSHOT.json",SNAP)
    name=f"{phase.upper()}_LABELS.parquet";pqout(name,f)
    seal(phase.upper()+"_LABEL_LOCK.json",["labels.py",name,"PREFIX_LOCK.json",dependency],
         dates=[f.date.min(),f.date.max()],resolved=int(f.ylo.eq(f.yhi).sum()),scheduled=len(f),
         raw_date_sources_match=True,integer_threshold_divisor=400,constructed_cases=fixtures())
    print(phase,len(f),"resolved",int(f.ylo.eq(f.yhi).sum()),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["fixture"]:
        print("Path tests",fixtures())
    else:
        settle(sys.argv[1])
