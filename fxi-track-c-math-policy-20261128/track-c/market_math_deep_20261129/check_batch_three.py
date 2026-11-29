"""Coordinator scoring of ordinary levels, exact ratios, native EW, and numerical time features."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
KEY=["date_id","t","side"]
def same(x,y):
    if not np.isclose(x,y,atol=8e-8,rtol=4e-5):raise ValueError((x,y))
def save(i,rows):
    fn=ROOT/"reviews"/f"{i:02d}_RECOUNT.json"
    raw=(json.dumps(rows,sort_keys=True,indent=2,default=lambda x:x.item())+"\n").encode()
    if fn.exists():assert fn.read_bytes()==raw
    else:
        with fn.open("xb") as f:f.write(raw)
    print(i,rows)
def brier(z,colnames_a,colnames_b,maskfield):
    p=z[colnames_a].to_numpy(dtype=float);q=z[colnames_b].to_numpy(dtype=float)
    mask=z[maskfield].fillna(0).to_numpy(int);opt=(mask[:,None]&(1<<np.arange(3)))!=0
    issued=np.isfinite(p).all(axis=1)&np.isfinite(q).all(axis=1)&(mask>0)
    single=issued & (opt.sum(axis=1)==1)
    delta=np.stack([((q-np.eye(3)[i])**2-(p-np.eye(3)[i])**2).sum(axis=1) for i in range(3)],axis=1)
    y=opt.argmax(axis=1)
    v=pd.Series(delta[np.arange(len(z))[single],y[single]],index=z.date_id.to_numpy()[single])
    lower=np.where(opt[issued],delta[issued],np.inf).min(axis=1)
    return dict(known=int(single.sum()),issued=int(issued.sum()),gain=v.groupby(level=0).mean().mean(),worst=pd.Series(lower,index=z.date_id.to_numpy()[issued]).groupby(level=0).mean().mean())
def nine():
    d=ROOT/"09_levels";a=pd.read_parquet(d/"CALLS_USTech_5.parquet").query("year>=2018")
    y=pd.read_parquet(d/"OUTCOMES_USTech_5.parquet",columns=KEY+["eqmask","entry"]);z=a.merge(y,on=KEY,validate="many_to_one");z=z[z.entry.notna()]
    sc=pd.read_csv(d/"MATCHED_CONTRASTS.csv").query("market=='USTech' and frame==5 and phase=='forward'")
    out=[]
    for test,base,group,sub in (("named","continuous","all_visits",z),("matched","shifted","both_touched_same_rearm",z[z.strict_match])):
        cols=lambda x:[x+"_p"+str(i) for i in range(3)]
        row=brier(sub,cols(test),cols(base),"eqmask")
        pub=sc[(sc.test==test)&(sc.base==base)&(sc.population==group)]
        same(row["gain"],pub[pub.statistic=="resolved_brier"].iloc[0].gain);same(row["worst"],pub[pub.statistic=="pessimistic_brier"].iloc[0].gain)
        out.append(dict(test=test,base=base,population=group,**row))
    save(9,out)
def ten():
    d=ROOT/"10_fibonacci";a=pd.read_parquet(d/"CALLS_USTech_15.parquet");a=a[a.first_visit&a.year.ge(2018)]
    y=pd.read_parquet(ROOT.parent/"market_math_wave1_20261129"/"FORWARD_USTech_15.parquet",columns=KEY+["eqmask"])
    z=a.merge(y,on=KEY,validate="one_to_one");sc=pd.read_csv(d/"PRIMARY_INTERVALS.csv")
    sc=sc.query("market=='USTech' and frame==15 and cohort=='visits' and model=='hgb' and horizon==60")
    rr=[]
    for test,base in (("continuous","price"),("exact","continuous"),("exact","shift_plus")):
        cols=lambda x:[f"hgb_60_{x}_{i}" for i in range(3)]
        row=brier(z,cols(test),cols(base),"eqmask")
        v=sc[(sc.challenger==test)&(sc.benchmark==base)].iloc[0]
        same(row["gain"],v.exact_gain);same(row["worst"],v.worst_gain)
        rr.append(dict(test=test,base=base,**row))
    save(10,rr)
def eleven():
    d=ROOT/"11_native_ew";a=pd.read_parquet(d/"CALLS.parquet").query("phase=='forward' and window=='primary'")
    y=pd.read_parquet(d/"LABELS.parquet",columns=["key","side","mask"]);g=a.merge(y,on=["key","side"],validate="one_to_one")
    sc=pd.read_csv(d/"PAIRED.csv").query("market=='ALL' and frame==0 and method=='logistic'")
    rr=[]
    for test,base,band,z in (("all_state","anchor","all_states",g),("native","ordinary","prior_active_c",g[g.native_guides>0]),("native","shifted","prior_active_c",g[g.native_guides>0])):
        cols=lambda n:[f"logistic_{n}_{c}" for c in range(3)]
        row=brier(z,cols(test),cols(base),"mask");v=sc[(sc.test==test)&(sc.control==base)&(sc.band==band)]
        same(row["gain"],v[v.label_treatment=="resolved"].iloc[0].gain);same(row["worst"],v[v.label_treatment=="adverse"].iloc[0].gain)
        rr.append(dict(test=test,base=base,band=band,**row))
    save(11,rr)
def thirteen():
    d=ROOT/"13_primes";key=["market","date_id","origin","age"]
    a=pd.read_parquet(d/"CALLS_USTech.parquet",columns=key+["part","ordinary_p","prime_p"])
    y=pd.read_parquet(d/"FORWARD_PATHS.parquet",columns=key+["hit"]);g=a[a.part=="forward"].merge(y,on=key,validate="one_to_one")
    pubs=pd.read_csv(d/"PAIRED_LOG_LOSS.csv").query("market=='USTech' and phase=='forward' and test=='prime' and control=='ordinary' and assignment=='resolved'")
    rec=[]
    for origin,t in g.groupby("origin"):
        z=t[t.hit.isin([0,1])];p=z.prime_p.to_numpy(float).clip(1e-9,1-1e-9);q=z.ordinary_p.to_numpy(float).clip(1e-9,1-1e-9)
        v=np.log(np.where(z.hit.eq(1),p,1-p)/np.where(z.hit.eq(1),q,1-q));day=pd.Series(v,index=z.date_id).groupby(level=0).mean()
        pub=pubs[pubs.origin==origin].iloc[0];same(day.mean(),pub.gain);same(v.mean(),pub.interval_gain)
        rec.append(dict(origin=origin,known_intervals=len(z),dates=len(day),equal_day_gain=day.mean(),interval_gain=v.mean(),low=pub.low,high=pub.high))
    save(13,rec)
def twelve():
    d=ROOT/"12_periods";sc=pd.read_csv(d/"PAIRED.csv");rr=[]
    for branch in ("session","session_var"):
        s=f"USTech_5_{branch}.parquet";key=["day","decision","maturity"]
        methods=[("period_named","ordinary")]+([("boost_named","boost_ordinary")] if branch=="session" else [])
        fields=[name for pair in methods for name in pair]
        a=pd.read_parquet(d/("CALLS_"+s),columns=key+fields+["period_shifted_equivalent"])
        y=pd.read_parquet(d/("LABELS_"+s),columns=key+["truth"]);g=a.merge(y,on=key,validate="one_to_one")
        assert np.allclose(g.period_named,g.period_shifted_equivalent,atol=1e-7,equal_nan=True)
        for test,base in methods:
            z=g[g.truth.isin([0,1])].dropna(subset=[test,base]);pr=z[test].to_numpy(float).clip(1e-9,1-1e-9);q=z[base].to_numpy(float).clip(1e-9,1-1e-9)
            eff=np.log(np.where(z.truth==1,pr,1-pr)/np.where(z.truth==1,q,1-q));score=pd.Series(eff,index=z.day).groupby(level=0).mean().mean()
            v=sc[(sc.market=="USTech")&(sc.frame.astype(str)=="5")&(sc.branch==branch)&(sc.population=="local")&(sc.year=="all")&(sc.test==test)&(sc.control==base)].iloc[0];same(score,v.gain)
            rr.append(dict(branch=branch,test=test,control=base,known=len(z),gain=score,low=v.lo95,high=v.hi95))
    save(12,rr)
if __name__=="__main__":
    jobs={"9":nine,"10":ten,"11":eleven,"12":twelve,"13":thirteen}
    for i in sys.argv[1:]:jobs[i]()
