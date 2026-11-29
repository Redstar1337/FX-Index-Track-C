"""Paired calendar-block screens of the previously issued secondary forecasts."""
import sys
import common as c
import numpy as np
import pandas as pd
from forecast import KEY
from score import proper_delta

def pairs(group):
    if group=="hazard":
        return [(7,"haz_"+k,"direct_"+k,k) for k in ("eq15","eq30","eqmask")]
    if group=="spectrum":
        v=[(12,"pe",b) for b in ("base","neighbor","harmonic","rot")]
        for idx,test,prefix in ((13,"prime","pr"),(14,"z","z")):
            v.extend((idx,test,b) for b in ["base"]+[prefix+str(i) for i in range(19)])
        v.extend((15,"clause",b) for b in ("bits","ordinary_clause","tree_base"))
        v.extend((17,"interaction",b) for b in ("additive","tree_interaction_control"))
    elif group=="levels":v=[(9,"actual",b) for b in ("base","shift")]
    elif group=="fib":v=[(10,"exact",b) for b in ("base","shift")]
    elif group=="ew":v=[(11,"exact",b) for b in ("base","shift")]+[(11,"base","price")]
    else:v=[(20,"paired",b) for b in ("price","latest","swap")]
    return [(*r,"eqmask") for r in v]

def log_delta(rows,series,info,g,p,q,mask):
    ok=np.isfinite(p).all(axis=1)&np.isfinite(q).all(axis=1)&(mask>0)
    if not ok.any():return
    p=p[ok].clip(1e-12,1);q=q[ok].clip(1e-12,1);mask=mask[ok]
    allowed=(mask[:,None]&(1<<np.arange(3)))!=0
    single=allowed.sum(axis=1)==1;lab=allowed.argmax(axis=1);ix=np.arange(len(p))
    delta=np.log(p)-np.log(q)
    v=pd.DataFrame(dict(day=g.date_id.to_numpy()[ok],gain=np.where(single,delta[ix,lab],np.nan),
        a=np.where(single,-np.log(p[ix,lab]),np.nan),b=np.where(single,-np.log(q[ix,lab]),np.nan),
        low=np.where(allowed,delta,np.inf).min(axis=1),high=np.where(allowed,delta,-np.inf).max(axis=1))).groupby("day").mean()
    rows.append(dict(**info,scored_rows=len(p),resolved=int(single.sum()),uncertain=int((~single).sum()),
        test_loss=v.a.mean(),control_loss=v.b.mean(),all_label_lower=v.low.mean(),all_label_upper=v.high.mean()))
    series.append(v.gain)

def run(phase):
    if phase=="forward":c.verify("FORECAST_LOCK.json")
    families={};visits=[]
    for m in c.MARKETS:
        c.verify(f"SECONDARY_{m}.json")
        for fr in c.FRAMES:
            y=pd.read_parquet(c.ROOT/f"{'FORWARD' if phase=='forward' else 'PRIOR'}_{m}_{fr}.parquet",columns=KEY+["eqmask","eq15","eq30"])
            for group in ("hazard","spectrum","levels","fib","ew","visit"):
                if group=="visit" and fr!=5:continue
                a=pd.read_parquet(c.ROOT/f"SCALL_{group}_{m}_{fr}.parquet")
                a=a[c.periods(a,phase)].copy()
                if group=="visit":
                    a["approach"]=a.side;a["side"]=a.tgt_side
                g=a.merge(y,on=KEY,validate="one_to_one")
                assert len(a)==len(g) and g.eqmask.notna().all()
                if group=="visit":
                    for (sd,flag),v in g.groupby(["approach","flag20"]):
                        visits.append(dict(market=m,frame=fr,approach=sd,flag=flag,episodes=len(v),days=v.date_id.nunique(),
                          weeks=pd.to_datetime(v.date_id,unit="D").dt.to_period("W").nunique(),away_first=int((v.eqmask==1).sum()),
                          through_first=int((v.eqmask==2).sum()),neither=int((v.eqmask==4).sum()),ambiguous=int((~v.eqmask.isin([1,2,4])).sum())))
                def probs(k):return g[[f"{k}_{i}" for i in range(3)]].to_numpy(dtype=float)
                for idx,test,b,lab in pairs(group):
                    rows,series=families.setdefault(idx,([],[]));lg=group=="spectrum"
                    info=dict(id=idx,phase=phase,market=m,frame=fr,test=test,control=b,outcome=lab,loss="log" if lg else "Brier3")
                    (log_delta if lg else proper_delta)(rows,series,info,g,probs(test),probs(b),g[lab].to_numpy(int))
        print(phase,m,"secondary marked",flush=True)
    result=pd.concat([c.interval_table(rows,vec,phase) for rows,vec in families.values()],ignore_index=True)
    c.save_table(f"SECONDARY_{phase}_SCORES.csv",result);c.save_table(f"VISITS_{phase}.csv",pd.DataFrame(visits))
    ranks=[]
    for (i,m,fr),g in result[result.id.isin([13,14])].groupby(["id","market","frame"]):
        s=g[g.control!="base"];ranks.append(dict(id=i,market=m,frame=fr,placebos=len(s),better=int((s.gain>0).sum()),
            equal_or_better_null=int((s.gain<=0).sum()),descriptive_rank_tail=(1+(s.gain<=0).sum())/(1+len(s))))
    c.save_table(f"SURROGATES_{phase}.csv",pd.DataFrame(ranks))

if __name__=="__main__":run(sys.argv[1])
