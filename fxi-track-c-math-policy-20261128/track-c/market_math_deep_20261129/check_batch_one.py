"""Recalculate key first-batch estimands independently from frozen calls and labels."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
KEY=["date_id","t","side"]
def record(i,data):
    p=ROOT/"reviews"/f"{i:02d}_RECOUNT.json";p.parent.mkdir(exist_ok=True)
    b=(json.dumps(data,indent=2,sort_keys=True,default=lambda x:x.item())+"\n").encode()
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open("xb") as f:f.write(b)
    print(i,data)
def close(a,b):
    if not np.isclose(a,b,rtol=2e-5,atol=3e-9):raise ValueError((a,b))
def avg(g,values):return pd.Series(values,index=g.index).groupby(g.date_id).mean().mean()

def one():
    d=ROOT/"01_setup_free";scores=pd.read_csv(d/"MATCHED_CONTRASTS.csv")
    stats=pd.read_csv(d/"HELD_BOOKS.csv");out=[]
    for market in ("USTech","EURUSD"):
        for fr in (5,15):
            a=pd.read_parquet(d/f"FORWARD_HELD_POSITIONS_{market}_{fr}.parquet").query("cohort=='best_side'")
            book=stats[(stats.phase=="forward")&(stats.market==market)&(stats.frame==fr)&(stats.year.astype(str)=="all")&(stats.cohort=="best_side")]
            assert a.position_id.is_unique
            for arm in ("full","fixed"):
                b=book[book.arm==arm].iloc[0]
                close(a[arm+"_net"].sum()/b.sessions,b.known_net_bps_per_session)
                assert len(a)==b.attempted_entries and a[arm+"_net"].count()==b.priced_exits
            v=scores[(scores.phase=="forward")&(scores.market==market)&(scores.frame==fr)&(scores.family=="held_bps_per_session")&(scores.test=="full")&(scores.base=="fixed")].iloc[0]
            diff=(a.full_net-a.fixed_net).sum()/v.scheduled_sessions
            close(diff,v.known_paired_bps_per_all_sessions)
            out.append(dict(market=market,frame=fr,booked=len(a),scheduled=int(v.scheduled_sessions),known_paired_bps_all_dates=float(diff),estimate_on_identified_dates=float(v.gain),unknown_path_differences=int(v.unresolved_differing_paths)))
    record(1,out)

def four():
    d=ROOT/"04_remaining_adr";fn=d/"ISSUED_USTech_5.parquet";cols=[f"clean_{name}_{k}" for name in ("adr10","ordinary") for k in (1,2,3)]
    a=pd.read_parquet(fn,columns=KEY+["common","year"]+cols)
    a=a[(a.year>=2018)&a.common]
    b=pd.read_parquet(d/"OUTCOMES_forward_USTech_5.parquet",columns=KEY+["clean_lo","clean_hi"])
    g=a.merge(b,on=KEY,validate="one_to_one")
    assert len(g)==len(a)
    cut=np.array([.2,.25,.3])-1e-10
    low=(g.clean_lo.to_numpy()[:,None]>=cut).sum(axis=1);high=(g.clean_hi.to_numpy()[:,None]>=cut).sum(axis=1)
    assert (low<=high).all()
    vals=[]
    for category in range(4):
        true=(np.arange(3)<category).astype(float)
        plus=g[cols[:3]].to_numpy(dtype=float);base=g[cols[3:]].to_numpy(dtype=float)
        vals.append(np.mean((base-true)**2-(plus-true)**2,axis=1))
    m=np.stack(vals,axis=1);index=np.arange(len(g))
    resolved=np.where(low==high,m[index,low],np.nan);possible=(np.arange(4)>=low[:,None])&(np.arange(4)<=high[:,None])
    worst=np.where(possible,m,np.inf).min(axis=1)
    s=pd.read_csv(d/"PRIMARY_INTERVALS.csv").query("market=='USTech' and frame==5 and head=='clean' and challenger=='adr10' and benchmark=='ordinary'").iloc[0]
    exact=avg(g,resolved);bound=avg(g,worst);close(exact,s.resolved_gain);close(bound,s.worst_gain)
    record(4,dict(sided_rows=len(g),days=g.date_id.nunique(),exact_category_rows=int((low==high).sum()),resolved_gain=exact,worst_gain=bound,worst_lower=float(s.worst_low)))

def two():
    d=ROOT/"02_memory";suffix="USTech_15m_59.parquet";cols=["day","decision","mark_minute","boost_signed_size","boost_unsigned_size","linear_signed_size","linear_unsigned_size"]
    a=pd.read_parquet(d/("CALLS_"+suffix),columns=cols)
    b=pd.read_parquet(d/("LABELS_"+suffix),columns=["day","decision","mark_minute","abs_bps"])
    g=a.merge(b,on=["day","decision","mark_minute"],validate="one_to_one")
    assert len(g)==len(a)==len(b)
    s=pd.read_csv(d/"PAIRED.csv").query("period=='all' and market=='USTech' and frame=='15m' and horizon=='59' and test=='signed' and control=='unsigned' and endpoint=='size'")
    out=[]
    for name in ("boost","linear"):
        p=g[name+"_signed_size"];q=g[name+"_unsigned_size"];y=g.abs_bps;effect=(q-y).abs()-(p-y).abs()
        gain=effect.groupby(g.day).mean().mean();pub=s[s.family==name].iloc[0];close(gain,pub.gain)
        out.append(dict(model=name,scheduled=len(g),settled=int(y.notna().sum()),signed_gain=gain,low=float(pub.low95),high=float(pub.high95)))
    record(2,out)

def seven():
    d=ROOT/"07_hazard";a=pd.read_parquet(d/"CALLS_USTech.parquet")
    deadlines=[5,10,15,20,30,45,60];maskcols=[f"mask_{x}" for x in deadlines]
    a=a[a.issued];b=pd.read_parquet(d/"LABELS_USTech.parquet",columns=KEY+maskcols);g=a.merge(b,on=KEY,validate="one_to_one")
    s=pd.read_csv(d/"PAIRED_TIMING.csv",dtype={"target":str}).query("market=='USTech' and target=='15' and challenger=='hazard_price' and control=='direct_price'")
    out=[]
    for offset,z in g.groupby("offset"):
        missing=int((z.mask_15==0).sum());z=z[z.mask_15>0]
        p=z[[f"hazard_price_15_{k}" for k in range(3)]].to_numpy(dtype=float)
        q=z[[f"direct_price_15_{k}" for k in range(3)]].to_numpy(dtype=float)
        allmask=z[maskcols].to_numpy(int)
        curves=[np.where(np.arange(7)>=first,cause,2) for cause in (0,1) for first in range(7)]+[np.full(7,2)]
        allowed=np.zeros((len(z),3),bool)
        for curve in curves:
            viable=((allmask & (1<<curve))!=0).all(axis=1)
            allowed[:,curve[deadlines.index(15)]] |= viable
        gains=np.stack([np.sum((q-np.eye(3)[i])**2-(p-np.eye(3)[i])**2,axis=1) for i in range(3)],axis=1)
        good=allowed.sum(axis=1)==1
        eff=np.where(good,gains[np.arange(len(z)),allowed.argmax(axis=1)],np.nan)
        adverse=np.where(allowed,gains,np.inf).min(axis=1);assert np.isfinite(adverse).all()
        x=avg(z,eff);y=avg(z,adverse);close(x,s[(s.offset==offset)&(s.scenario=="resolved")].iloc[0].gain);close(y,s[(s.offset==offset)&(s.scenario=="adverse")].iloc[0].gain)
        out.append(dict(offset=int(offset),paid_sided_rows=len(z),unpriced_entry_sides=missing,unique_outcomes=int(good.sum()),resolved_gain=x,worst_gain=y))
    record(7,out)

def sixteen():
    d=ROOT/"16_transfer";a=pd.read_parquet(d/"CALLS_USTech_15.parquet",columns=["t","u","date_id","common_clock_scheduled","abs10__native","abs10__clock_native_same_t"])
    b=pd.read_parquet(d/"FORWARD_LABELS_USTech_1.parquet",columns=["t","u","abs10"])
    g=a[a.common_clock_scheduled].merge(b,on=["t","u"],validate="one_to_one")
    g=g.dropna(subset=["abs10__native","abs10__clock_native_same_t"])
    p=g.abs10__clock_native_same_t;q=g.abs10__native
    obs=np.where(g.abs10.isin([0,1]),(q-g.abs10)**2-(p-g.abs10)**2,np.nan)
    df0=q*q-p*p;df1=(1-q)**2-(1-p)**2;worst=np.where(np.isfinite(obs),obs,np.minimum(df0,df1))
    sums=pd.read_csv(d/"PAIRED_BRIER.csv").query("market=='USTech' and frame_min==15 and phase=='forward' and scope=='clock_common' and head=='abs10' and test=='clock_native_same_t' and control=='native'")
    h=avg(g,obs);lo=avg(g,worst);close(h,sums[sums.assignment=="resolved"].iloc[0].gain);close(lo,sums[sums.assignment=="lower_assignment"].iloc[0].gain)
    record(16,dict(paired=len(g),missing=int((~np.isfinite(obs)).sum()),distinct_times=g.t.nunique(),days=g.date_id.nunique(),resolved_gain=h,adverse_gain=lo))
if __name__=="__main__":
    arms={"1":one,"2":two,"4":four,"7":seven,"16":sixteen}
    for n in sys.argv[1:]:arms[n]()
