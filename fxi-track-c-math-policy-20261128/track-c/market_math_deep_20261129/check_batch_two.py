"""Coordinator recounts for the five range, probability, release and swing studies."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
def agree(got,want,atol=5e-8):
    if not np.isclose(got,want,atol=atol,rtol=3e-5):raise ValueError((got,want))
def record(i,obj):
    file=ROOT/"reviews"/f"{i:02d}_RECOUNT.json"
    data=(json.dumps(obj,indent=2,sort_keys=True,default=lambda x:x.item())+"\n").encode()
    if file.exists():assert file.read_bytes()==data
    else:
        with file.open("xb") as f:f.write(data)
    print(i,obj)
def ranges():
    d=ROOT/"03_range";arm="USTech_1D_daily.parquet";keys=["decision","maturity","day"]
    a=pd.read_parquet(d/("CALL_"+arm),columns=keys+["har_p10","har_p90","ewma_p10","ewma_p90","trailing_p10","trailing_p90"])
    b=pd.read_parquet(d/("LABEL_"+arm),columns=keys+["y"])
    g=a.merge(b,on=keys,validate="one_to_one")
    summ=pd.read_csv(d/"PAIRED.csv").query("market=='USTech' and frame=='1D' and test=='har' and population=='available' and period=='all'")
    def loss(t):
        y=g.y.to_numpy();l=g[t+"_p10"].to_numpy();h=g[t+"_p90"].to_numpy()
        return np.where(np.isfinite(y),h-l+10*(np.maximum(l-y,0)+np.maximum(y-h,0)),np.nan)
    out=[]
    for ref in ("trailing","ewma"):
        v=pd.Series(loss(ref)-loss("har"),index=g.day).groupby(level=0).mean().dropna()
        s=summ[summ.control==ref].iloc[0];agree(v.mean(),s.gain)
        out.append(dict(control=ref,known_dates=len(v),gain_bps_interval_score=v.mean(),low=s.low95,high=s.high95))
    record(3,out)
def events():
    d=ROOT/"08_events";g=pd.read_parquet(d/"DATED_ASSESSMENT.parquet",columns=[
        "roster","phase","market","geometry","date_type","event_date","expansion","expansion__price__1","expansion__calendar__1"])
    g=g.query("roster=='calendar' and phase=='forward' and geometry=='pre_05'").copy()
    g["d"]=(g.expansion-g.expansion__price__1)**2-(g.expansion-g.expansion__calendar__1)**2
    sums=pd.read_csv(d/"COMPARISONS.csv").query("phase=='forward' and family=='primary_calendar' and geometry=='pre_05' and assignment=='resolved'")
    out=[]
    for market,z in g.groupby("market"):
        p=z.pivot(index="event_date",columns="date_type",values="d").dropna()
        y=z.pivot(index="event_date",columns="date_type",values="expansion").loc[p.index]
        mean=p.mean(axis=1).mean();s=sums[sums.market==market].iloc[0]
        agree(mean,s.point)
        out.append(dict(market=market,physical_pairs=len(p),gain=mean,event_expanded=int(y.event.sum()),control_expanded=int(y.ordinary.sum()),low=s.low,high=s.high))
    record(8,out)
def physical():
    d=ROOT/"06_physical_probability";keys=["date_id","t","side","geometry","deadline"]
    summ=pd.read_csv(d/"PAIRED_PHYSICAL.csv");out=[]
    for m in ("EURUSD","GBPUSD","USA500","USTech"):
        filters=[("geometry","==",3),("deadline","==",60)]
        alg="residual_geometry";ref="direct_geometry"
        pc=[f"{k}_{j}" for k in (alg,ref) for j in range(3)]
        a=pd.read_parquet(d/f"CALLS_{m}.parquet",filters=filters+[("year",">=",2018)],columns=keys+pc)
        b=pd.read_parquet(d/f"LABELS_{m}.parquet",filters=filters,columns=keys+["mask"])
        f=a.merge(b,on=keys,validate="one_to_one").dropna(subset=pc).query("mask>0")
        p=f[pc[:3]].to_numpy(dtype=float);q=f[pc[3:]].to_numpy(dtype=float)
        allowed=(f["mask"].to_numpy(int)[:,None] & (1<<np.arange(3)))!=0
        delta=(q*q-p*p).sum(axis=1)[:,None]+2*(p-q)
        lo=np.where(allowed,delta,np.inf).min(axis=1)
        worst=pd.Series(lo,index=f.date_id).groupby(level=0).mean().mean()
        s=summ[(summ.basis==m)&(summ.geometry=="tight")&(summ.deadline==60)&(summ.test==alg)&(summ.control==ref)&(summ.treatment=="adverse")].iloc[0]
        agree(worst,s.gain)
        out.append(dict(market=m,paid_sides=len(f),dates=f.date_id.nunique(),adverse_gain=worst,simultaneous_lower=s.low,simultaneous_upper=s.high))
    record(6,out)
def swing():
    d=ROOT/"18_swing";g=pd.read_parquet(d/"CARRY_POSITIONS.parquet");g=g[(g.phase=="forward")&(g.clock==60)&(g.horizon==3)&g.attempted]
    scores=pd.read_csv(d/"CARRY_SCORE.csv");scores=scores[(scores.phase=="forward")&(scores.clock==60)&(scores.horizon==3)&(scores.year=="all")&(scores.arm=="hold")]
    out=[]
    for market,z in g.groupby("market"):
        valid=z[z.status=="priced"];inc=valid.hold_known_bps-valid.flat_known_bps
        np.testing.assert_allclose(inc,valid.signed_mid_gap_bps+valid.avoided_spread_and_fee_bps,atol=1e-9)
        threshold=inc.sum()/valid.elapsed_calendar_nights.sum();s=scores[scores.market==market].iloc[0]
        agree(threshold,s.break_even_omitted_net_cost_bps_per_night)
        out.append(dict(market=market,attempts=len(z),resolved=len(valid),nights=valid.elapsed_calendar_nights.sum(),
          observed_increment_bps=inc.sum(),breakeven_unobserved_bps_per_night=threshold))
    record(18,out)
def weekly():
    d=ROOT/"05_weekly";k=["series","week","checkpoint","horizon"]
    a=pd.read_parquet(d/"CALLS.parquet");b=pd.read_parquet(d/"OUTCOMES_forward.parquet");g=a.merge(b,on=k,validate="one_to_one")
    g=g[(g.series=="EURUSD")&(g.checkpoint=="S3_1h")&(g.horizon=="W")&g.matched&g.available&(g.state=="complete")]
    s=pd.read_csv(d/"PRIMARY_INTERVALS.csv").query("series=='EURUSD' and checkpoint=='S3_1h' and horizon=='W' and challenger=='awr14'")
    rec=[]
    for cmp in ("ordinary","awr10"):
        v=g.dropna(subset=["awr14_q80",cmp+"_q80","y_lo"]);assert v.week.is_unique
        q1=v.awr14_q80;q0=v[cmp+"_q80"];y=v.y_lo
        pin=lambda pred:np.maximum(.8*(y-pred),-.2*(y-pred))
        diff=(pin(q0)-pin(q1)).mean();p=s[s.baseline==cmp].iloc[0]
        agree(diff,p.exact_gain)
        rec.append(dict(comparator=cmp,weeks=len(v),paired_pinball_gain=diff,low=p.exact_low,high=p.exact_high))
    record(5,rec)
if __name__=="__main__":
    funcs={"3":ranges,"5":weekly,"6":physical,"8":events,"18":swing}
    for arg in sys.argv[1:]:funcs[arg]()
