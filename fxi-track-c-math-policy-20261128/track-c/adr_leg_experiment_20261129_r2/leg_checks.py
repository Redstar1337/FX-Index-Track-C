"""Mechanism fixtures and real-data, clip-after-decision prefix verification."""
import hashlib
import numpy as np
import pandas as pd
import leg_sources as s
from leg_paths import route
from leg_watch import watch,wait_plan,WATCH_FIELDS


def quote_line(n=30):
    return np.tile(np.array([100.,100.,100.,100.,100.,100.,100.1]),(n,1))


def run(x,ss=99.,dec=2,sign=1):
    return route(x,sign,dec,ss,2,3,5,5.,.01,.00005,0.,.01)


def fixtures():
    verified=[]
    x=quote_line();x[-1,:6]=103.
    v,h=run(x)
    assert v[0]==1 and v[3]==4 and np.isclose(v[7],103.) and v[10]<v[8]
    expected=1e4*(103.-100.1-.00005*(103.+100.1))/100.1
    np.testing.assert_allclose(v[8],expected)
    verified.append("long exact cash with fees once")
    x=quote_line();x[:,:6]=-100.;x[:,6]=-99.9;x[-1,:6]=-97.
    v,_=run(x,-101.,sign=-1)
    np.testing.assert_allclose(v[8],1e4*(99.9-97.-.00005*(99.9+97.))/99.9)
    verified.append("short mirrored sided cash")
    x=quote_line();x[2,2:4]=98.
    v,_=run(x);assert v[0]==0 and v[3]==6 and v[8]==0
    x=quote_line();x[2,2]=98.
    v,_=run(x);assert v[0]==0 and v[3]==7
    verified.append("latency breach and recovered open, definite and possible")
    x=quote_line();x[2]=np.nan
    v,_=run(x);assert v[0]==3 and np.isnan(v[8])
    x[3,0]=98.
    v,_=run(x);assert v[0]==0 and v[3]==1
    verified.append("unseen delay is unknown unless opening proves cancellation")
    x=quote_line();x[5,2:4]=98.5;x[5,4:6]=102.;x[6,0]=97.
    v,h=run(x);assert v[0]==1 and v[3]==3 and v[7]==97. and v[11]<-1
    assert h[2,0]<0 and v[22]<1.25<=v[23] and v[12]<=v[13]<0
    verified.append("same-minute target/stop unknown; next-opening gap charged")
    x=quote_line();x[4,4:6]=102.;x[6]=np.nan
    v,h=run(x);assert v[0]==2 and v[22]>=1.25 and np.isinf(v[23]) and h[2,0]==4
    verified.append("certified touch survives a later missing minute")
    x=quote_line();x[-1,4:6]=111.
    v,h=run(x);assert v[22]<.01 and v[23]<.01 and (h[:,0]<0).all()
    verified.append("last opening excludes subsequent last-minute extrema")
    v,_=run(x,dec=-1);v2,_=run(x,dec=-2)
    assert v[0]==0 and v[8]==0 and v2[0]==4 and np.isnan(v2[8])
    verified.append("pending expiry and unresolved pending are distinct")
    v,_=route(x,1,29,99.,2,29,5,5.,.01,.00005,0.,.01);assert v[0]==0
    verified.append("entry cannot coincide with session flatten")
    return verified


def prefix_checks(m):
    tape=s.Tape(m)
    days=s.schedule(m)
    inc,_,rate,fee=s.numbers(m)
    n=0;nwait=0
    for fr in s.FRAMES:
        f=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet")
        eligible=f[(f.year>=2014)&(f.year<=2017)]
        for row in eligible.iloc[np.unique(np.linspace(0,len(eligible)-1,10,dtype=int))].itertuples(index=False):
            day=days[days.date_id.eq(row.date_id)].iloc[0]
            a,x=s.market_day(tape,int(day.open_minute),int(day.close_minute))
            b=s.native(a,fr);full,_=watch(b,x,fr,inc,rate,fee)
            k=int(row.t)
            a[k:]=np.nan
            x2=x.copy();x2[:,k:]=np.nan
            truncated,_=watch(s.native(a,fr),x2,fr,inc,rate,fee)
            expected=full[full[:,0]<=k]
            np.testing.assert_allclose(truncated,expected,equal_nan=True)
            w=full[(full[:,0]==k)&(full[:,1]==row.d)][0]
            np.testing.assert_allclose(w,np.array([getattr(row,c) for c in WATCH_FIELDS]),equal_nan=True)
            n+=1
            wt,stop,_,_=wait_plan(b,x,fr,inc,w)
            if wt>0:
                cut=b.copy();cut[wt//fr:]=np.nan
                xx=x.copy();xx[:,wt:]=np.nan
                t2,s2,_,_=wait_plan(cut,xx,fr,inc,w)
                assert (wt,stop)==(t2,s2)
                nwait+=1
    return n,nwait


def traces():
    pieces=[]
    for m,fr in (("EURUSD",5),("USTech",15)):
        f=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet")
        y=pd.read_parquet(s.ROOT/f"PRIOR_{m}_{fr}.parquet")
        y=y[y.year.between(2014,2016)].sort_values("pid")
        cand=y[y.route_id.eq(2)&y.status.eq(1)&y.first_025.ge(0)]
        for name,rows in (("confirmed long",cand[cand.side.eq(1)]),("confirmed short",cand[cand.side.eq(-1)]),
                          ("false break stopped",y[y.route_id.eq(0)&y.status.eq(1)&y.net_r.lt(-.5)&y.mfe_lo.lt(.1*y.adr)]),
                          ("unordered threshold",y[y.status.isin([1,2])&y.mfe_lo.lt(.25*y.adr)&y.mfe_hi.ge(.25*y.adr)&np.isfinite(y.mfe_hi)]),
                          ("missed retest",y[y.route_id.eq(2)&y.status.eq(0)&y.action_decision_i.lt(0)])):
            if rows.empty:continue
            row=rows.iloc[0]
            base=f.set_index("pid").loc[row.pid]
            fields=["decision","open_minute","action_decision_i","touch_bar_i","entry_i","release_i","side","status","reason","entry_px",
                    "stop_px","exit_px","net","net_r","risk_px","adr","mfe_lo","mfe_hi","first_025","free60","free_eod"]
            pieces.append(dict(case=name,market=m,frame=fr,route=s.ROUTES[int(row.route_id)],
                prebreak_low=base.blow,prebreak_high=base.bhigh,**{k:row[k] for k in fields}))
    s.save_csv(s.ROOT/"TRACERS.csv",pd.DataFrame(pieces))
    return len(pieces)


if __name__=="__main__":
    cases=fixtures()
    counts={m:prefix_checks(m) for m in s.MARKETS}
    s.save(s.ROOT/"ENGINEERING_CHECKS.json",dict(status="PASS",constructed_cases=cases,raw_prefix_checks=counts,
        worked_earlier_traces=traces(),forward_outcomes_joined=0))
    print("PASS",len(cases),counts,flush=True)
