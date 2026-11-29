"""Fixed-side, common-bracket one-bar posting and crossing at every issued EURUSD 5m watch."""
from functools import lru_cache
import sys
import common as c
import numpy as np
import pandas as pd
from score import side_choice
from panel_market import source_paths
DEPTH=c.EV/"fxi-track-a-limit-depth-20261128"/"track-a"
sys.path.insert(0,str(DEPTH))
from depth_quotes import QuoteTape,FIELDS,TICKS
sys.path.insert(0,str(TICKS))
from tick_source import read_hour

class SafeQuotes(QuoteTape):
    def __init__(self):
        tape=c.source.Tape("EURUSD");self.market="EURUSD";self.fx=True
        self.path=source_paths("EURUSD")[0];self.archive_sha256=tape.receipt["archive_sha256"]
        use=tape.valid
        self.clock=(tape.index.to_numpy()[use]//60000)
        self.candles=np.rint(tape.data.loc[use,list(FIELDS)].to_numpy()*1e6).astype("int64")
        self.opens=tape.x["open_ms"][use];self.conflicts=tape.x["same_ms_price_conflict"][use]
        self.hour_receipts={};self.read_hour=read_hour;self.hour=lru_cache(maxsize=128)(self._hour)
        self.at=lru_cache(maxsize=8192)(self._at);self.safe=tape.receipt

def roster(phase):
    days=c.days("EURUSD")
    days=days[c.periods(days,phase)&days.admitted].set_index("date_id")
    a=pd.read_parquet(c.ROOT/"CALLS_EURUSD_5.parquet")
    a=a[a.date_id.isin(days.index)].sort_values(["date_id","t","side"],ascending=[True,True,False])
    out=a[a.side.eq(np.repeat(side_choice(a.full_net),2))].copy()
    return out,days

def evaluate(row,day,tape):
    sign=int(row.side);at=int(day.open_minute+row.t);end=min(at+60,int(day.flatten_minute))
    pos=np.searchsorted(tape.clock,at-1)
    assert pos<len(tape.clock) and tape.clock[pos]==at-1
    b,a=tape.candles[pos,[3,7]]
    ref=(b+a)/2;origin=sign*(a if sign==1 else b);limit=sign*(b if sign==1 else a)
    width=np.log1p(.20*day.adr*1e6/ref)
    up=origin*np.exp(sign*width);dn=origin*np.exp(-sign*width)
    inside=lambda x:dn<x<up
    # States are waiting for a limit (P), holding (H) or exiting at next opening (X).
    outcomes={"cross":set(),"post":set()};missing={"cross":False,"post":False};uses=set()
    def finish(k,ep,price,fill=True):
        cost=.00005*(abs(ep)+abs(price))
        v=(price-ep-cost)*1e4/ref if fill else 0.
        outcomes[k].add((round(v,11),fill))
    states={"cross":{("P",0)},"post":{("P",0)}}
    for m in range(at,end+1):
        if not any(states.values()):break
        q=tape.at(m,sign)
        if q is None:
            for k,z in states.items():
                if z:missing[k]=True
            break
        loc=np.searchsorted(tape.clock,m)
        cb=tape.candles[loc];low=int(cb[2] if sign==1 else -cb[5]);high=int(cb[1] if sign==1 else -cb[6])
        eop=q.entry_open;op=q.exit_open;emin=q.entry_possible
        uses.add((m,q.source))
        if m==at:
            if low<=dn or high>=up:
                for k in states:finish(k,0,0,False);states[k]=set()
            continue
        for k,z in states.items():
            nxt=set()
            for tag,ep in z:
                if tag=="X" or (tag=="H" and (m==end or not inside(op))):
                    finish(k,ep,op);continue
                if tag=="H":
                    nxt.add(("X" if low<=dn or high>=up else "H",ep));continue
                if (k=="post" and m>=at+6) or m==end or not inside(op):
                    finish(k,0,0,False);continue
                if k=="cross" or eop<limit:
                    val=eop
                    nxt.add(("X" if low<=dn or high>=up else "H",val));continue
                if q.ticks is not None:
                    ts,entries,marks=q.ticks
                    events=set();live=True
                    # All exact touches can fill or leave a resting order. Record distinct outcomes only.
                    hit=(marks<=dn)|(marks>=up)
                    idx=np.flatnonzero(hit);first=idx[0] if len(idx) else len(ts)
                    touch=np.flatnonzero(entries[:first+1]<=limit)
                    for j in touch:
                        if j==first:break
                        events.add(("X" if hit[j:].any() else "H",limit))
                        if entries[j]<limit:live=False;break
                    nxt.update(events)
                    if live:
                        if first<len(ts):finish(k,0,0,False)
                        else:nxt.add(("P",0))
                else:
                    breach=low<=dn or high>=up
                    if emin<=limit:
                        # Unknown order of intraminute extrema. If already filled, contact can be before or after it.
                        nxt.add(("H",limit))
                        if breach:nxt.add(("X",limit))
                    if breach:finish(k,0,0,False)
                    elif emin>=limit:nxt.add(("P",0))
            states[k]=nxt
    def detail(k):
        vals=outcomes[k];fs={v[1] for v in vals};vs=[v[0] for v in vals];miss=missing[k]
        return {k+"_lo":np.nan if miss or not vs else min(vs),k+"_hi":np.nan if miss or not vs else max(vs),
            k+"_fill_min":0 if miss or not fs else int(min(fs)),k+"_fill_max":1 if miss or not fs else int(max(fs)),k+"_unpriced":int(miss or not vs)}
    return dict(date_id=row.date_id,t=row.t,side=sign,year=row.year,spread_over_risk=(a-b)/(up-origin),ref_micro=ref,
        target_micro=sign*up,stop_micro=sign*dn,limit_micro=sign*limit,decision_utc_minute=at,expiry_utc_minute=end,
        exact_minutes=sum(s=="fx_exact_paired_ticks" for _,s in uses),supported_minutes=len(uses),**detail("cross"),**detail("post"))

def run(phase):
    if phase=="forward":c.verify("FORECAST_LOCK.json")
    a,days=roster(phase);tape=SafeQuotes()
    data=pd.DataFrame([evaluate(row,days.loc[row.date_id],tape) for row in a.itertuples()])
    name="ROUTE_"+phase;c.save_table(name+"_WATCHES.csv",data)
    old=c.load(DEPTH/"TICK_HOURS_EURUSD.json")["hours"];matched=0
    for k,v in tape.hour_receipts.items():
        if str(k) in old and v.get("sha256") and old[str(k)].get("sha256"):
            assert old[str(k)]["sha256"]==v["sha256"];matched+=1
    c.save(c.ROOT/(name+"_HOURS.json"),dict(hours=tape.hour_receipts,previous_overlap=matched,archive=tape.safe))
    data["cash_lo"]=data["cash_hi"]=0.
    routes=["cross","post","cash"]
    def best(z):
        if len(z)<20 or pd.to_datetime(z.date_id,unit="D").dt.to_period("W").nunique()<10 or z[[k+"_lo" for k in routes]].isna().any().any():return None
        return max(routes,key=lambda k:z[k+"_lo"].mean())
    if phase=="gate":
        mid=float(data.spread_over_risk.median());fixed=best(data)
        rule=[best(data[data.spread_over_risk<=mid]),best(data[data.spread_over_risk>mid])]
        c.save(c.ROOT/"ROUTE_RULE.json",dict(spread_cut=mid,earlier_best=fixed,earlier_bucket_choices=rule,
              mixed_selector_earned=all(x is not None for x in rule)))
    rule=c.load(c.ROOT/"ROUTE_RULE.json")
    if rule["mixed_selector_earned"]:
        sel=np.where(data.spread_over_risk<=rule["spread_cut"],*rule["earlier_bucket_choices"])
        data["selector"]=sel;data["mix"]=sel
        for _,z in data.groupby(["side",pd.cut(data.t,[0,480,960,1440]),data.spread_over_risk<=rule["spread_cut"]],observed=True):
            data.loc[z.index,"mix"]=np.roll(z.selector,1)
        for k in ("selector","mix"):
            for bound in ("lo","hi"):
                data[k+"_"+bound]=[data.at[i,r+"_"+bound] for i,r in zip(data.index,data[k])]
        routes+=["selector","mix"]
    rows=[]
    for k in routes:
        for ctrl in (["cash","cross"] if k=="post" else ["cash","post"] if k=="cross" else [rule["earlier_best"],"mix"] if k=="selector" else []):
            if ctrl is None:continue
            lo=data[k+"_lo"]-data[ctrl+"_hi"];hi=data[k+"_hi"]-data[ctrl+"_lo"]
            rows.append(dict(test=k,control=ctrl,watches=len(data),sessions=data.date_id.nunique(),bounded=int(lo.notna().sum()),
              lower_mean_bps_bounded=lo.mean(),upper_mean_bps_bounded=hi.mean(),unbounded=int(lo.isna().sum()),
              certainly_missed_cross_winners=int(((data.post_fill_max==0)&(data.cross_lo>0)).sum())))
    c.save_table(name+"_CONTRASTS.csv",pd.DataFrame(rows))
    print(phase,"route watches",len(data),"hours",len(tape.hour_receipts),flush=True)

if __name__=="__main__":run(sys.argv[1])
