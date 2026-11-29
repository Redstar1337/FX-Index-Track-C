"""Independently replay the delayed-order calendar and quantify the price of waiting."""
import sys
import common as c
import numpy as np
import pandas as pd
from audit_forward import scalar_side


def main(m,phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    data=pd.read_parquet(c.ROOT/f"DELAY_{phase}_{m}.parquet")
    ds=c.roster(m,phase).set_index("date_id")
    _,_,rate,fee=c.old.numbers(m)
    tape=c.old.Tape(m)
    for date,g in data.groupby("date_id"):
        day=ds.loc[date]
        raw,_=c.old.market_day(tape,int(day.open_minute),int(day.close_minute))
        for r in g.itertuples():
            sign=int(r.side);s=sign*r.original_stop;x=scalar_side(m,raw,0 if sign==1 else 1)
            t=int(r.t);entry=t+int(r.frame)+1;flat=len(x)-1
            state=0;why=None;end=None;net=0.
            if entry>=flat:why=8
            else:
                delay=x[t:entry]
                if np.any(delay[:,3]<=s):why=6
                elif np.any(delay[:,2]<=s):why=7
                elif x[entry,0]<=s:why=1
                elif not np.isfinite(delay[:,0]).all() or not np.isfinite(x[entry,0]):
                    state=3;net=np.nan;why=5
                else:
                    state=2;net=np.nan;why=5
                    for j in range(entry,flat+1):
                        if not np.isfinite(x[j,0]):break
                        if x[j,0]<=s:end=j;why=2;break
                        if j==flat:end=j;why=4;break
                        if x[j,2]<=s:
                            if np.isfinite(x[j+1,0]):end=j+1;why=3
                            break
                    if end is not None:
                        state=1;a=x[entry,6];b=x[end,0];net=10000*(b-a-rate*sign*(a+b)-2*fee)/(sign*a)
            assert (state,why)==(r.delayed_status,r.delayed_reason),(m,phase,date,t,state,why,r)
            np.testing.assert_allclose(net,r.delayed_net,atol=2e-9,equal_nan=True)
    results=[]
    for (fr,sd),g in data.groupby(["frame","side"]):
        both=g[g.immediate_status.isin([1,2])&g.delayed_status.isin([1,2])].copy()
        both["drift"]=sd*(both.delayed_entry-both.immediate_entry)/both.date_id.map(ds.adr)
        results.append(dict(market=m,frame=fr,phase=phase,side=sd,issued=len(g),both_filled=len(both),
            median_signed_later_price_in_ADR=both.drift.median(),median_worse_points=(sd*(both.delayed_entry-both.immediate_entry)).median(),
            both_certified=int((g.immediate_clean.eq(1)&g.delayed_clean.eq(1)).sum()),
            immediate_only_certified=int((g.immediate_clean.eq(1)&~g.delayed_clean.eq(1)).sum()),
            delayed_only_certified=int((~g.immediate_clean.eq(1)&g.delayed_clean.eq(1)).sum()),
            delayed_definite_latency=int(g.delayed_reason.eq(6).sum()),delayed_possible_latency=int(g.delayed_reason.eq(7).sum())))
    c.save_csv(c.ROOT/f"WAITING_COST_{phase}_{m}.csv",pd.DataFrame(results))
    c.save(c.ROOT/f"AUDIT_DELAY_{phase}_{m}.json",dict(status="PASS",independent_delayed_instructions=len(data)))


if __name__=="__main__":main(*sys.argv[1:])
