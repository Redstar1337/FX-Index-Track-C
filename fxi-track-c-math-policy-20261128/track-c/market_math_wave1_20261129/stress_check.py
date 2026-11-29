"""Re-trigger barriers and re-run one-position occupancy with adverse quote shifts."""
import sys
import common as c
import numpy as np
import pandas as pd
from score import side_choice
from paths import monitored,cash

def run(phase):
    if phase=="forward":c.verify("FORECAST_LOCK.json")
    stats=[];rr=[];series=[];details=[]
    for m in c.MARKETS:
        tape=c.source.Tape(m);d=c.days(m);d=d[d.admitted&c.periods(d,phase)].set_index("date_id")
        inc,_,rate,fee=c.source.numbers(m);delta=inc if m=="EURUSD" else .125
        for fr in c.FRAMES:
            a=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet");a=a[a.date_id.isin(d.index)].sort_values(["date_id","t","side"],ascending=[True,True,False])
            nets={}
            for policy in ("full","price"):
                action=side_choice(a[policy+"_net"]);g=a[a.side.eq(np.repeat(action,2))]
                values=pd.Series(0.,index=d.index);unknown=set();orders=0;known=0
                for day,opps in g.groupby("date_id"):
                    sess=d.loc[day];ar,ex=c.source.market_day(tape,int(sess.open_minute),int(sess.close_minute))
                    free=-1
                    for q in opps.itertuples():
                        t=int(q.t);start=t+1;end=min(t+60,len(ar)-1);sd=int(q.side);x=ex[int(sd==-1)]
                        if t<=free:continue
                        ep=x[start,6]+delta;mid=(ar[t-1,3]+ar[t-1,7])/2;w=np.log1p(.2*sess.adr/mid)
                        val,release,kind=monitored(x,start,end,ep*np.exp(sd*w)+delta,ep*np.exp(-sd*w)+delta) if np.isfinite(ep) else (np.nan,len(ar)-1,3)
                        net=cash(ep,val-delta,sd,rate,fee);orders+=1
                        if np.isfinite(net):known+=1;values.at[day]+=net;free=release
                        else:unknown.add((day,t,sd));free=len(ar)-1
                        details.append(dict(market=m,frame=fr,policy=policy,date_id=day,t=t,side=sd,entry=sd*ep,exit=sd*(val-delta),release=release,net=net,kind=kind))
                nets[policy]=(values,unknown)
                stats.append(dict(market=m,frame=fr,policy=policy,days=len(d),booked=orders,priced=known,unknown=orders-known,known_bps_session=values.mean()))
            for ctl in ("cash","price"):
                ref=(0,set()) if ctl=="cash" else nets["price"]
                rr.append(dict(market=m,frame=fr,test="full",control=ctl,unknown_differences=len(nets["full"][1]^ref[1])))
                series.append(nets["full"][0]-ref[0])
    c.save_table(f"STRESS_{phase}_BOOKS.csv",pd.DataFrame(stats));c.save_table(f"STRESS_{phase}_CONTRASTS.csv",c.interval_table(rr,series,phase))
    c.save_table(f"STRESS_{phase}_ORDERS.csv",pd.DataFrame(details))

if __name__=="__main__":run(sys.argv[1])
