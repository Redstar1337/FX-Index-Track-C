"""A one-native-bar delay of the very same issued orders and original protective prices."""
import sys
import common as c
import numpy as np
import pandas as pd
from numba import njit
from leg_paths import route


@njit
def delayed(x,sign,t,ss,fr,adr,inc,rate,fee,stress):
    flat=len(x)-1
    d=t+fr
    if d+1>=flat:return 0,8,float(flat),0.,0.,0.,np.nan
    missing=False;definite=False;possible=False
    for i in range(t,d+1):
        if not np.isfinite(x[i,0]):missing=True
        else:
            definite |= x[i,3]<=ss
            possible |= x[i,2]<=ss
    if definite or possible:return 0,6 if definite else 7,float(d+1),0.,0.,0.,np.nan
    if np.isfinite(x[d+1,0]) and x[d+1,0]<=ss:return 0,1,float(d+1),0.,0.,0.,np.nan
    if missing:return 3,5,float(flat),np.nan,np.nan,np.nan,np.nan
    v,h=route(x,sign,d,ss,t,d+1,fr,adr,inc,rate,fee,stress)
    clean=0. if v[0]==0 else h[2,4] if v[0] in (1,2) else np.nan
    return int(v[0]),int(v[3]),v[2],v[8],v[10],clean,v[4]


def run(m,phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    tape=c.old.Tape(m);roster=c.roster(m,phase).set_index("date_id")
    inc,_,rate,fee=c.old.numbers(m);stress=inc if m in c.old.FX else .125
    outs=[];sums=[]
    for fr in c.FRAMES:
        orders=pd.read_parquet(c.ROOT/f"ORDERS_{phase}_{m}_{fr}.parquet")
        orders=orders[orders.selected].copy()
        # Every selected observed decision has a structural price, including uncertain or cancelled entries.
        for date,g in orders.groupby("date_id"):
            s=roster.loc[date];_,ex=c.old.market_day(tape,s.open_minute,s.close_minute)
            for r in g.itertuples():
                sd=int(r.side);i=0 if sd==1 else 1
                assert np.isfinite(r.stop_px)
                val=delayed(ex[i],sd,int(r.t),sd*r.stop_px,fr,r.adr,inc,rate,fee,stress)
                outs.append(dict(market=m,frame=fr,date_id=date,t=r.t,side=sd,original_stop=r.stop_px,
                    immediate_status=int(r.status),immediate_net=r.net,immediate_entry=r.entry_px,immediate_clean=r.lo25,
                    delayed_status=val[0],delayed_reason=val[1],delayed_end=val[2],delayed_net=val[3],
                    delayed_stress=val[4],delayed_clean=val[5],delayed_entry=val[6],planned_delay=fr))
    table=pd.DataFrame(outs)
    c.save_frame(c.ROOT/f"DELAY_{phase}_{m}.parquet",table)
    for fr in c.FRAMES:
        d=table[table.frame==fr]
        common=d[d.immediate_net.notna()&d.delayed_net.notna()]
        filled=d[d.immediate_status.eq(1)&d.delayed_status.eq(1)]
        previous=(-1,-1);overlap=0
        for r in d.itertuples():
            if r.date_id==previous[0] and r.t<=previous[1]:overlap+=1
            previous=(r.date_id,max(r.delayed_end,previous[1] if r.date_id==previous[0] else -1))
        days=len(roster[roster.index<c.cutoff(2017)]) if phase=="gate" else len(roster)
        sums.append(dict(market=m,frame=fr,phase=phase,same_instructions=len(d),eligible_sessions=days,overlap_shadow_starts=overlap,
            original_fills=int(d.immediate_status.isin([1,2]).sum()),delayed_fills=int(d.delayed_status.isin([1,2]).sum()),
            delayed_known_nonfill=int(d.delayed_status.eq(0).sum()),paired_known=len(common),paired_priced_fills=len(filled),
            immediate_unknown=int(d.immediate_net.isna().sum()),delayed_unknown=int(d.delayed_net.isna().sum()),
            original_clean_days=d.loc[d.immediate_clean.eq(1),"date_id"].nunique(),delayed_clean_days=d.loc[d.delayed_clean.eq(1),"date_id"].nunique(),
            immediate_known_net_per_day=d.immediate_net.sum()/days,delayed_known_net_per_day=d.delayed_net.sum()/days,
            paired_known_delta_per_instruction=(common.delayed_net-common.immediate_net).mean(),
            paired_priced_delta_bps=(filled.delayed_net-filled.immediate_net).mean()))
    c.save_csv(c.ROOT/f"DELAY_SUMMARY_{phase}_{m}.csv",pd.DataFrame(sums))
    print(m,phase,len(table),"same-instruction delays",flush=True)


if __name__=="__main__":run(*sys.argv[1:])
