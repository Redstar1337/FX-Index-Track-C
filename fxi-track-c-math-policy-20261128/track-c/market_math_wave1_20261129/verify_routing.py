"""Independent chronological quote replay of posting and crossing on the forward watch roster."""
import common as c
from routes import SafeQuotes
import numpy as np
import pandas as pd

def ticket(tape,watch,route,touch):
    side=int(watch.side);t=int(watch.decision_utc_minute);end=int(watch.expiry_utc_minute)
    up=side*watch.target_micro;down=side*watch.stop_micro;lim=side*watch.limit_micro
    active=False;exit_open=False;price=None;fillms=-1;ties=0;possible_same=0
    for minute in range(t,end+1):
        if not active and route=="post" and minute>=t+6:return 0.,None,None,ties,possible_same
        q=tape.at(minute,side);assert q is not None and q.ticks is not None
        ts,entries,marks=q.ticks
        if minute==t:
            if ((marks>=up)|(marks<=down)).any():return 0.,None,None,ties,possible_same
            continue
        for j,(tsj,ej,mj) in enumerate(zip(ts,entries,marks,strict=True)):
            breach=mj>=up or mj<=down
            if active:
                if j==0 and (exit_open or breach or minute==end):
                    net=1e4*((mj-price)-.00005*(abs(mj)+abs(price)))/watch.ref_micro
                    return net,side*price,fillms,ties,possible_same
                if breach:exit_open=True
            else:
                if breach or minute==end:
                    if breach and route=="post" and ej<=lim:possible_same+=1
                    return 0.,None,None,ties,possible_same
                if route=="cross" or ej<lim or (touch and ej==lim):
                    price=ej if j==0 else lim;active=True;fillms=int(tsj)
                elif ej==lim:ties+=1
    raise AssertionError("unsettled ticket")

def run():
    x=pd.read_csv(c.ROOT/"ROUTE_forward_WATCHES.csv");tape=SafeQuotes();rec=[]
    for q in x.itertuples():
        v,ep,stamp,_,_=ticket(tape,q,"cross",True)
        assert np.isclose(v,q.cross_lo,atol=1e-8) and np.isclose(q.cross_lo,q.cross_hi,atol=1e-8)
        vals=[]
        for touch in (False,True):
            rv,pe,when,nt,both=ticket(tape,q,"post",touch);vals.append(rv)
            rec.append(dict(date_id=q.date_id,t=q.t,side=q.side,fill_on_touch=touch,cross_net=v,post_net=rv,post_fill=pe is not None,
                  cross_fill_micro=ep,post_fill_micro=pe,post_utc_ms=when,equality_events_skipped=nt,first_breach_simultaneous=both,
                  entry_saving_bps=(q.side*(ep-pe)*1e4/q.ref_micro) if pe is not None and ep is not None else np.nan))
        assert min(vals)>=q.post_lo-1e-8 and max(vals)<=q.post_hi+1e-8
    g=pd.DataFrame(rec);c.save_table("ROUTE_TICK_READBACK.csv",g)
    rr=[]
    for touch,z in g.groupby("fill_on_touch"):
        common=z[z.post_fill];miss=z[~z.post_fill]
        rr.append(dict(fill_on_touch=bool(touch),original_watches=len(z),both_filled=len(common),missed=len(miss),
          missed_cross_winners=int((miss.cross_net>0).sum()),mean_paid_entry_saving_bps_common=common.entry_saving_bps.mean(),
          common_net_change_per_original=(common.post_net-common.cross_net).sum()/len(z),
          missed_net_change_per_original=-miss.cross_net.sum()/len(z),mean_post_minus_cross=(z.post_net-z.cross_net).mean(),
          equal_quotes_skipped=int(z.equality_events_skipped.sum()),simultaneous_invalidation_and_marketable=int(z.first_breach_simultaneous.sum())))
    c.save_table("ROUTE_DECOMPOSITION.csv",pd.DataFrame(rr))
if __name__=="__main__":run()
