"""Registered control intervals, missing-payoff stress, actual overlap and feature shift."""
from collections import Counter
import sys
import common as c
import numpy as np
import pandas as pd
from books import original,select,unknowns,influence,intervals


def shift():
    out=[]
    for m in c.MARKETS:
        for fr in c.FRAMES:
            f=pd.read_parquet(c.ROOT/f"FEATURES_{m}_{fr}.parquet",columns=["year","date_id","side","seen","adr","old_same_break"])
            for stage,mask in (("train",f.date_id<c.cutoff(2016)),("gate",(f.year==2017)&(f.date_id<c.cutoff(2017))),
                               ("forward",f.year>=2018)):
                g=f[mask];v=g[g.seen&g.adr.notna()]
                out.append(dict(market=m,frame=fr,phase=stage,native_sided_clocks=len(g),scorable=len(v),
                    both_side_observed_and_scaled=len(v)/len(g),scorable_same_side_break_rate=v.old_same_break.mean(),
                    observed_same_side_break_rate=g.loc[g.seen,"old_same_break"].mean()))
    c.save_csv(c.ROOT/"PREFORWARD_SHIFT.csv",pd.DataFrame(out))


def additional(phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    pre=phase=="gate";prefix="PRIOR" if pre else "FORWARD"
    first,last=("2017-01-01","2017-12-31") if pre else ("2018-01-01",c.old.LAST)
    secondary=[];secinf=[];stress={10:([],[]),50:([],[])};break_even=[];delay=[];overlap=[];activity=[]
    for m in c.MARKETS:
        days=c.roster(m,phase)
        if pre:days=days[days.date_id<c.cutoff(2017)]
        delayed=pd.read_parquet(c.ROOT/f"DELAY_{phase}_{m}.parquet")
        for fr in c.FRAMES:
            daily=pd.read_parquet(c.ROOT/f"DAILY_{phase}_{m}_{fr}.parquet")
            tables={k:g.set_index("date_id").sort_index() for k,g in daily.groupby("policy")}
            main=tables["full"]
            for k,label in (("restricted","same_model_break_clock"),("coin","same_intent_clock_coin"),("original","original_both_active_days")):
                comp=tables[k];diff=main.known-comp.known
                if k=="original":diff=diff[(main.orders>0)&(comp.orders>0)]
                mean,ii,B=influence(diff.index,diff.to_numpy(),first,last)
                secondary.append(dict(market=m,frame=fr,control=label,sessions=len(diff),blocks=B,gain=mean));secinf.append(ii)
            f=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
            f=f[f.date_id.isin(days.date_id)]
            y=pd.read_parquet(c.ROOT/f"{prefix}_{m}_{fr}.parquet",columns=c.KEY+["stop_px","net","exit_i","status"])
            booked={}
            for policy in ("full","price","value_only"):
                g=f[f[policy]!=0][["date_id","t",policy]].rename(columns={policy:"side"}).merge(y,on=c.KEY,validate="one_to_one")
                g["action_t"]=g.t;booked[policy]=select(g)
            orig=original(m,fr,days,phase)
            def ids(df):
                return set(map(tuple,df.loc[df.selected,c.KEY].to_numpy()))
            own=ids(booked["full"]);val=ids(booked["value_only"])
            activity.append(dict(market=m,frame=fr,phase=phase,full_independent=int(f.full.ne(0).sum()),value_independent=int(f.value_only.ne(0).sum()),
                same_independent_action=int((f.full.eq(f.value_only)&f.full.ne(0)).sum()),full_booked=len(own),value_booked=len(val),
                booked_shared=len(own&val),value_only_booked=len(val-own),full_only_booked=len(own-val),
                full_minus_value_only_per_session=float((main.known-tables["value_only"].known).mean())))
            a=unknowns(booked["full"])
            for control in ("cash","price","original"):
                u=set() if control=="cash" else unknowns(booked["price"] if control=="price" else orig)
                unmatched=a.symmetric_difference(u);byday=Counter(k[0] for k in unmatched)
                n=np.array([byday.get(d,0) for d in main.index])
                diff=main.known if control=="cash" else main.known-tables[control].known
                nm=len(unmatched)
                for adverse,(rows,vec) in stress.items():
                    mean,ii,B=influence(main.index,diff.to_numpy()-adverse*n,first,last)
                    rows.append(dict(market=m,frame=fr,control=control,adverse_bps=adverse,differing_unknown=nm,shared_unknown=len(a&u),gain=mean));vec.append(ii)
                break_even.append(dict(market=m,frame=fr,control=control,sessions=len(main),differing_unknown=nm,
                    shared_unknown=len(a&u),full_only_unknown=len(a-u),control_only_unknown=len(u-a),known_gain=diff.mean()))
            d=delayed[delayed.frame==fr]
            for (status,reason),g in d.groupby(["delayed_status","delayed_reason"]):
                delay.append(dict(market=m,frame=fr,phase=phase,status=status,reason=reason,orders=len(g),
                    immediate_known_total=g.immediate_net.sum(),delayed_known_total=g.delayed_net.sum()))
            guaranteed=possible=0
            for _,g in d.groupby("date_id"):
                known_until=perhaps_until=-1
                for r in g.sort_values("t").itertuples():
                    if r.delayed_status==0:continue
                    st=r.t+fr+1
                    if r.delayed_status in (1,2) and st<known_until:guaranteed+=1
                    if st<perhaps_until:possible+=1
                    if r.delayed_status==1:known_until=max(known_until,r.delayed_end)
                    perhaps_until=max(perhaps_until,r.delayed_end)
            overlap.append(dict(market=m,frame=fr,phase=phase,delayed_known_fills=int(d.delayed_status.isin([1,2]).sum()),
                definite_overlap_starts=guaranteed,possible_overlap_starts_including_unknown=possible,
                unknown_delayed_exposure=int(d.delayed_status.isin([2,3]).sum())))
    tab,_=intervals(secondary,secinf);c.save_csv(c.ROOT/f"TIMING_CONTRASTS_{phase}.csv",tab)
    sr=[]
    for adverse,(rows,vec) in stress.items():
        z,_=intervals(rows,vec);sr.append(z)
    c.save_csv(c.ROOT/f"UNRESOLVED_STRESS_{phase}.csv",pd.concat(sr,ignore_index=True))
    tips=pd.DataFrame(break_even)
    base=pd.read_csv(c.ROOT/f"CONTRASTS_{phase}.csv")[["market","frame","control","lower"]]
    tips=tips.merge(base,on=["market","frame","control"],how="left")
    n=tips.differing_unknown.replace(0,np.nan)
    tips["bps_to_erase_positive_point"]=tips.known_gain.where(tips.known_gain>0)*tips.sessions/n
    tips["bps_to_erase_positive_lower_fixed_width"]=tips.lower.where(tips.lower>0)*tips.sessions/n
    c.save_csv(c.ROOT/f"TIPPING_{phase}.csv",tips)
    for nm,rows in (("DELAY_REASONS",delay),("EXPOSURE_OVERLAP",overlap),("CLEAN_GATE_EFFECT",activity)):
        c.save_csv(c.ROOT/f"{nm}_{phase}.csv",pd.DataFrame(rows))


if __name__=="__main__":
    if sys.argv[1]=="register":
        c.seal("SUPPLEMENT_CODE.json",["supplement.py","oof.py","clock_alignment.py","selection.py","verify_delay.py",
            "day_pnl.py","verify_scores.py","REVIEW_IMPLEMENTATION.json","OPUS_IMPLEMENTATION.txt","IMPLEMENTATION_ACTIONS.md"],
            primary_contrasts=12,secondary_timing_contrasts=12,adverse_scenarios_bps=[10,50],new_forward_payoffs=0)
        shift()
    else:additional(sys.argv[1])
