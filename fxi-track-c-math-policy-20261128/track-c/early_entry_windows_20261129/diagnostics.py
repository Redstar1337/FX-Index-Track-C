"""Probability calibration, day-level capture, matched held checkpoints and risk support."""
import sys
import common as c
import numpy as np
import pandas as pd
from books import influence,intervals
from windows import assign_legs


def probabilities(m,fr,phase,days,calls,labels):
    trinfo=c.load(c.ROOT/f"FIT_{m}.json");base=trinfo["rate"]
    edges=np.array(trinfo["risk_quantiles"])[[0,2,3,4,5,6,7,8,9,10,-1]]
    parts=[]
    for sign,side in ((1,"long"),(-1,"short")):
        x=calls[["date_id","t","seen","adr",f"full_p_{side}",f"price_p_{side}",f"risk_{side}"]].copy()
        x.columns=["date_id","t","seen","adr","full_p","price_p","risk"]
        x=x[x.seen&x.adr.notna()].assign(side=sign)
        parts.append(x.merge(labels[c.KEY+["lo25","hi25","net","status"]],on=c.KEY,validate="one_to_one"))
    x=pd.concat(parts,ignore_index=True)
    assert x.lo25.notna().all() and x.hi25.notna().all()
    x["decile"]=np.searchsorted(edges[1:-1],x.risk,side="right")+1
    known=x.lo25==x.hi25
    results=[];vectors=[];cal=[]
    first,last=("2017-01-01","2017-12-31") if phase=="gate" else ("2018-01-01",c.old.LAST)
    for name,q in (("price",x.price_p.to_numpy()),("earlier_rate",np.full(len(x),base))):
        a=x.full_p.to_numpy()
        gain0=q*q-a*a;gain1=(q-1)**2-(a-1)**2
        value=np.where(x.lo25==1,gain1,gain0)
        low=np.where(known,value,np.minimum(gain0,gain1))
        high=np.where(known,value,np.maximum(gain0,gain1))
        g=pd.DataFrame(dict(date_id=x.date_id,known=known,gain=value,lo=low,hi=high))
        scored=g[g.known].groupby("date_id").gain.mean()
        delta,inf,blocks=influence(scored.index,scored.to_numpy(),first,last)
        targ=x[known].lo25.to_numpy()
        results.append(dict(market=m,frame=fr,phase=phase,control=name,scored_sessions=len(scored),blocks=blocks,
            candidate_side_rows=len(x),resolved=int(known.sum()),uncertain=int((~known).sum()),
            positives=int(targ.sum()),known_clean_exit_unpriced=int(((x.lo25==1)&x.net.isna()).sum()),
            event_rate=targ.mean(),full_mean_prediction=a[known].mean(),full_brier=np.mean((a[known]-targ)**2),
            comparator_brier=np.mean((q[known]-targ)**2),gain=delta,
            all_scorable_lower=g.groupby("date_id").lo.mean().mean(),all_scorable_upper=g.groupby("date_id").hi.mean().mean()))
        vectors.append(inf)
    for decile,g in x.groupby("decile"):
        z=g[g.lo25==g.hi25]
        cal.append(dict(market=m,frame=fr,phase=phase,risk_decile=decile,rows=len(g),graded=len(z),unknown=len(g)-len(z),
            risk_min=g.risk.min(),risk_max=g.risk.max(),observed=z.lo25.mean(),forecast=z.full_p.mean(),
            br_full=((z.full_p-z.lo25)**2).mean(),br_price=((z.price_p-z.lo25)**2).mean(),
            br_rate=((base-z.lo25)**2).mean()))
    return results,vectors,cal


def measured(m,fr,phase,days,labels,calls,legs):
    orders=pd.read_parquet(c.ROOT/f"ORDERS_{phase}_{m}_{fr}.parquet")
    dated=labels.date_id.isin(days.date_id)
    y=labels[dated]
    admitted=set(days.date_id);supported=set(days.loc[days.adr.notna(),"date_id"])
    funnel=[];matches=[]
    for tag in (20,25,30):
        good=f"lo{tag}";poss=f"hi{tag}"
        every=y[y[good].eq(1)]
        intended=orders[orders[good].eq(1)]
        clean=intended[intended.selected]
        paid=clean[clean.net.gt(0)]
        matched=assign_legs(clean,legs,tag)
        matched=matched[matched.start_i>=0]
        physical_paid=matched[matched.net.gt(0)]
        in_leg=physical_paid[physical_paid.exit_i<=physical_paid.end_i]
        active=orders[orders.selected]
        d=set(every.date_id);certain_negative=set(active.loc[active[poss].eq(0),"date_id"])
        # An all-session negative is provable only when every planned starting clock and its side was classified.
        supported_y=y[y.date_id.isin(supported)]
        incomplete=set(supported_y.loc[supported_y[poss].isna()|supported_y[poss].eq(1),"date_id"])
        false_day=set(active.date_id)&(supported-incomplete)
        funnel.append(dict(market=m,frame=fr,phase=phase,tag=tag,eligible=len(admitted),scaled=len(supported),
            broad_certified_days=len(d),broad_certified_sided_clocks=len(every),raw_clean_signal_days=intended.date_id.nunique(),
            booked_clean_days=clean.date_id.nunique(),eventual_positive_clean_days=paid.date_id.nunique(),
            same_leg_clean_days=matched.date_id.nunique(),same_leg_positive_days=physical_paid.date_id.nunique(),
            same_leg_positive_within_days=in_leg.date_id.nunique(),positive_unique_legs=len(physical_paid.drop_duplicates(["date_id","side","start_i","end_i"])),
            booked_signal_days=active.date_id.nunique(),days_with_any_definitely_failed_signal=len(certain_negative),
            active_days_without_any_booked_clean=len(set(active.date_id)-set(clean.date_id)),
            signal_days_with_no_broad_certification=len(set(active.date_id)-d),proved_quiet_signal_days=len(false_day),
            missed_broad_days_without_raw_clean=len(d-set(intended.date_id))))
        if len(physical_paid):
            matches.append(physical_paid[["date_id","side","start_i","end_i","t","net","exit_i"]].assign(market=m,frame=fr,phase=phase,tag=tag))
    held=orders[orders.selected & orders.held.eq(1)]
    alternatives=[]
    for name,field in (("exit_at_checkpoint","held_now"),("hold_one_native_bar","held_one")):
        x=held[held[[field,"net"]].notna().all(axis=1)]
        alternatives.append(dict(market=m,frame=fr,phase=phase,alternative=name,observable_states=len(held),
          priced_pairs=len(x),unpriced=len(held)-len(x),original_bps=x.net.mean(),alternative_bps=x[field].mean(),
          gain_bps=(x[field]-x.net).mean(),winners_reduced=int(((x.net>0)&(x[field]<x.net)).sum()),
          losses_reduced=int(((x.net<0)&(x[field]>x.net)).sum())))
    ed=c.load(c.ROOT/f"FIT_{m}.json")["risk_quantiles"]
    support=[]
    active=orders[orders.selected]
    for label,mask in (("inside_training_1_99",active.native_risk_ratio.between(ed[1],ed[-2])),
                        ("outside_training_1_99",~active.native_risk_ratio.between(ed[1],ed[-2])),
                        ("outside_full_range",~active.native_risk_ratio.between(ed[0],ed[-1]))):
        g=active[mask]
        support.append(dict(market=m,frame=fr,phase=phase,domain=label,instructions=len(g),known_net_per_eligible=g.net.sum()/len(days),
            priced=int(g.status.eq(1).sum()),uncertain=int(g.net.isna().sum()),clean=int(g.lo25.eq(1).sum())))
    return funnel,matches,alternatives,support


def run(phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    prefix="FORWARD" if phase=="forward" else "PRIOR"
    pro=[];inf=[];cal=[];fun=[];matches=[];held=[];support=[];win=[]
    for m in c.MARKETS:
        days=c.roster(m,phase)
        if phase=="gate":days=days[days.date_id<c.cutoff(2017)]
        legs=pd.read_parquet(c.bound(f"{prefix}_LEGS_{m}.parquet"))
        for fr in c.FRAMES:
            y=pd.read_parquet(c.ROOT/f"{prefix}_{m}_{fr}.parquet")
            y=y[y.date_id.isin(days.date_id)]
            calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
            calls=calls[calls.date_id.isin(days.date_id)]
            a,b,d=probabilities(m,fr,phase,days,calls,y)
            pro+=a;inf+=b;cal+=d
            a,b,d,e=measured(m,fr,phase,days,y,calls,legs)
            fun+=a;matches+=b;held+=d;support+=e
            if phase=="gate":
                training=pd.read_parquet(c.ROOT/f"DAILY_train_{m}_{fr}.parquet")
                daily=training[training.policy=="full"]
                windows=pd.read_parquet(c.ROOT/f"WINDOWS_{m}.parquet")
                for tag in (20,25,30):
                    ws=windows[(windows.frame==fr)&(windows.tag==tag)]
                    wide=set(ws[ws.domain=="whole_session"].date_id)
                    segment=ws[ws.domain=="confirmed_leg"]
                    inside=set(segment[segment.category=="inside"].date_id)
                    for label,ds in (("no_certified_window",set(daily.date_id)-wide),("window_no_inside_old_break",wide-inside),("old_break_inside_a_matched_window",inside)):
                        g=daily[daily.date_id.isin(ds)]
                        win.append(dict(market=m,frame=fr,tag=tag,group=label,earlier_in_sample=True,days=len(g),
                            selected_instructions=g.orders.sum(),priced=g.priced.sum(),unknown=g.unknown.sum(),
                            known_net_bps_per_group_day=g.known.mean(),known_net_bps_per_eligible=g.known.sum()/len(daily)))
    p,crit=intervals(pro,inf)
    c.save_csv(c.ROOT/f"PROBABILITY_{phase}.csv",p)
    for name,items in (("CALIBRATION",cal),("CAPTURE",fun),("HELD",held),("RISK_SUPPORT",support)):
        c.save_csv(c.ROOT/f"{name}_{phase}.csv",pd.DataFrame(items))
    if matches:c.save_frame(c.ROOT/f"MATCHED_LEGS_{phase}.parquet",pd.concat(matches,ignore_index=True))
    if win:c.save_csv(c.ROOT/"WINDOW_DAY_NET_TRAIN.csv",pd.DataFrame(win))
    print(phase,"probability intervals",len(p),"critical",crit,flush=True)


if __name__=="__main__":run(sys.argv[1])
