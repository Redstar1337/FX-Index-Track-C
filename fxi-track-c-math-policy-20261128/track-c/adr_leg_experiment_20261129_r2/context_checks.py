"""Session variability, matched action timing and the original frozen symmetric range on supported clocks."""
import numpy as np
import pandas as pd
import leg_sources as s


def main():
    s.verify("FORWARD_LOCK.json")
    timing=[];incidence=[];widths=[];sides=[];dates_trace=[]
    for m in s.MARKETS:
        sessions=pd.read_parquet(s.ROOT/f"SESSIONS_{m}.parquet")
        sessions=sessions[sessions.admitted&sessions.year.ge(2018)]
        atlas=pd.read_parquet(s.ROOT/f"FORWARD_ATLAS_{m}.parquet")
        for fr in s.FRAMES:
            f=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet")
            f=f[f.year.ge(2018)].copy()
            labels=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet")
            y={a:labels[labels.route_id.eq(a)].set_index("pid").loc[f.pid].reset_index() for a in range(3)}
            for a,control in ((2,0),(0,1),(2,1)):
                va,vb=y[a],y[control]
                for basis in ("net","free60","free_eod"):
                    known=va[basis].notna()&vb[basis].notna()
                    both=known&va.status.isin([1,2])&vb.status.isin([1,2])
                    delta=va.loc[known,basis].to_numpy()-vb.loc[known,basis].to_numpy()
                    timing.append(dict(market=m,frame=fr,route=s.ROUTES[a],control=s.ROUTES[control],basis=basis,parents=len(f),
                        matched_known=int(known.sum()),unknown=int((~known).sum()),both_filled=int(both.sum()),
                        known_paired_mean=delta.mean(),known_delta_per_parent=delta.sum()/len(f),
                        both_filled_mean=(va.loc[both,basis]-vb.loc[both,basis]).mean(),
                        route_only_fills=int((va.status.isin([1,2])&vb.status.eq(0)).sum()),
                        control_only_fills=int((vb.status.isin([1,2])&va.status.eq(0)).sum()),
                        extra_entry_minutes_on_both=(va.loc[both,"entry_i"]-vb.loc[both,"entry_i"]).median()))
            for dom,key in ([("primary","adr"),("bid_only","bid_only")] if m=="GBPUSD" else [("primary","adr")]):
                a=atlas[atlas.frame.eq(fr)&atlas.ruler.eq(dom)].groupby("date_id").sum(numeric_only=True)
                eligible=sessions.date_id.to_numpy()
                sup=sessions.loc[sessions[key].notna(),"date_id"].to_numpy()
                aa=a.reindex(sup)
                for tag in ("010","020","025","030","050"):
                    for kind,lo,hi in (("touch","def","poss"),("clean_close","clean_def","clean_poss")):
                        definite=aa[lo+tag].gt(0).to_numpy()
                        maybe=aa[hi+tag].gt(0).to_numpy()
                        incomplete=(aa.eligible>aa.observed)|(aa.missing_entry>0)
                        upper=maybe|incomplete.to_numpy()
                        rng=np.random.default_rng(3291)
                        blocks=(sup-np.datetime64("2018-01-01").astype(int))//28
                        nb=np.bincount(blocks,minlength=52)
                        yes=np.bincount(blocks,weights=definite.astype(float),minlength=52)
                        rr=rng.integers(0,52,(2000,52))
                        den=nb[rr].sum(axis=1)
                        dist=yes[rr].sum(axis=1)[den>0]/den[den>0] if len(sup) else np.array([])
                        incidence.append(dict(market=m,frame=fr,domain=dom,tag=tag,definition=kind,scheduled=len(eligible),scale_known=len(sup),
                            certified_days=int(definite.sum()),possible_days_with_observed_mark=int(maybe.sum()),upper_days_on_supported=int(upper.sum()),
                            lower_rate_on_supported=definite.mean() if len(sup) else np.nan,
                            lower_rate_on_all=definite.sum()/len(eligible),upper_rate_on_all=(upper.sum()+len(eligible)-len(sup))/len(eligible),
                            pointwise_low=np.quantile(dist,.025) if len(dist) else np.nan,pointwise_high=np.quantile(dist,.975) if len(dist) else np.nan))
            # This is the original stored band, evaluated only on exact original decision clocks.
            parent=s.LANE/"zeta_sat_transfer"
            current=s.LANE/"asymmetric_range"
            with np.load(parent/f"PRED_{m}_{fr}.npz") as z:
                frame=pd.DataFrame({"ms":z["t"],"baseline":z["L.v.base"][:,3],"slot_width":z["L.v.slot"][:,3]})
            old=pd.read_parquet(current/f"FORWARD_{m}.parquet",columns=["decision_ms","b","max15","complete"])
            overlap=f[["pid","decision","side"]].assign(ms=f.decision*s.MIN).merge(frame,on="ms").merge(old,left_on="ms",right_on="decision_ms")
            good=overlap[overlap.complete]
            val=(good.max15/good.b).to_numpy()
            for name in ("baseline","slot_width"):
                w=good[name].to_numpy();e=val-w
                widths.append(dict(market=m,frame=fr,comparator=name,all_breaks=len(f),same_clock_predictions=len(overlap),complete=len(good),
                    whole_path_coverage=np.mean(val<=w) if len(w) else np.nan,
                    normalized_pinball=np.mean(np.where(e>=0,.8*e,-.2*e)) if len(w) else np.nan))
            b=pd.read_parquet(s.ROOT/f"BOOK_{m}_{fr}_structure.parquet")
            for v in [-1,1]:
                for tag in ("020","025","030"):
                    x=b[b.selected&b.status.isin([1,2])&b.adr.notna()&b.side.eq(v)]
                    certified=x["clean_lo_"+tag].eq(1)
                    sides.append(dict(market=m,frame=fr,side=v,tag=tag,priced_or_held=len(x),clean_targets=int(certified.sum()),
                        clean_days=x.loc[certified,"date_id"].nunique(),priced_positive=int((certified&x.value.gt(0)).sum())))
            if len(b):
                trades=b[b.selected&b.status.eq(1)&b.adr.notna()].sort_values("decision")
                for kind,sel in (("clean_paid",trades.clean_lo_025.eq(1)&trades.value.gt(0)),("stop_loss",trades.value.lt(0)&trades.reason.isin([2,3]))):
                    sub=trades[sel]
                    if len(sub):
                        q=sub.iloc[0]
                        dates_trace.append(dict(market=m,frame=fr,case=kind,decision=int(q.decision),side=int(q.side),route=s.ROUTES[int(q.route_id)],
                            entry_minute=int(q.open_minute+q.entry_i),entry=q.entry_px,stop=q.stop_px,adr=q.adr,exit_minute=int(q.end),
                            exit=q.exit_px,net_bps=q.value,net_r=q.net_r,clean_025=int(q.clean_lo_025)))
    for nm,data in (("ACTION_TIMING",timing),("SESSION_INCIDENCE",incidence),("SYMMETRIC_REFERENCE",widths),
                     ("CLEAN_BY_SIDE",sides),("FORWARD_EXAMPLES",dates_trace)):
        s.save_csv(s.ROOT/(nm+".csv"),pd.DataFrame(data))
    print("Context readback",len(incidence),len(timing),len(widths),len(dates_trace))


if __name__=="__main__":
    main()
