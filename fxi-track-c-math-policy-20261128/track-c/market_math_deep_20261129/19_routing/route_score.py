"""Paired route, ambiguity, stress and occupancy scores on every watch."""
import numpy as np
import pandas as pd
import route_input as d
import route_learning as m

SCENARIOS=("quote","stress","strict","touch","queue")
PAIRS=(("direct","best_fixed"),("direct","same_mix"),("direct","ridge"),("hurdle","direct"),
       ("forced","best_physical"),("forced","forced_mix"),("post","cross"),("post","cash"),("cross","cash"))


def field(scenario,route,side):
    if scenario=="stress":
        return f"{route}_stress_{side}"
    if scenario=="queue" and route=="post":
        return f"post_queue_{side}"
    if scenario in ("strict","touch") and route=="post":
        return f"{scenario}_{side}"
    return f"{route}_{side}"


def policy(q,name,scenario,occupied):
    action=q[name].to_numpy().copy()
    passive=scenario if scenario in ("strict","touch") else "post"
    released=np.where(action=="cross",q.cross_release,np.where(action=="post",q[f"{passive}_release"],q.utc))
    if scenario=="queue":
        released=np.where(action=="post",np.maximum(released,np.minimum(q.utc+6,q.expiry)),released)
    blocked=np.zeros(len(q),bool)
    if occupied:
        day,release=-1,-1
        for i,(date,at) in enumerate(zip(q.date_id,q.utc,strict=True)):
            if date!=day:
                release,day=-1,date
            if action[i]=="cash":
                continue
            if at<=release:
                blocked[i]=True
                action[i]="cash"
            else:
                release=released[i]
    lo,hi=np.zeros(len(q)),np.zeros(len(q))
    for name,stage in (("cross","cross"),("post",passive)):
        selected=action==name
        lo[selected]=q.loc[selected,field(scenario,name,"lo")]
        hi[selected]=q.loc[selected,field(scenario,name,"hi")]
    paths=np.where(action=="cross",q.cross_fill_min,np.where(action=="post",q[f"{passive}_fill_min"],0))
    high=np.where(action=="cross",q.cross_fill_max,np.where(action=="post",q[f"{passive}_fill_max"],0))
    if scenario=="queue":
        paths=np.where(action=="post",0,paths)
    assert (lo[np.isfinite(lo)]<=hi[np.isfinite(lo)]).all()
    return pd.DataFrame({"effective":action,"blocked":blocked,"lo":lo,"hi":hi,"fill_min":paths,"fill_max":high},index=q.index)


def one_summary(q,book,metadata,sessions,name,year):
    candidate=q.candidate
    attempted=book.effective.ne("cash")
    resolved=book.lo.notna()
    n=len(book)
    lower,upper=float(book.lo.sum()),float(book.hi.sum())
    quietly=book.loc[attempted].groupby(q.date_id).size().index.nunique()
    return {**metadata,"year":year,"policy":name,"original_watches":n,"admitted_sessions":sessions,
            "quiet_sessions":sessions-quietly,"unavailable_watches":int((~candidate).sum()),
            "n_cross":int(book.effective.eq("cross").sum()),"n_post":int(book.effective.eq("post").sum()),
            "n_cash":int(book.effective.eq("cash").sum()),"blocked":int(book.blocked.sum()),
            "min_fills":int(book.fill_min.sum()),"max_fills":int(book.fill_max.sum()),
            "known_nonfill_attempts":int((attempted&book.fill_max.eq(0)).sum()),
            "unbounded_payoffs":int((~resolved).sum()),
            "known_lower_total_bps":lower,"known_upper_total_bps":upper,
            "known_lower_per_original_watch":lower/n,"known_upper_per_original_watch":upper/n,
            "known_lower_per_scheduled_session":lower/sessions,"known_upper_per_scheduled_session":upper/sessions,
            "all_admitted_lower_bps":lower/n if resolved.all() else np.nan,
            "all_admitted_upper_bps":upper/n if resolved.all() else np.nan}


def pair(q,book_a,book_b,info,test,base):
    same=book_a.effective.eq(book_b.effective)
    lower=(book_a.lo-book_b.hi).where(~same,0.)
    upper=(book_a.hi-book_b.lo).where(~same,0.)
    assert lower.isna().equals(upper.isna())
    missing=int(lower.isna().sum())
    n=len(q); k=n-missing
    bl,bh=float(lower.sum()),float(upper.sum())
    sensitivity={f"all_assumption_{j}_lower":(bl-j*missing)/n for j in (50,100)}
    sensitivity.update({f"all_assumption_{j}_upper":(bh+j*missing)/n for j in (50,100)})
    per_day=lambda x:x.groupby(q.date_id).mean()
    metadata={**info,"test":test,"base":base,"original_watches":n,"paired_bounded":k,"paired_unbounded":missing,
              "paired_bounded_mean_lower":lower.mean(),"paired_bounded_mean_upper":upper.mean(),
              "all_admitted_finite":missing==0,"all_admitted_lower":bl/n if missing==0 else np.nan,
              "all_admitted_upper":bh/n if missing==0 else np.nan,
              "known_lower_per_original":bl/n,"known_upper_per_original":bh/n,
              "changed_actions":int((~same).sum()),
              "changed_cross_post":int((~same&book_a.effective.ne("cash")&book_b.effective.ne("cash")).sum()),
              **sensitivity}
    return [dict(metadata,statistic="lower"),dict(metadata,statistic="upper")],[per_day(lower),per_day(upper)]


def route_support(x):
    eligible=x.candidate
    ok=eligible&x.cross_lo.notna()&x.post_lo.notna()
    same_exit=x.cross_exit_micro.eq(x.post_exit_micro)
    fixed_fill=ok&x.cross_fill_min.eq(1)&x.post_fill_min.eq(1)&x.post_entry_micro_min.eq(x.post_entry_micro_max)
    assert same_exit[fixed_fill].all()
    rebate=1e4*x.side*(x.cross_entry_micro_min-x.post_entry_micro_min)/x.ref_micro
    difference=(x.post_lo-x.cross_lo).where(fixed_fill)
    n=len(x)
    definite_miss=eligible&x.post_fill_max.eq(0)&x.cross_lo.gt(0)
    possible_miss=eligible&x.post_fill_min.eq(0)&x.cross_hi.gt(0)
    return {"watches":n,"causal_watches":int(eligible.sum()),"complete_quote_pairs":int(ok.sum()),
            "full_ordered_windows":int(x.fully_ordered.sum()),
            "ordered_activation_windows":int((eligible&x.ordered_activation_minutes.eq(x.expected_activation_minutes)).sum()),
            "partly_ordered_windows":int((~x.fully_ordered&x.ordered_window_minutes.gt(0)).sum()),
            "missing_window_minute_watches":int((eligible&x.paired_window_minutes.lt(x.fixed_window_minutes)).sum()),
            "latency_cancellations":int(x.cross_wait_reason.eq("latency_invalidation").sum()),
            "opening_cancellations":int(x.cross_wait_reason.eq("opening_invalidation").sum()),
            "post_timeouts":int(x.post_wait_reason.eq("post_timeout").sum()),
            "possible_m1_order_conflicts":int(x.post_order_ambiguous.sum()),
            "passive_equal_quotes":int(x.post_equal_quote_seen.sum()),
            "post_unbounded":int(x.post_unbounded.sum()),"cross_unbounded":int(x.cross_unbounded.sum()),
            "post_quote_fill_min":int(x.post_fill_min.sum()),"post_quote_fill_max":int(x.post_fill_max.sum()),
            "common_priced_single_entry":int(fixed_fill.sum()),
            "mean_entry_saving_on_common_bps":rebate.where(fixed_fill).mean(),
            "mean_fee_saving_on_common_bps":(x.cross_fee_lo-x.post_fee_lo).where(fixed_fill).mean(),
            "net_common_contribution_per_original":difference.sum()/n,
            "certain_missed_cross_winners":int(definite_miss.sum()),"possible_missed_cross_winners":int(possible_miss.sum()),
            "missed_winner_known_subtotal_bps":float(x.cross_lo.where(definite_miss).sum()),
            "mean_delay_from_cross_open_min":(x.post_entry_first_minute-x.utc-1).where(fixed_fill).mean()}


def earlier_fill_quality(x):
    known=x.candidate&x.post_fill_min.eq(x.post_fill_max)
    err=x.post_fill_probability-x.post_fill_min
    result={"earlier_hurdle_scored":int(known.sum()),"hurdle_brier":(err[known]**2).mean(),
            "observed_assured_fill_rate":x.post_fill_min[known].mean(),"hurdle_mean_p":x.post_fill_probability[known].mean()}
    for route in ("cross","post"):
        for arm in ("hgb","ridge"):
            score=(x[arm+"_"+route]-x[route+"_lo"])**2
            result[f"{arm}_{route}_mse"]=score.mean()
            result[f"{arm}_{route}_rows"]=int(score.notna().sum())
    return result


def run():
    d.verify("FORECAST_LOCK.json");d.verify("LATER_MARKED.json")
    calls=d.read("ISSUED_CALLS.parquet")
    raw=d.read("LATER_OUTCOMES.parquet")
    feat=d.read("WATCHES.parquet",["watch_id","expiry","ref_micro","protect_down","protect_up","limit_signed","bid_micro","ask_micro"])
    all_=calls.merge(raw,on="watch_id",validate="many_to_one").merge(feat,on="watch_id",validate="many_to_one")
    assert len(all_)==len(calls)
    sessions=pd.read_csv(d.ROOT/"SESSIONS.csv")
    info,counts,diagnostics,details,meta,stats=[],[],[],[],[],[]
    for (phase,roster), x0 in all_.groupby(["phase","roster"],sort=False):
        x=x0.reset_index(drop=True)
        base={"phase":phase,"roster":roster}
        sd=sessions[sessions.phase.eq(phase)]
        details.append({**base,"year":"all",**route_support(x)})
        for year,part in x.groupby("year"):
            details.append({**base,"year":int(year),**route_support(part)})
        diagnostics.append({**base,**earlier_fill_quality(x)})
        for mode in ("independent","one_live_instruction"):
            for scenario in SCENARIOS:
                if mode!="independent" and scenario not in ("quote","stress","queue"):
                    continue
                tag={**base,"mode":mode,"scenario":scenario}
                res={name:policy(x,name,scenario,mode=="one_live_instruction") for name in m.POLICIES}
                for arm,values in res.items():
                    info.append(one_summary(x,values,tag,len(sd),arm,"all"))
                    for year,z in x.groupby("year"):
                        info.append(one_summary(z,values.loc[z.index],tag,int(sd.year.eq(year).sum()),arm,int(year)))
                for a,b in PAIRS:
                    labels,vectors=pair(x,res[a],res[b],tag,a,b)
                    meta.extend(labels);stats.extend(vectors)
                if scenario=="quote":
                    keep=[col for col in ("phase","roster","watch_id","date_id","t","year")]
                    ledger=x[keep].copy()
                    for arm,frame in res.items():
                        ledger[[arm+"_"+f for f in frame.columns]]=frame.to_numpy()
                    ledger["mode"]=mode
                    counts.append(ledger)
    tables=[]
    for phase in ("gate","forward"):
        for mode in ("independent","one_live_instruction"):
            options=[(a,b) for a,b in zip(meta,stats,strict=True) if a["phase"]==phase and a["mode"]==mode]
            labels,returns=zip(*options,strict=True)
            tables.append(d.c.interval_table(labels,returns,phase))
    summary=pd.DataFrame(info)
    d.save("ROUTE_BOOKS.csv",summary)
    d.save("CONTRASTS.csv",pd.concat(tables,ignore_index=True))
    d.save("SUPPORT_AND_ATTRIBUTION.csv",pd.DataFrame(details))
    d.save("FORECAST_METRICS.csv",pd.DataFrame(diagnostics))
    d.save("WATCH_MARKS.parquet",all_)
    d.save("BOOK_READBACK.parquet",pd.concat(counts,ignore_index=True).infer_objects())
    d.seal("SCORE_SEAL.json",["FORECAST_LOCK.json","LATER_MARKED.json","ROUTE_BOOKS.csv","CONTRASTS.csv",
                              "SUPPORT_AND_ATTRIBUTION.csv","FORECAST_METRICS.csv","WATCH_MARKS.parquet",
                              "BOOK_READBACK.parquet","route_score.py"],reserve_outcome_reads=0,watches=len(all_))
    print("scored",len(all_),"watch instances with paired route outcomes",flush=True)
