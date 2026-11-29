"""Grade a sealed notification ledger with the existing terminal event labels."""
import sys
import numpy as np
import pandas as pd
from records import ROOT, METHODS, csv, parquet, seal, verify, source


def periods(book):
    return [("all",book),("2022",book[book.year==2022]),("2023",book[book.year==2023])]


def ratio(num, den):
    return num/den if den else np.nan


def performance(f, method):
    days=f.groupby("date")[method].sum()
    choices=f[f[method]]
    valid=choices[choices.event.notna()]
    p="simple" if method=="simple_grouped" else "additive"
    n=len(days)
    hits=int(valid.event.sum())
    false=len(valid)-hits
    return {"sessions":n,"scheduled":len(f),"supported":int(f.feature_supported.sum()),"selected":len(choices),
        "selected_days":int((days>0).sum()),"zero_days":int((days==0).sum()),"share_days_active":float((days>0).mean()),
        "alerts_per_session":len(choices)/n,"count_median":int(days.quantile(.5,interpolation="higher")),
        "count_p90":int(days.quantile(.9,interpolation="higher")),"count_max":int(days.max()),
        "graded":len(valid),"unknown":len(choices)-len(valid),"hits":hits,"false":false,"false_per_session":false/n,
        "hit_rate":ratio(hits,len(valid)),"mean_p_selected":choices[p].mean(),"mean_p_graded":valid[p].mean(),
        "mean_known_hit_per_session":hits/n}


def paired_heads(data, links):
    z=data.set_index("t",verify_integrity=True)
    assert set(links.head_t)==set(z.index[z.grouped]) and not links.control_t.duplicated().any()
    r=z.event-z.simple
    lo=r.where(r.notna(),-z.simple).fillna(-1.)
    hi=r.where(r.notna(),1-z.simple).fillna(1.)
    c=links.copy()
    for name,values in [("r",r),("lo",lo),("hi",hi),("event",z.event.where(r.notna())),("p",z.simple.where(r.notna()))]:
        c[name]=c.control_t.map(values)
    group=c.groupby("head_t",sort=True)
    aux=group.agg(total_controls=("control_t","count"),known_controls=("r","count"),control_r=("r","mean"),
                  control_lo=("lo","mean"),control_hi=("hi","mean"),control_event=("event","mean"),
                  control_p=("p","mean"),control_slot_mean=("control_t","mean"))
    head=z.loc[aux.index,["date","date_id","year","band","slot","event","simple","additive"]].join(aux)
    assert len(head)==int(z.grouped.sum()) and not head.duplicated(["date","band"]).any()
    h=r.loc[head.index]
    head["resolved"]=h-head.control_r
    head["adverse"]=lo.loc[head.index]-head.control_hi
    head["favorable"]=hi.loc[head.index]-head.control_lo
    head["raw_gain"]=(head.event-head.control_event).where(head.resolved.notna())
    head["p_difference"]=(head.simple-head.control_p).where(head.resolved.notna())
    head["head_event"]=head.event.where(head.resolved.notna())
    head["head_p"]=head.simple.where(head.resolved.notna())
    for k in ["control_event","control_p"]:
        head[k]=head[k].where(head.resolved.notna())
    head["mean_control_minus_head_minutes"]=head.control_slot_mean-head.index.to_numpy()
    assert (head.adverse<=head.favorable+1e-14).all()
    np.testing.assert_allclose(head.resolved,head.raw_gain-head.p_difference,rtol=0,atol=1e-15,equal_nan=True)
    return head.reset_index().rename(columns={"index":"head_t","t":"head_t"})


def bounds(s):
    s=s.dropna().sort_index()
    start=np.datetime64("2021-12-27","D").astype(int)
    stop=np.datetime64("2023-12-31","D").astype(int)
    nblocks=(stop-start)//28+1
    ind=(s.index.to_numpy(dtype=int)-start)//28
    assert np.all((ind>=0)&(ind<nblocks))
    cnt=np.bincount(ind,minlength=nblocks)
    total=np.bincount(ind,weights=s.to_numpy(float),minlength=nblocks)
    occupied=int((cnt>0).sum())
    mean=float(s.mean())
    if occupied<2:
        return {"days":len(s),"blocks":occupied,"estimate":mean,"se":np.nan,"critical":np.nan,"low":np.nan,"high":np.nan}
    inf=(total-mean*cnt)/len(s)*np.sqrt(occupied/(occupied-1))
    se=float(np.linalg.norm(inf))
    rng=np.random.default_rng(291129)
    crit=float(np.quantile(np.concatenate([np.abs(rng.choice([-1.,1.],size=(512,nblocks))@(inf/se))
                  for _ in range(16)]),.95,method="higher")) if se>0 else 0.
    return {"days":len(s),"blocks":occupied,"estimate":mean,"se":se,"critical":crit,
            "low":mean-crit*se,"high":mean+crit*se}


def timing(head):
    names=["resolved","adverse","favorable","raw_gain","p_difference","head_event","head_p","control_event","control_p",
           "mean_control_minus_head_minutes"]
    daily=head.groupby(["date","date_id","year"],as_index=False)[names].mean()
    counts=head.groupby("date").agg(heads=("head_t","size"),resolved_heads=("resolved","count"))
    daily=daily.join(counts,on="date")
    intervals=pd.DataFrame([{"treatment":k,**bounds(daily.set_index("date_id")[k])} for k in names[:3]])
    levels=[]
    for label,sub in periods(daily):
        levels.append({"period":label,"selected_days":len(sub),"resolved_days":int(sub.resolved.count()),
            "heads":int(sub.heads.sum()),"resolved_heads":int(sub.resolved_heads.sum()),
            **{name:sub[name].mean() for name in names}})
    return daily,intervals,pd.DataFrame(levels)


def controls_and_grid(book,grid):
    selected,overlap,raw,coverage=[],[],[],[]
    for label,sub in periods(book):
        for m in METHODS:
            selected.append({"period":label,"method":m,**performance(sub,m)})
        for j,m in enumerate(METHODS):
            for n in METHODS[j+1:]:
                both=int((sub[m]&sub[n]).sum())
                overlap.append({"period":label,"method_a":m,"method_b":n,"both":both,
                                "a_only":int(sub[m].sum())-both,"b_only":int(sub[n].sum())-both})
        for state in ["notify","start_suppressed","continuation"]:
            g=sub[sub.state==state]
            raw.append({"period":label,"state":state,"clocks":len(g),"graded":int(g.event.count()),
                        "hits":int(g.event.sum()),"false":int(g.event.eq(0).sum()),"unknown":int(g.event.isna().sum())})
        g=grid if label=="all" else grid[grid.year==int(label)]
        active=g.covering_notification.notna()
        known=g.event.notna()
        yes=g.event.eq(1)
        no=g.event.eq(0)
        coverage.append({"period":label,"sessions":g.date.nunique(),"grid_starts":len(g),"covered":int(active.sum()),
              "graded":int(known.sum()),"events":int(yes.sum()),"covered_events":int((active&yes).sum()),
              "missed_events":int((~active&yes).sum()),"covered_nonevents":int((active&no).sum()),
              "uncovered_nonevents":int((~active&no).sum()),"covered_unknown":int((active&~known).sum()),
              "uncovered_unknown":int((~active&~known).sum()),"event_coverage":ratio((yes&active).sum(),yes.sum())})
    return [pd.DataFrame(v) for v in [selected,overlap,raw,coverage]]


def fixtures():
    # Two cases with missing head or unsupported control; every bound is hand-computed.
    f=pd.DataFrame({"date":["A"]*3+["B"]*2,"year":[2022]*5,"date_id":[19004]*3+[19032]*2,"band":0,"slot":0,
        "t":[10,15,20,100,105],"grouped":[True,False,False,True,False],"event":[1.,0.,np.nan,np.nan,1.],
        "simple":[.7,.2,np.nan,.4,.8],"additive":.8})
    links=pd.DataFrame({"head_t":[10,10,100],"control_t":[15,20,105]})
    h=paired_heads(f,links)
    np.testing.assert_allclose(h.resolved,[.5,np.nan],equal_nan=True)
    np.testing.assert_allclose(h.adverse,[-.1,-.6],atol=1e-15)
    np.testing.assert_allclose(h.favorable,[.9,.4],atol=1e-15)
    _,i,_=timing(h)
    v=i.set_index("treatment").estimate
    np.testing.assert_allclose(v.loc[["resolved","adverse","favorable"]],[.5,-.35,.65],atol=1e-15)


def grade():
    verify("NOTIFICATION_LOCK.json")
    verify("PREGRADING_SUPPORT.json")
    d=pd.read_parquet(ROOT/"DECISIONS.parquet")
    # The only use of target observations begins after the new ledger was sealed.
    target=pd.read_parquet(source("SETTLEMENT.parquet"),columns=["date","t","fill","exit","mature","event"])
    book=d.merge(target,on=["date","t","fill","exit","mature"],how="left",validate="one_to_one",indicator=True)
    assert book._merge.eq("both").all() and len(book)==len(target) and book.event.dropna().isin([0.,1.]).all()
    grid=pd.read_parquet(ROOT/"REFERENCE_GRID.parquet").merge(book[["t","event"]],on="t",validate="one_to_one")
    links=pd.read_parquet(ROOT/"MATCHES.parquet")
    head=paired_heads(book,links)
    daily,interval,levels=timing(head)
    counts,overlap,raw,coverage=controls_and_grid(book,grid)
    flow=book.groupby(["date","date_id","year"],as_index=False).agg(scheduled=("t","size"),supported=("feature_supported","sum"),
         **{m:(m,"sum") for m in METHODS},starts_after_gap=("start_after_gap","sum"))
    flow=flow.merge(daily[["date","resolved_heads"]],how="left",on="date",validate="one_to_one")
    flow["resolved_heads"]=flow.resolved_heads.fillna(0).astype(int)
    for name,frame in [("ALERT_COUNTS.csv",counts),("SELECTED_OVERLAP.csv",overlap),("RAW_FLAG_ACCOUNTING.csv",raw),
                       ("GRID_COVERAGE.csv",coverage),("DAILY_FLOW.csv",flow),("DAILY_TIMING.csv",daily),
                       ("TIMING_INTERVALS.csv",interval),("TIMING_LEVELS.csv",levels)]:
        csv(name,frame)
    parquet("HEAD_CONTRASTS.parquet",head)
    selected=counts[(counts.period=="all")&(counts.method=="grouped")].iloc[0]
    adverse=interval.set_index("treatment").loc["adverse"]
    burden=bool(selected.alerts_per_session<=4)
    presence=bool(selected.share_days_active>=.5)
    quality=bool(adverse.low>0)
    decision="advance_to_prospective_alert_validation" if (burden and presence and quality) else "do_not_advance_grouping_rule"
    seal("RESULTS_LOCK.json",["NOTIFICATION_LOCK.json","PREGRADING_SUPPORT.json","HEAD_CONTRASTS.parquet","ALERT_COUNTS.csv","SELECTED_OVERLAP.csv",
         "RAW_FLAG_ACCOUNTING.csv","GRID_COVERAGE.csv","DAILY_FLOW.csv","DAILY_TIMING.csv","TIMING_INTERVALS.csv","TIMING_LEVELS.csv"],
         disposition=decision,mean_at_most_four=burden,active_at_least_half_sessions=presence,adverse_interval_positive=quality,
         prices_reopened=0,new_fits=0,new_labels_created=0,price_reserve_sealed_from="2024-01-01")
    print(decision, "selected",int(selected.selected),"adverse",adverse[["estimate","low","high"]].tolist())


if __name__=="__main__":
    if sys.argv[1:]==["fixture"]:
        fixtures()
        print("timing and missing-residual fixtures passed")
    elif sys.argv[1:]==["grade"]:
        grade()
    else:
        raise SystemExit("Use fixture or grade.")
