"""Independent audit using runs over observed flags, integer clocks and scalar score bounds."""
from datetime import date
from itertools import groupby
import math
import numpy as np
import pandas as pd
from records import ROOT, FREEZE, SETTINGS_SHA, source, read, check, verify, seal, METHODS


def tab(name):
    return pd.read_csv(ROOT/name,float_precision="round_trip")


def same(x,y,tol=1.5e-13):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=True)


def choose(ordered):
    kept=[]
    for t in ordered:
        if not kept or t>kept[-1]+32:
            kept.append(t)
    return set(kept)


def batches(rows,name,threshold):
    known=[i for i,row in enumerate(rows) if row.feature_supported]
    high=lambda i:getattr(rows[i],name)>=threshold
    runs=[]
    for active,batch in groupby(known,key=high):
        if active:
            runs.append(list(batch))
    starts=[rows[run[0]].t for run in runs]
    return runs,choose(starts),choose(sorted(rows[i].t for i in known if high(i)))


def times(datestr):
    day=pd.Timestamp(datestr+" 09:35").tz_localize("America/New_York")
    first=int(day.timestamp()//60)
    return list(range(first,first+351,5))


def audit_selections(book,decisions,matches,grid,cut):
    receipt={"dates":0,"clocks":0,"primary":0,"compared_control_rows":0,"grid":0,"starts_after_a_gap":0}
    counts=[]
    heads=[]
    gset=[]
    z=decisions.set_index("t",verify_integrity=True)
    checked_grid=grid.set_index("t",verify_integrity=True)
    checked_matches=matches.groupby("head_t").control_t.apply(list).to_dict()
    for day,frame in book.groupby("date"):
        rows=list(frame.sort_values("t").itertuples(index=False))
        universe=times(day)
        assert universe==[row.t for row in rows]
        starts,chosen,throttle=batches(rows,"additive",cut["additive"])
        _,simple,_=batches(rows,"simple",cut["simple"])
        raw={row.t for row in rows if row.feature_supported and row.additive>=cut["additive"]}
        expected={"raw":raw,"grouped":chosen,"cooldown":throttle,"simple_grouped":simple}
        for name,ex in expected.items():
            assert set(z.loc[universe].index[z.loc[universe,name]])==ex
        labels={t:"low" if rows[i].feature_supported else "missing" for i,t in enumerate(universe)}
        run_ids={}
        gap=set()
        for j,seq in enumerate(starts,1):
            for k,i in enumerate(seq):
                t=universe[i]
                run_ids[t]=j
                labels[t]=("notify" if t in chosen else "start_suppressed") if k==0 else "continuation"
                if k==0 and i and not rows[i-1].feature_supported:
                    gap.add(t)
        v=z.loc[universe]
        assert dict(zip(universe,v.state))==labels and set(v.index[v.start_after_gap])==gap
        assert v.run.dropna().astype(int).to_dict()==run_ids
        receipt["starts_after_a_gap"]+=len(gap)
        for t in sorted(chosen):
            first=universe[0]+(t-universe[0])//30*30
            neighbors=[x for x in universe if first<=x<first+30 and x!=t]
            assert neighbors==checked_matches[t]
            heads.append((day,t,neighbors))
            receipt["compared_control_rows"]+=len(neighbors)
        for g in range(universe[0],universe[-1]+1,35):
            active=[t for t in chosen if 0<=g-t<=25]
            assert len(active)<=1
            val=checked_grid.loc[g,"covering_notification"]
            assert (pd.isna(val) and not active) or (len(active)==1 and active[0]==val)
            gset.append((day,g,bool(active)))
            receipt["grid"]+=1
        counts.append((day,expected))
        receipt["primary"]+=len(chosen)
        receipt["dates"]+=1
        receipt["clocks"]+=len(universe)
    assert receipt["compared_control_rows"]==len(matches) and receipt["grid"]==len(grid)
    return receipt,counts,heads,gset


def score_tuple(y,p):
    if pd.isna(p):
        return (None,-1.,1.)
    if pd.isna(y):
        return (None,-p,1.-p)
    return (y-p,y-p,y-p)


def score_heads(sourcebook,heads):
    b=sourcebook.set_index("t")
    data=[]
    for day,t,neighbors in heads:
        hy=b.at[t,"event"]
        hp=b.at[t,"simple"]
        rh,lh,uh=score_tuple(hy,hp)
        obs=[(b.at[j,"event"],b.at[j,"simple"]) for j in neighbors]
        scores=[score_tuple(y,p) for y,p in obs]
        solved=[r[0] for r in scores if r[0] is not None]
        d=rh-sum(solved)/len(solved) if rh is not None and solved else np.nan
        low=lh-sum(c[2] for c in scores)/len(scores)
        high=uh-sum(c[1] for c in scores)/len(scores)
        operands=[(y,p) for y,p in obs if np.isfinite(y) and np.isfinite(p)]
        raw=hy-sum(y for y,p in operands)/len(operands) if np.isfinite(d) else np.nan
        data.append((day,t,d,low,high,raw,len(operands),len(neighbors)))
    return pd.DataFrame(data,columns=["date","head_t","resolved","adverse","favorable","raw_gain","known_controls","total_controls"])


def interval(series):
    daily=series.groupby(level=0).mean().dropna()
    anchor=date(2021,12,27)
    blockid=np.array([(date.fromisoformat(d)-anchor).days//28 for d in daily.index])
    nblocks=1+(date(2023,12,31)-anchor).days//28
    used=len(set(blockid))
    mean=sum(daily)/len(daily)
    q=np.array([sum((v-mean) for v,i in zip(daily,blockid,strict=True) if i==k) for k in range(nblocks)])
    q*=math.sqrt(used/(used-1))/len(daily)
    se=math.sqrt(sum(v*v for v in q))
    rng=np.random.default_rng(291129)
    z=np.abs(rng.choice(np.array([-1.,1.]),size=(8192,nblocks))@(q/se)) if se>0 else np.zeros(8192)
    critical=sorted(z)[math.ceil((len(z)-1)*.95)]
    return [len(daily),used,mean,se,critical,mean-se*critical,mean+se*critical]


def audit_stats(book,count_sets,grid_sets):
    reported=tab("ALERT_COUNTS.csv").set_index(["period","method"])
    parent=pd.read_csv(source("ALERTS.csv"),float_precision="round_trip")
    grid=tab("GRID_COVERAGE.csv").set_index("period")
    raw_results=tab("RAW_FLAG_ACCOUNTING.csv")
    flow=tab("DAILY_FLOW.csv").set_index("date")
    market=book.set_index("t",verify_integrity=True)
    for d,sets in count_sets:
        for m in METHODS:
            assert flow.at[d,m]==len(sets[m])
    for period in ["all","2022","2023"]:
        keep=lambda d:period=="all" or d.startswith(period)
        rows=[(d,ss) for d,ss in count_sets if keep(d)]
        for m in METHODS:
            sel=[t for _,ss in rows for t in sorted(ss[m])]
            nday=np.array([len(ss[m]) for _,ss in rows])
            outcomes=market.event.reindex(sel)
            solved=outcomes.dropna()
            reported_row=reported.loc[(period,m)]
            same([len(sel),len(rows),sum(nday>0),np.quantile(nday,.9,method="higher"),solved.sum(),solved.eq(0).sum(),
                  len(sel)-len(solved),solved.mean(),nday.mean(),solved.eq(0).sum()/len(nday)],
                 reported_row[["selected","sessions","selected_days","count_p90","hits","false","unknown","hit_rate","alerts_per_session","false_per_session"]])
        prior=parent[(parent.period==period)&(parent.method=="additive")].iloc[0]
        rr=reported.loc[(period,"raw")]
        same([rr.selected,rr.hits,rr.false,rr.unknown,rr.hit_rate,rr.alerts_per_session],
             [prior.alerts,prior.hits,prior.false_alerts,prior.alert_unknown,prior.precision,prior.alerts_per_session])
        states=raw_results[raw_results.period==period]
        same([states.clocks.sum(),states.graded.sum(),states.hits.sum(),states.unknown.sum()],
             [rr.selected,rr.graded,rr.hits,rr.unknown])
        check_grid=pd.DataFrame([(market.at[g,"event"],yes) for d,g,yes in grid_sets if keep(d)],columns=["y","active"])
        a,y=check_grid.active,check_grid.y
        g=grid.loc[period]
        same([len(y),int(a.sum()),int((a&y.eq(1)).sum()),int((~a&y.eq(1)).sum()),int((a&y.eq(0)).sum()),
              int((~a&y.eq(0)).sum()),int((a&y.isna()).sum()),int((~a&y.isna()).sum())],
             g[["grid_starts","covered","covered_events","missed_events","covered_nonevents","uncovered_nonevents","covered_unknown","uncovered_unknown"]])
    return len(reported)


def run():
    locks=["DESIGN_LOCK.json","NOTIFICATION_LOCK.json","RESULTS_LOCK.json"]
    receipts=[verify(n) for n in locks]
    stamps=[pd.Timestamp(x["utc"]) for x in receipts]
    assert stamps[0]<stamps[1]<stamps[2]
    check(FREEZE,SETTINGS_SHA)
    book=pd.read_parquet(source("FORECASTS.parquet"),columns=["date","year","t","feature_supported","additive","simple"])
    targets=pd.read_parquet(source("SETTLEMENT.parquet"),columns=["t","event"])
    assert book.date.between("2022-01-01","2023-12-31").all() and len(book)==len(targets)
    book=book.merge(targets,on="t",validate="one_to_one")
    assert len(book)==35074
    receipt,sets,heads,grid=audit_selections(book,pd.read_parquet(ROOT/"DECISIONS.parquet"),
       pd.read_parquet(ROOT/"MATCHES.parquet"),pd.read_parquet(ROOT/"REFERENCE_GRID.parquet"),read(FREEZE)["alert_boundaries"])
    ret=score_heads(book,heads)
    primary=pd.read_parquet(ROOT/"HEAD_CONTRASTS.parquet").set_index("head_t").sort_index()
    checkrows=ret.set_index("head_t").sort_index()
    assert list(primary.index)==list(checkrows.index)
    for k in ("resolved","adverse","favorable","raw_gain","known_controls","total_controls"):
        same(checkrows[k],primary[k])
    rows=tab("TIMING_INTERVALS.csv").set_index("treatment")
    for k in ("resolved","adverse","favorable"):
        same(interval(ret.set_index("date")[k]),rows.loc[k,["days","blocks","estimate","se","critical","low","high"]])
    n=audit_stats(book,sets,grid)
    seal("VERIFICATION.json",["verify_groups.py",*locks],result="PASS",independent_run_and_clock_reconstruction=receipt,
         head_contrasts_recomputed=len(ret),intervals_recomputed=len(rows),method_periods_checked=n,
         observed_years=sorted(book.year.unique().astype(int).tolist()),raw_totals_replicated_from_parent=True,
         later_price_payloads_opened=0)
    print("Independent verification passed",receipt)


if __name__=="__main__":
    run()
