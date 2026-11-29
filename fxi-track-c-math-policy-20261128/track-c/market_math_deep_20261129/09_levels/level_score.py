"""Three-way ambiguity-aware scores, all-session books, and action readback."""
import level_data as d
import level_models as m
import numpy as np
import pandas as pd
from numba import njit

PROB_PAIRS=(("named","continuous","all_visits"),("named","price","all_visits"),
            ("continuous","context","all_visits"),("context","price","all_visits"),
            ("named","logistic","all_visits"),("matched","shifted","distance_matched"),
            ("matched","shifted","both_touched_same_rearm"))
ECON_PAIRS=(("named","cash"),("named","price"),("named","continuous"),("continuous","context"),
            ("context","price"),("matched","shifted"))
STATUS=["no_opportunity","pass","position_blocked","missing_entry","missing_exit","priced"]


def phase_rows(x,phase):
    mask=(x.year==2017)&(x.date_id<d.c.cutoff(2017)) if phase=="gate" else x.year>=2018
    return x.loc[mask]


def pcols(name):
    return [f"{name}_p{i}" for i in range(3)]


def brier_terms(y,p):
    outcome=y.eqmask.fillna(0).to_numpy(int)
    feasible=(outcome[:,None] & np.array([1,2,4]))!=0
    known=y.entry.notna().to_numpy()&(outcome>0)&np.isfinite(p).all(axis=1)
    loss=1.+(p*p).sum(1)[:,None]-2*p
    return loss,feasible,known


def fit_rows(g, info, label):
    out=[]
    for arm in m.FIELDS:
        p=g[pcols(arm)].to_numpy(float)
        losses,feasible,possible=brier_terms(g,p)
        resolved=possible&(feasible.sum(1)==1)
        x=pd.Series(np.where(resolved,(losses*feasible).sum(1),np.nan),index=g.date_id)
        counts={
            "eligible_visits":len(g),"forecast_concrete":int(np.isfinite(p).all(axis=1).sum()),
            "fills":int(g.entry.notna().sum()),"feasible_forecasts":int(possible.sum()),
            "resolved_forecasts":int(resolved.sum()),"ambiguous_forecasts":int((possible&~resolved).sum()),
            "through_resolved":int((resolved & feasible[:,0]).sum()),
            "bounce_resolved":int((resolved & feasible[:,1]).sum()),
            "neither_resolved":int((resolved & feasible[:,2]).sum()),
            "daily_macro_brier":x.groupby(level=0).mean().mean(),
        }
        out.append({**info,**label,"arm":arm,**counts})
    return out


def probability_score(visit, info):
    totals,meta,carry=[],[],[]
    all_p=pcols("all")
    extra=[("price","all","all_visits")] if set(all_p)<=set(visit.columns) else []
    for phase in ("gate","forward"):
        g=phase_rows(visit,phase)
        here={**info,"phase":phase}
        totals.extend(fit_rows(g,here,{"family":"all","year":"all"}))
        for year,z in g.groupby("year"):
            totals.extend(fit_rows(z,here,{"family":"all","year":int(year)}))
        for family,z in g.groupby("family"):
            totals.extend(fit_rows(z,here,{"family":d.FAMILIES[family],"year":"all"}))
        for test,base,population in (*PROB_PAIRS,*extra):
            rows=g[g.strict_match] if population=="both_touched_same_rearm" else (g[g.has_match] if population=="distance_matched" else g)
            a,mask,aok=brier_terms(rows,rows[pcols(test)].to_numpy())
            b,_,bok=brier_terms(rows,rows[pcols(base)].to_numpy())
            valid=aok&bok
            resolved=valid&(mask.sum(1)==1)
            gain=b-a
            hi=np.max(np.where(mask,gain,-np.inf),axis=1)
            lo=np.min(np.where(mask,gain,np.inf),axis=1)
            config={
                **here,"test":test,"base":base,"population":population,"eligible_visits":len(rows),
                "paired_feasible":int(valid.sum()),"paired_resolved":int(resolved.sum()),
                "paired_ambiguous":int((valid&~resolved).sum()),
                "pessimistic_point":pd.Series(lo[valid],index=rows.date_id[valid]).groupby(level=0).mean().mean(),
                "optimistic_point":pd.Series(hi[valid],index=rows.date_id[valid]).groupby(level=0).mean().mean(),
            }
            for key,mask_,val in (("resolved_brier",resolved,(gain*mask).sum(1)),("pessimistic_brier",valid,lo)):
                counterpart=pd.Series(val[mask_],index=rows.date_id[mask_]).groupby(level=0).mean()
                meta.append({**config,"statistic":key,"contrast_family":"probability"})
                carry.append(counterpart)
    return totals,meta,carry


@njit
def reserve(date,t,flat,present,side,entries,release,net,stress):
    n=len(side)
    status=np.zeros(n,np.int8)
    value=np.zeros(n)
    adverse=np.zeros(n)
    last,free=-1,-1
    for i in range(n):
        if date[i]!=last:
            free=-1
            last=date[i]
        if not present[i]:
            continue
        pick=side[i]
        if pick==0:
            status[i]=1
            continue
        if t[i]<=free:
            status[i]=2
            continue
        j=i*2 + (pick==-1)
        value[i],adverse[i]=net[j],stress[j]
        if np.isfinite(net[j]):
            status[i]=5
            free=release[j]
        else:
            status[i]=4 if np.isfinite(entries[j]) else 3
            free=flat[i]
    return status,value,adverse


def decision(toward,fade,side):
    return np.where(toward>np.maximum(0.,fade),side,np.where(fade>np.maximum(0.,toward),-side,0)).astype("int8")


def book_axis(market,frame,phase,clock,visits,outcomes,whole):
    x=phase_rows(clock,phase)[["date_id","t","year","utc","flat","priced_prefix"]].copy().reset_index(drop=True)
    y=outcomes[outcomes.date_id.isin(x.date_id)]
    assert np.array_equal(y.date_id.to_numpy()[::2],x.date_id) and np.array_equal(y.t.to_numpy()[::2],x.t)
    assert (y.side.to_numpy()[::2]==1).all() and (y.side.to_numpy()[1::2]==-1).all()
    taken=phase_rows(visits,phase)
    focal=x[d.KEY].merge(taken[taken.focal],on=d.KEY,how="left",validate="one_to_one")
    x["focal_visit"]=focal.focal.eq(True)
    x["matched_focal"]=focal.has_match.eq(True)
    x["net_long"],x["net_short"]=y.net.to_numpy()[::2],y.net.to_numpy()[1::2]
    x["exit_long"],x["exit_short"]=y.exit_i.to_numpy()[::2],y.exit_i.to_numpy()[1::2]
    x["entry_long"],x["entry_short"]=y.entry.to_numpy()[::2],y.entry.to_numpy()[1::2]
    families=[*m.NET,"cash"]
    if frame==15:
        home=phase_rows(whole,phase)
        assert np.array_equal(home.date_id.to_numpy()[::2],x.date_id)
        families+=["all","all_at_visit"]
    for arm in families:
        if arm=="all":
            raw=home.all_v.to_numpy()
            toward,fade,side=raw[::2],raw[1::2],np.ones(len(x),np.int8)
            present=x.priced_prefix.to_numpy()
        elif arm=="cash":
            toward,fade,side=np.zeros(len(x)),np.zeros(len(x)),np.ones(len(x),np.int8)
            present=np.ones(len(x),bool)
        else:
            prediction="all" if arm=="all_at_visit" else arm
            toward=focal[f"{prediction}_toward_v"].to_numpy()
            fade=focal[f"{prediction}_fade_v"].to_numpy()
            side=focal.side.fillna(0).to_numpy(np.int8)
            present=x.matched_focal.to_numpy() if arm in ("matched","shifted") else x.focal_visit.to_numpy()
        economic=decision(toward,fade,side)
        assert not np.any((~present)&(economic!=0))
        state,raw,cost=reserve(x.date_id.to_numpy(),x.t.to_numpy(),x.flat.to_numpy(),present,economic,
                               y.entry.to_numpy(),y.exit_i.to_numpy(),y.net.to_numpy(),y.stress.to_numpy())
        x[f"{arm}_action"],x[f"{arm}_status"],x[f"{arm}_net"],x[f"{arm}_stress"]=economic,state,raw,cost
    return x,families


def by_year(x):
    yield "all",x
    yield from x.groupby("year")


def summarize_book(book,arms,info):
    stats,meta,series=[],[],[]
    for arm in arms:
        for yr,x in by_year(book):
            status=x[f"{arm}_status"]
            action=x[f"{arm}_action"]
            tally=x[f"{arm}_net"].groupby(x.date_id).sum()
            quiet=x.assign(active=status>=3).groupby("date_id").active.sum().eq(0).sum()
            stats.append({**info,"year":yr,"arm":arm,"scheduled_clocks":len(x),"scheduled_days":len(tally),
                          "quiet_days":int(quiet),"focal_visit_clocks":int(x.focal_visit.sum()),
                          "paired_focal_clocks":int(x.matched_focal.sum()),
                          "long_calls":int(action.eq(1).sum()),"short_calls":int(action.eq(-1).sum()),
                          **{name:int(status.eq(i).sum()) for i,name in enumerate(STATUS)},
                          "known_net_bps_per_session":float(tally.mean()),"known_net_total_bps":float(tally.sum()),
                          "stressed_net_bps_per_session":float(x[f"{arm}_stress"].groupby(x.date_id).sum().mean())})
    additions=[("all_at_visit","price"),("all","cash"),("named","all")] if "all" in arms else []
    for test,base in (*ECON_PAIRS,*additions):
        af,bf=book[f"{test}_action"],book[f"{base}_action"]
        a=book[f"{test}_net"];b=book[f"{base}_net"]
        same=af.eq(bf)&book[f"{test}_status"].ge(3)&book[f"{base}_status"].ge(3)
        unresolved=~same&(a.isna()|b.isna())
        diff=(a-b).where(~same,0.)
        day=pd.DataFrame({"delta":diff,"unresolved":unresolved}).groupby(book.date_id).sum()
        labelled=day.delta.where(day.unresolved.eq(0))
        meta.append({**info,"test":test,"base":base,"contrast_family":"economics","statistic":"bps_per_session",
                     "scheduled_days":len(day),"known_paired_subtotal_bps":float(day.delta.sum()),
                     "unresolved_different_paths":int(unresolved.sum()),"unresolved_days":int(day.unresolved.gt(0).sum()),
                     "changed_intents":int(af.ne(bf).sum()),
                     "opposite_intents":int((af*bf<0).sum()),"both_actionable":int((af.ne(0)&bf.ne(0)).sum())})
        series.append(labelled)
    return stats,meta,series


def coverage(watch,clock,visit,info):
    counts=[]
    base=watch[watch.year.ge(2017)&((watch.year.ne(2017))|watch.date_id.lt(d.c.cutoff(2017)))].copy()
    tally=base.groupby(["year","family","variant","stage","contact"]).size()
    for (y,fam,variant,stage,contact), n in tally.items():
        counts.append({**info,"year":y,"level":d.FAMILIES[fam],"variation":variant,
                       "stage":d.STAGES[stage],"contact":d.TOUCHES[contact],"watches":int(n)})
    available=[]
    for year,x in clock.groupby("year"):
        v=visit[visit.year.eq(year)]
        available.append({**info,"year":year,"scheduled_clocks":len(x),"priced_prefix":int(x.priced_prefix.sum()),
                          "issued_focal_visits":int(v.focal.sum()),"issued_real_visits":len(v),
                          "shift_distance_common":int(v.has_match.sum()),"shift_strict_common":int(v.strict_match.sum()),
                          "real_visit_archived_features":int(v.archive_available.sum())})
    return counts,available


def run():
    d.verify("FORECAST_LOCK.json")
    fc,bt,cv,cc,metas,series,times=[],[],[],[],[],[],[]
    cell_seals=[]
    for market in d.c.source.MARKETS:
        d.verify(f"MARKED_{market}.json")
        for frame in d.c.FRAMES:
            name=f"{market}_{frame}"
            clock=d.load(f"CLOCKS_{name}.parquet")
            watch=d.load(f"WATCHES_{name}.parquet",d.KEY+["year","family","variant","stage","contact"])
            pay=d.load(f"OUTCOMES_{name}.parquet")
            calls=d.load(f"CALLS_{name}.parquet")
            book=d.load(f"ALL_{name}.parquet") if frame==15 else None
            v=m.join_labels(calls,pay)
            info={"market":market,"frame":frame}
            confirmed=v[v.year.ge(2018)].sort_values(["date_id","t"]).drop_duplicates(["family","stage"])
            for row in confirmed.itertuples(index=False):
                times.append({**info,"family":d.FAMILIES[row.family],"novelty":d.STAGES[row.stage],"true_level":row.line,
                              "level_known_utc_minute":row.known_at,"watch_issued_utc_minute":row.utc-frame,
                              "decision_utc_minute":row.utc,"contact_utc_minute":row.touch_minute_utc,
                              "exact_reached_utc_minute":row.exact_line_minute_utc})
            totals,xs,vs=probability_score(v,info)
            fc.extend(totals);metas.extend(xs);series.extend(vs)
            counts,available=coverage(watch,clock,v,info)
            cv.extend(counts);cc.extend(available)
            paths=[f"SCORED_{name}.parquet"]
            d.save(paths[0],v)
            for phase in ("gate","forward"):
                x,arm=book_axis(market,frame,phase,clock,v,pay,book)
                totals,xs,vs=summarize_book(x,arm,{**info,"phase":phase})
                bt.extend(totals);metas.extend(xs);series.extend(vs)
                fn=f"BOOK_{phase}_{name}.parquet";d.save(fn,x);paths.append(fn)
            seal=f"CELL_{name}.json";d.seal(seal,paths,scored_visits=len(v));cell_seals.append(seal)
            print("scored",market,frame,len(v),flush=True)
    comparisons=[]
    for phase in ("gate","forward"):
        for family in ("probability","economics"):
            valid=[(a,b) for a,b in zip(metas,series,strict=True) if a["phase"]==phase and a["contrast_family"]==family]
            names,stats=zip(*valid,strict=True)
            comparisons.append(d.c.interval_table(names,stats,phase))
    tables={"FORECAST_SCORES.csv":pd.DataFrame(fc),"BOOK_SCORES.csv":pd.DataFrame(bt),
            "WATCH_COVERAGE.csv":pd.DataFrame(cv),"CLOCK_SUPPORT.csv":pd.DataFrame(cc),
            "CONFIRMED_LEVEL_TIMES.csv":pd.DataFrame(times),"MATCHED_CONTRASTS.csv":pd.concat(comparisons,ignore_index=True)}
    for name,q in tables.items():
        d.save(name,q)
    d.seal("SCORE_LOCK.json",["FORECAST_LOCK.json",*cell_seals,*tables],holdout_reads=0)
