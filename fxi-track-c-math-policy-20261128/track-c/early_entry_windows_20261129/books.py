"""Settle causal calls on a single-position book and form paired calendar-day comparisons."""
import sys
import common as c
import numpy as np
import pandas as pd
import ledger as legacy

POLICIES=("full","price","restricted","coin","value_only")
CONTROLS=("cash","price","original")


def select(rows):
    rows=rows.sort_values(["date_id","t"]).reset_index(drop=True)
    active=np.zeros(len(rows),bool)
    last_day=-1;free=-1
    for i,(day,t,end) in enumerate(rows[["date_id","t","exit_i"]].itertuples(index=False,name=None)):
        if day!=last_day: free=-1;last_day=day
        if t>free:
            assert np.isfinite(end) and end>=t
            active[i]=True;free=end
    rows["selected"]=active
    return rows


def original(m,fr,days,phase):
    f=pd.read_parquet(c.bound(f"CALL_{m}_{fr}.parquet"))
    f=f[f.date_id.isin(days.date_id)].sort_values("decision").reset_index(drop=True)
    pre="PRIOR" if phase=="gate" else "FORWARD"
    y=pd.read_parquet(c.bound(f"{pre}_{m}_{fr}.parquet"))
    runs=legacy.compile_book(f, f.structure.to_numpy(), legacy.arrays(f,y))
    runs["t"]=runs.decision-runs.open_minute
    runs["action_t"]=runs.action_decision_i
    runs["exit_i"]=runs.release_i
    runs["lo25"]=runs.clean_lo_025.where(runs.status.isin([1,2]),0.).where(runs.adr.notna())
    runs["hi25"]=runs.clean_hi_025.where(runs.status.isin([1,2]),runs.status.isin([3,4]).astype(float)).where(runs.adr.notna())
    runs["first25"]=runs.clean_first_025
    runs["sided_gross"]=runs.gross
    runs["mid_gross"]=np.where(runs.status==0,0.,np.nan)
    runs["held_now_i"]=runs.exit_now_i;runs["held_one_i"]=runs.exit_one_i
    runs["standing_low"]=runs.standing_lo;runs["standing_high"]=runs.standing_hi
    runs["native_risk_ratio"]=np.nan
    return runs


def unknowns(book):
    bad=book[book.selected&book.net.isna()]
    ids=set()
    for r in bad.itertuples():
        if r.action_t>=0 and np.isfinite(r.stop_px):
            ids.add((r.date_id,r.action_t,r.side,float(r.stop_px).hex()))
        else:
            ids.add((r.date_id,r.t,r.side,"pending",getattr(r,"pid",None),getattr(r,"route_id",None)))
    return ids


def daily(book,days):
    ix=days.set_index("date_id")[["year","adr"]].copy()
    issued=book[book.selected]
    g=issued.groupby("date_id")
    ix["known"]=g.net.sum();ix["unknown"]=g.net.apply(lambda z:z.isna().sum())
    ix["orders"]=g.size();ix["priced"]=g.status.apply(lambda z:(z==1).sum())
    ix["stress"]=g.stress.sum()
    ix[["known","unknown","orders","priced","stress"]]=ix[["known","unknown","orders","priced","stress"]].fillna(0)
    return ix.reset_index()


def metrics(part):
    priced=part[part.status.eq(1)]
    resolved=part.net.dropna();win=priced.net[priced.net>0];lost=priced.net[priced.net<0]
    good=part.lo25.eq(1);bad=part.hi25.eq(0)
    return dict(instructions=len(part),nonfills=int(part.status.eq(0).sum()),priced=len(priced),
        unresolved=int(part.net.isna().sum()),missing_entry=int(part.status.isin([3,4]).sum()),
        missing_exit=int(part.status.eq(2).sum()),clean_yes=int(good.sum()),clean_no=int(bad.sum()),
        clean_uncertain=int((part.hi25.gt(part.lo25)).sum()),clean_unscaled=int(part.lo25.isna().sum()),
        clean_yes_exit_missing=int((good&part.net.isna()).sum()),positive_clean=int((good&part.net.gt(0)).sum()),
        clean_days=int(part.loc[good,"date_id"].nunique()),positive_clean_days=int(part.loc[good&part.net.gt(0),"date_id"].nunique()),
        known_total=resolved.sum(),stress_total=part.stress.sum(),gross_mid=priced.mid_gross.sum(min_count=1),
        gross_sided=priced.sided_gross.sum(min_count=1),normal_fees=(priced.sided_gross-priced.net).sum(min_count=1),
        spread_slippage=(priced.mid_gross-priced.sided_gross).sum(min_count=1),mean_bps_per_priced=priced.net.mean(),
        win_rate=priced.net.gt(0).mean(),mean_winner_bps=win.mean(),mean_loser_bps=lost.mean(),mean_R=priced.net_r.mean(),
        p05_R=priced.net_r.quantile(.05),median_minutes=(priced.exit_i-priced.entry_i).median(),
        standing_lower_total=part.standing_low.sum(),standing_upper_total=part.standing_high.sum(),
        standing_unpriced=int(part.standing_low.isna().sum()))


def influence(days,values,first,last):
    first=pd.Timestamp(first);start=(first-pd.Timedelta(days=first.weekday())).to_datetime64().astype("datetime64[D]").astype(int)
    stop=np.datetime64(last,"D").astype(int);count=(stop-start)//28+1
    group=(np.asarray(days)-start)//28
    assert len(group) and group.min()>=0 and group.max()<count
    n=np.bincount(group,minlength=count)
    meansum=np.bincount(group,weights=values,minlength=count)
    mean=float(np.mean(values));used=int((n>0).sum())
    inf=(meansum-mean*n)/len(values)*np.sqrt(used/(used-1))
    return mean,inf,used


def intervals(raw,inf):
    x=np.stack(inf);sigma=np.linalg.norm(x,axis=1)
    u=np.divide(x,sigma[:,None],out=np.zeros_like(x),where=sigma[:,None]>1e-14)
    rng=np.random.default_rng(291129)
    mx=np.concatenate([np.abs(rng.choice([-1.,1.],size=(512,x.shape[1]))@u.T).max(axis=1) for _ in range(16)])
    critical=float(np.quantile(mx,.95,method="higher"))
    out=pd.DataFrame(raw);out["se"]=sigma;out["lower"]=out.gain-critical*sigma;out["upper"]=out.gain+critical*sigma
    out["half_width"]=critical*sigma
    return out,critical


def build_cell(m,fr,phase):
    days=c.roster(m,phase)
    if phase=="gate":days=days[days.date_id<c.cutoff(2017)]
    if phase=="train":days=days[days.date_id<c.cutoff(2016)]
    prefix="FORWARD" if phase=="forward" else "PRIOR"
    calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
    calls=calls[calls.date_id.isin(days.date_id)]
    lab=pd.read_parquet(c.ROOT/f"{prefix}_{m}_{fr}.parquet")
    lab=lab[lab.date_id.isin(days.date_id)]
    books={};economics=[];daily_rows=[]
    for pol in POLICIES:
        issued=calls.loc[calls[pol]!=0,["date_id","year","t",pol,"adr","risk_long","risk_short"]].rename(columns={pol:"side"})
        issued["native_risk_ratio"]=np.where(issued.side==1,issued.risk_long,issued.risk_short)
        tr=issued.merge(lab,on=c.KEY+["year"],how="left",validate="one_to_one")
        assert tr.status.notna().all() and tr.status.ge(0).all()
        tr["action_t"]=tr.t
        books[pol]=select(tr)
    if phase!="train":books["original"]=original(m,fr,days,phase)
    series={}
    for pol,book in books.items():
        book["policy"]=pol
        base=book[book.selected]
        series[pol]=daily(book,days)
        daily_rows.append(series[pol].assign(market=m,frame=fr,policy=pol,phase=phase))
        for accounting,part in (("one_position",base),("all_signals",book)):
            for side,subset in (("both",part),("long",part[part.side==1]),("short",part[part.side==-1])):
                economics.append(dict(market=m,frame=fr,phase=phase,policy=pol,accounting=accounting,side=side,
                    period="all",sessions=len(days),**metrics(subset)))
            for year,ds in days.groupby("year"):
                economics.append(dict(market=m,frame=fr,phase=phase,policy=pol,accounting=accounting,side="both",
                    period=str(year),sessions=len(ds),**metrics(part[part.year==year])))
        if pol=="full":
            table=book.copy()
            table["frame"]=fr;table["market"]=m
            c.save_frame(c.ROOT/f"ORDERS_{phase}_{m}_{fr}.parquet",table)
    summary=pd.concat(daily_rows,ignore_index=True)
    c.save_frame(c.ROOT/f"DAILY_{phase}_{m}_{fr}.parquet",summary)
    c.save_csv(c.ROOT/f"ECON_{phase}_{m}_{fr}.csv",pd.DataFrame(economics))
    if phase=="train":return [],[],[]
    rows=[];inf=[];decomp=[]
    main=series["full"]
    a=unknowns(books["full"]); q=books["full"]
    priced=q[q.selected&q.status.eq(1)]
    weeks=pd.to_datetime(priced.date_id,unit="D").dt.strftime("%G-%V").nunique()
    for control in ("cash","price","original","restricted","coin","value_only"):
        cash=control=="cash"
        ref=main.assign(known=0.,orders=0,unknown=0) if cash else series[control]
        delta=main.known-ref.known
        ua=set() if cash else unknowns(books[control])
        for label,mask in (("all",np.ones(len(main),bool)),("adr_supported",main.adr.notna()),("adr_missing",main.adr.isna()),
            ("both_active",(main.orders>0)&(ref.orders>0)),("full_only",(main.orders>0)&(ref.orders==0)),
            ("control_only",(main.orders==0)&(ref.orders>0)),("neither_active",(main.orders==0)&(ref.orders==0))):
            decomp.append(dict(market=m,frame=fr,phase=phase,control=control,domain=label,
                dates=int(np.sum(mask)),gain_total=delta[mask].sum(),gain_per_eligible=delta[mask].sum()/len(days),
                gain_per_subgroup=delta[mask].mean()))
        if control not in (( "cash","price") if phase=="gate" else CONTROLS):continue
        first,last=("2017-01-01","2017-12-31") if phase=="gate" else ("2018-01-01",c.old.LAST)
        g,i,used=influence(days.date_id,delta,first,last)
        missing=len(a.symmetric_difference(ua))
        annual={str(y):float(delta[main.year==y].mean()) for y in main.year.unique()}
        rows.append(dict(market=m,frame=fr,control=control,gain=g,sessions=len(days),priced=len(priced),weeks=weeks,
              blocks=used,unknown_full=len(a),unknown_differences=missing,stress_net=main.stress.mean(),
              missing_bps_to_erase=(-g*len(days)/missing if missing else np.nan),
              positive_years=sum(val>0 for val in annual.values()),**annual))
        inf.append(i)
    return rows,inf,decomp


def main(phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    rows=[];inf=[];components=[]
    for m in c.MARKETS:
        c.verify(f"CALL_SEAL_{m}.json")
        for fr in c.FRAMES:
            a,b,d=build_cell(m,fr,phase)
            rows.extend(a);inf.extend(b);components.extend(d)
    if phase=="train":return
    tab,crit=intervals(rows,inf)
    c.save_csv(c.ROOT/f"CONTRASTS_{phase}.csv",tab)
    c.save_csv(c.ROOT/f"DAY_COMPONENTS_{phase}.csv",pd.DataFrame(components))
    result={}
    for (m,fr),g in tab.groupby(["market","frame"]):
        passed=(g.lower.gt(0)&g.priced.ge(20)&g.weeks.ge(10)&g.unknown_differences.eq(0)&g.unknown_full.eq(0)).all()
        if phase=="forward":passed=passed and g.positive_years.ge(3).all() and g.stress_net.gt(0).all()
        result[f"{m}_{fr}"]=bool(passed)
    c.save(c.ROOT/f"DECISION_{phase}.json",dict(phase=phase,passed=result,critical=crit,comparisons=len(tab)))
    print(phase,result,flush=True)


if __name__=="__main__":main(sys.argv[1])
