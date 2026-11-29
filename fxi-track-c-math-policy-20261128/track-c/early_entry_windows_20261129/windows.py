"""Reconstruct discontinuous entry windows and match original clocks to signed segments."""
import sys
import common as c
import numpy as np
import pandas as pd


def assign_legs(rows, legs, tag):
    """Map certified entry and first-passage minute into one confirmed like-signed interval."""
    f=rows.reset_index(drop=True).copy()
    f["start_i"]=-1;f["end_i"]=-1
    valid=legs[(legs.ruler=="primary")&(legs.confirmed==1)&(legs.size_px>=tag/100*legs.scale)]
    lookup={key:g.sort_values("start_i") for key,g in valid.groupby(["date_id","side"])}
    for key,inds in f.groupby(["date_id","side"],sort=False).indices.items():
        g=lookup.get(key)
        if g is None:continue
        starts=g.start_i.to_numpy(int);ends=g.end_i.to_numpy(int)
        entries=f.entry_i.to_numpy()[inds];hits=f[f"first{tag}"].to_numpy()[inds]
        i=np.searchsorted(starts,entries,side="right")-1
        selected=(i>=0)&(entries<=ends[i])&(hits<=ends[i])&(hits>=entries)
        f.loc[inds[selected],"start_i"]=starts[i[selected]]
        f.loc[inds[selected],"end_i"]=ends[i[selected]]
    return f


def make_windows(m,frame,tag,positive,parents,physical):
    f=positive if not physical else positive[positive.start_i>=0]
    keys=["date_id","side"]+(["start_i","end_i"] if physical else [])
    if not len(f):return []
    f=f.sort_values(keys+["t"]).copy()
    grp=f.groupby(keys,sort=False)
    f["run"]=(grp.t.diff().ne(frame)).cumsum()
    pmap={key:np.sort(g.t.to_numpy(int)) for key,g in parents.groupby(["date_id","side"])}
    groups=f.groupby(keys+["run"],sort=False)
    aggregate=groups.agg(first=("t","min"),last=("t","max"),bars=("t","size"),
        hypothetical_priced=("net","count"),mean_net_bps=("net","mean"),eventual_positive=("net",lambda x:x.gt(0).sum())).reset_index()
    rows=[]
    for row in aggregate.itertuples():
        first=row.first; last=row.last; assert last-first==(row.bars-1)*frame
        times=pmap.get((row.date_id,row.side),np.empty(0,int))
        if physical:times=times[(times>=row.start_i)&(times<=row.end_i)]
        inside=times[(times>=first)&(times<=last)]
        before=times[times<first];after=times[times>last]
        cat=("inside" if len(inside) else "bracketed_no_inside" if len(before) and len(after) else
             "only_before" if len(before) else "only_after" if len(after) else "no_same_side_break")
        rows.append(dict(market=m,frame=frame,tag=tag,domain="confirmed_leg" if physical else "whole_session",
            date_id=row.date_id,side=row.side,start_i=row.start_i if physical else -1,end_i=row.end_i if physical else -1,
            first_t=first,last_t=last,clocks=row.bars,span_minutes=last-first,category=cat,
            inside_breaks=len(inside),first_inside_minus_first=(inside[0]-first if len(inside) else np.nan),
            remaining_at_first_inside=(last-inside[0] if len(inside) else np.nan),
            nearest_prior_lead=(first-before[-1] if len(before) else np.nan),
            nearest_late_lag=(after[0]-last if len(after) else np.nan),hypothetical_priced=row.hypothetical_priced,
            mean_independent_net_bps=row.mean_net_bps,positive_clocks=row.eventual_positive))
    return rows


def build(m):
    c.verify(f"PRIOR_SEAL_{m}.json")
    legs=pd.read_parquet(c.bound(f"PRIOR_LEGS_{m}.parquet"))
    legs=legs[legs.year<=2016]
    atlas=pd.read_parquet(c.bound(f"PRIOR_ATLAS_{m}.parquet")).query("year<=2016 and ruler=='primary'")
    output=[];counts=[];dayrows=[]
    for fr in c.FRAMES:
        cols=c.KEY+["year","entry_i","net"]+[f"{label}{t}" for label in ("lo","hi","first") for t in (20,25,30)]
        y=pd.read_parquet(c.ROOT/f"PRIOR_{m}_{fr}.parquet",columns=cols).query("year<=2016")
        p=pd.read_parquet(c.bound(f"PARENTS_{m}_{fr}.parquet"),columns=c.KEY+["year"]).query("year<=2016")
        for tag in (20,25,30):
            key=f"lo{tag}"
            baseline=atlas[atlas.frame.eq(fr)].set_index(["date_id","side"])[f"clean_def0{tag}"]
            count=y.groupby(["date_id","side"])[key].sum().sort_index()
            np.testing.assert_array_equal(count.reindex(baseline.index),baseline)
            hits=assign_legs(y[y[key].eq(1)],legs,tag)
            for physical in (False,True):
                output.extend(make_windows(m,fr,tag,hits,p,physical))
            matched=hits[hits.start_i>=0]
            allsegments=legs[(legs.confirmed==1)&(legs.ruler=="primary")&(legs.size_px>=tag/100*legs.scale)]
            counts.append(dict(market=m,frame=fr,tag=tag,eligible_sessions=len(c.roster(m,"train")),
                      certified_sided_clocks=len(hits),certain_days=hits.date_id.nunique(),matched_clocks=len(matched),
                      certified_clocks_outside_segment=len(hits)-len(matched),confirmed_segments=len(allsegments),
                      matched_unique_segments=len(matched.drop_duplicates(["date_id","side","start_i","end_i"])),
                      possible_not_certified=int(((y[f"hi{tag}"]==1)&(y[key]==0)).sum())))
            ds=hits.groupby("date_id").agg(certified=("t","size"),hypothetical_priced=("net","count"),
                positive_clocks=("net",lambda z:(z>0).sum()),mean_independent_net_bps=("net","mean")).reset_index()
            ds=ds.assign(market=m,frame=fr,tag=tag)
            dayrows.append(ds)
    out=pd.DataFrame(output)
    c.save_frame(c.ROOT/f"WINDOWS_{m}.parquet",out)
    c.save_csv(c.ROOT/f"WINDOW_COUNTS_{m}.csv",pd.DataFrame(counts))
    c.save_frame(c.ROOT/f"WINDOW_DAYS_{m}.parquet",pd.concat(dayrows,ignore_index=True))
    summary=out.groupby(["market","frame","tag","domain","category"]).agg(windows=("clocks","size"),
        distinct_days=("date_id","nunique"),certified_clocks=("clocks","sum"),median_window_clocks=("clocks","median"),
        median_span_minutes=("span_minutes","median"),median_delay_inside=("first_inside_minus_first","median"),
        median_remaining_inside=("remaining_at_first_inside","median"),median_late_minutes=("nearest_late_lag","median")).reset_index()
    c.save_csv(c.ROOT/f"WINDOW_TIMING_{m}.csv",summary)
    print(m,len(out),"windows",flush=True)


if __name__=="__main__":build(sys.argv[1])
