"""Daily opportunity incidence and one-to-one retrospective leg attribution."""
import numpy as np
import pandas as pd
import leg_sources as s


def match(orders,legs,threshold,scale_col,book_only):
    found={}
    selected=orders[orders.selected] if book_only else orders
    paid=selected[selected.status.isin([1,2])&selected[scale_col].notna()]
    for (day,sign),grp in paid.groupby(["date_id","side"],sort=False):
        key=(int(day),int(sign))
        if key not in legs:continue
        data=legs[key]
        start=data[:,0]+1;end=data[:,1]+1
        entries=grp.entry_i.to_numpy()
        ix=np.searchsorted(start,entries,side="right")-1
        valid=ix>=0
        pos=ix.clip(0)
        valid &= entries<end[pos]
        for j,row in enumerate(grp.itertuples(index=False)):
            if not valid[j]:continue
            leg=data[pos[j]]
            ident=(int(day),int(leg[0]),int(leg[1]),int(sign))
            record=found.setdefault(ident,{"entered":False,"touched":False,"clean_touch":False,"paid_capture":False,"clean_paid":False,"within_leg_net":False})
            record["entered"]=True
            # Both entry and first target must belong to this physical segment.
            if scale_col=="adr":
                touch=getattr(row,"first_"+threshold)
                attained=np.isfinite(touch) and row.entry_i<=touch<leg[1]+1
            else:
                # For an alternative unit, a dedicated timed witness is needed.
                attained=False
            if attained:
                record["touched"]=True
                clean_time=getattr(row,"clean_first_"+threshold)
                cleaned=getattr(row,"clean_lo_"+threshold)==1 and np.isfinite(clean_time) and row.entry_i<=clean_time<leg[1]+1
                if cleaned:record["clean_touch"]=True
                if np.isfinite(row.value) and row.value>0:
                    record["paid_capture"]=True
                    if cleaned:record["clean_paid"]=True
                    if row.end-row.open_minute<=leg[1]+1:record["within_leg_net"]=True
    return found


def analyze(m,fr,days,books,f,all_rows,match_rows):
    atlas=pd.read_parquet(s.ROOT/f"FORWARD_ATLAS_{m}.parquet")
    waves=pd.read_parquet(s.ROOT/f"FORWARD_LEGS_{m}.parquet")
    for dom,scale_col in ([("primary","adr"),("bid_only","bid_only")] if m=="GBPUSD" else [("primary","adr")]):
        aa=atlas[atlas.frame.eq(fr)&atlas.ruler.eq(dom)].copy()
        w=waves[waves.ruler.eq(dom)] if len(waves) else waves
        eligible=set(days.date_id)
        supported=set(days.loc[days[scale_col].notna(),"date_id"])
        a=aa[aa.date_id.isin(supported)]
        for tag in ("010","020","025","030","050"):
            target=int(tag)/100
            large=w[w.size_px.ge(target*w.scale)&w.confirmed.eq(1)] if len(w) else w
            partial=w[w.size_px.ge(target*w.scale)&w.confirmed.eq(0)] if len(w) else w
            roster={}
            for k,g in large.groupby(["date_id","side"]):
                roster[k]=g.sort_values("start_i")[["start_i","end_i","side"]].to_numpy()
            wdays=set(large.date_id)
            either=set(a.loc[a["def"+tag].gt(0),"date_id"])
            maybe=set(a.loc[a["poss"+tag].gt(0),"date_id"])
            for name in ("break","retest","price","structure","hash"):
                book=books[name]
                issued=book[book.selected]
                fills=issued[issued.status.isin([1,2])&issued[scale_col].notna()]
                reachable=fills[fills.mfe_lo.ge(target*fills[scale_col])]
                if dom=="primary":
                    matches=match(book,roster,tag,scale_col,True)
                else:matches={}
                ids=[k for k,v in matches.items() if v["paid_capture"]]
                row=dict(market=m,frame=fr,ruler=dom,tag=tag,policy=name,eligible_sessions=len(eligible),
                    adr_sessions=len(supported),physical_confirmed_legs=len(large),terminal_or_gap_segments=len(partial),
                    confirmed_leg_days=len(wdays),broad_definite_days=len(either),possible_days_on_observed_fills=len(maybe),
                    allbar_side_attempts=int(a.eligible.sum()),allbar_clear_fills=int(a.clear_fill.sum()),
                    broad_favorable_first_side_clocks=int(a["def"+tag].sum()),
                    clean_favorable_days=a.loc[a["clean_def"+tag].gt(0),"date_id"].nunique(),
                    clean_favorable_side_clocks=int(a["clean_def"+tag].sum()),
                    known_parent_days=f[f.date_id.isin(supported)].date_id.nunique(),
                    selected_fill_days=fills.date_id.nunique(),selected_favorable_first_days=reachable.date_id.nunique(),
                    matched_legs_entered=len(matches) if dom=="primary" else np.nan,
                    matched_legs_touched=sum(v["touched"] for v in matches.values()) if dom=="primary" else np.nan,
                    matched_legs_paid=len(ids) if dom=="primary" else np.nan,
                    paid_capture_days=len({k[0] for k in ids}) if dom=="primary" else np.nan,
                    clean_paid_legs=sum(v["clean_paid"] for v in matches.values()) if dom=="primary" else np.nan,
                    clean_paid_days=len({k[0] for k,v in matches.items() if v["clean_paid"]}) if dom=="primary" else np.nan,
                    paid_exit_within_leg=sum(v["within_leg_net"] for v in matches.values()) if dom=="primary" else np.nan)
                all_rows.append(row)
                if tag=="025" and dom=="primary" and name=="structure":
                    for key,val in matches.items():
                        match_rows.append(dict(market=m,frame=fr,date_id=key[0],start_i=key[1],end_i=key[2],side=key[3],**val))


def finish(rows,matches):
    s.save_csv(s.ROOT/"DAILY_OPPORTUNITIES.csv",pd.DataFrame(rows))
    details=pd.DataFrame(matches,columns=["market","frame","date_id","start_i","end_i","side","entered","touched","clean_touch","paid_capture","clean_paid","within_leg_net"])
    s.save_frame(s.ROOT/"PHYSICAL_MATCHES.parquet",details)
    unions=[]
    for m in s.MARKETS:
        t=details[details.market.eq(m)]
        for k in ("entered","touched","clean_touch","paid_capture","clean_paid","within_leg_net"):
            both=t[t[k].eq(True)]
            sets={fr:set(map(tuple,both[both.frame.eq(fr)][["date_id","start_i","end_i","side"]].to_numpy())) for fr in s.FRAMES}
            unions.append(dict(market=m,measure=k,five=len(sets[5]),fifteen=len(sets[15]),
                distinct_across_frames=len(sets[5]|sets[15]),shared=len(sets[5]&sets[15])))
    s.save_csv(s.ROOT/"UNIQUE_ACROSS_FRAMES.csv",pd.DataFrame(unions))
