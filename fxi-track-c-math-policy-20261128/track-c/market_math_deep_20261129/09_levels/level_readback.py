"""Independent observation-time, paired loss, and booking checks."""
import level_data as d
import numpy as np
import pandas as pd

STATUS={"none":0,"pass":1,"reserved":2,"entry":3,"exit":4,"known":5}


def sample_raw(market,frame,tape,day,row):
    q,_=d.c.source.market_day(tape,day.open_minute,day.close_minute)
    end=int(row.t); start=end-frame; side=int(row.side)
    first=1 if row.family==4 else 0
    inc,_,rate,fee=d.c.source.numbers(market)
    before=q[start-1,3]
    assert day.open_minute+start>=row.known_at
    z=.04*day.adr
    actual_distance=side*(row.line-before)/day.adr
    np.testing.assert_allclose(actual_distance,row.pre_dist,rtol=0,atol=1e-12)
    assert .04-1e-12<actual_distance<=.30+1e-12
    if row.family==0: assert row.line==day.prev_hi and row.known_at==day.prev_available
    if row.family==1: assert row.line==day.prev_lo and row.known_at==day.prev_available
    if row.family==2: assert row.line==day.week_high and row.known_at==day.week_mature
    if row.family==3: assert row.line==day.week_low and row.known_at==day.week_mature
    if row.family==4: assert row.line==q[0,0] and row.known_at==day.open_minute+1
    extreme=1 if side==1 else 2
    future=q[start:end]
    assert np.isfinite(future).all()
    relative=side*(future[:,extreme]-row.line)
    hit=start+int(np.flatnonzero(relative>=-z)[0])
    assert int(row.touch_minute_utc)==hit+day.open_minute
    level_hits=np.flatnonzero(relative>=0.)
    if len(level_hits):
        assert int(row.exact_line_minute_utc)==day.open_minute+start+int(level_hits[0])
    else:
        assert np.isnan(row.exact_line_minute_utc)
    ahead=side*(q[hit,0]-row.line)>z and side*(q[hit-1,3]-row.line)<-z
    answer=4 if ahead else (3 if relative.max()>z else (2 if len(level_hits) else 1))
    assert row.contact==answer
    earlier=q[first:start]
    old=np.flatnonzero(side*(earlier[:,extreme]-row.line)>=-z)
    if row.stage==0:
        assert np.isfinite(earlier).all() and not len(old)
    else:
        assert len(old)>0 and start-(old[-1]+first+1)>=30
        after=earlier[old[-1]+1:]
        assert np.isfinite(after).all() and np.any(side*(row.line-after[:,3])>=2*z)
    cash=None
    if np.isfinite(row.net):
        times=day.open_minute+np.array([end+1,int(row.exit_i)],np.int64)
        bid,ask,visible,stamp=tape.opens(times*60_000)
        assert visible.all()
        if market in d.c.source.FX:
            entry=ask[0] if side==1 else bid[0]
            stop=bid[1] if side==1 else ask[1]
        else:
            entry=(bid[0]+ask[0])/2+.375*side
            stop=(bid[1]+ask[1])/2-.375*side
        net=1e4*(side*(stop-entry)-rate*(stop+entry)-2*fee)/entry
        np.testing.assert_allclose([entry,net],[row.entry,row.net],rtol=1e-11,atol=1e-10)
        cash={"entry_utc_minute":int(times[0]),"exit_utc_minute":int(times[1]),"quote_side_entry":float(entry),
              "quote_side_exit":float(stop),"verified_net_bps":float(net),
              "fx_first_quote_ms":[int(v) if np.isfinite(v) else None for v in stamp]}
    return {"family":d.FAMILIES[int(row.family)],"stage":d.STAGES[int(row.stage)],"trigger":d.TOUCHES[int(row.contact)],
            "session":day.session,"known_by":int(row.known_at),"before_watch_close":int(day.open_minute+start),
            "contact_utc_minute":int(row.touch_minute_utc),"decision_utc_minute":int(row.utc),
            "prefix_distance_adr":float(actual_distance),"quote_check":cash}


def independent_prob(y,test,control):
    p=np.column_stack([y[f"{test}_p{i}"].to_numpy() for i in range(3)])
    q=np.column_stack([y[f"{control}_p{i}"].to_numpy() for i in range(3)])
    latest=y.eqmask.fillna(0).to_numpy(int)
    use=np.isin(latest,[1,2,4]) & np.isfinite(p).all(1) & np.isfinite(q).all(1) & y.entry.notna().to_numpy()
    matrix=np.eye(3)[np.searchsorted([1,2,4],latest[use])]
    gain=np.square(q[use]-matrix).sum(1)-np.square(p[use]-matrix).sum(1)
    return pd.Series(gain,index=y.date_id[use]).groupby(level=0).mean(),int(use.sum())


def independent_book(tab,arm):
    actions=tab[f"{arm}_action"].to_numpy()
    status=tab[f"{arm}_status"].to_numpy()
    payable=tab[f"{arm}_net"].to_numpy()
    free,last=-1,-1
    active=tab.loc[actions!=0,["date_id","t","flat","net_long","net_short","entry_long","entry_short","exit_long","exit_short"]]
    for row in active.itertuples():
        if last!=row.date_id:
            free,last=-1,row.date_id
        i=row.Index
        if row.t<=free:
            assert status[i]==STATUS["reserved"] and payable[i]==0.
            continue
        if actions[i]==1:
            size,initial,exit_=row.net_long,row.entry_long,row.exit_long
        else:
            size,initial,exit_=row.net_short,row.entry_short,row.exit_short
        if np.isfinite(size):
            assert status[i]==STATUS["known"] and payable[i]==size
            free=exit_
        else:
            assert status[i]==(STATUS["entry"] if not np.isfinite(initial) else STATUS["exit"])
            assert np.isnan(payable[i])
            free=row.flat
    assert (payable[actions==0]==0).all()


def read_pair(g,summary,mask,arms):
    a,b=arms
    left=g[f"{a}_net"]
    right=g[f"{b}_net"]
    identity=g[f"{a}_action"].eq(g[f"{b}_action"])&g[f"{a}_status"].ge(3)&g[f"{b}_status"].ge(3)
    mismatch=~identity&(left.isna()|right.isna())
    diff=(left-right).mask(identity,0.)
    totals=diff.groupby(g.date_id).sum()
    eligible=~mismatch.groupby(g.date_id).any()
    row=summary[mask].iloc[0]
    np.testing.assert_allclose([totals.mean() if eligible.all() else totals[eligible].mean(),totals.sum()],
                               [row.gain,row.known_paired_subtotal_bps],rtol=1e-10,atol=1e-9)
    assert row.unresolved_different_paths==int(mismatch.sum())


def run():
    for n in ("DESIGN","FORECAST_LOCK","SCORE_LOCK"):
        d.verify(n+".json")
    assert d.sources()==d.c.load(d.ROOT/"SOURCE_BINDINGS.json")
    card=pd.read_csv(d.ROOT/"MATCHED_CONTRASTS.csv")
    findings,checked={},0
    for market in d.c.source.MARKETS:
        prep=d.verify(f"PREFIX_{market}.json")
        d.verify(f"MARKED_{market}.json")
        assert prep["tape"]["latest_decoded_normalized_minute"]<"2022-01-01"
        tape=d.c.source.Tape(market)
        sched=d.level_calendar(market)
        market_cal={r.date_id:r for r in sched.itertuples(index=False)}
        for frame in d.c.FRAMES:
            name=f"{market}_{frame}"
            issued=d.verify(f"ISSUED_{name}.json")
            d.verify(f"CELL_{name}.json")
            assert issued["forecast_outcome_reads"]==0
            v=d.load(f"SCORED_{name}.parquet")
            calls=d.load(f"CALLS_{name}.parquet")
            pd.testing.assert_frame_equal(v[calls.columns],calls,check_dtype=True)
            assert (v.known_at<=v.utc-frame).all() and (v.distance_delta.dropna()<=.08+1e-12).all()
            assert (v.exact_line_minute_utc.dropna()<v.loc[v.exact_line_minute_utc.notna(),"utc"]).all()
            phase=v[v.year.ge(2018)]
            timeline=[]
            for _,q in phase.groupby(["family","stage"]):
                row=q.iloc[0]
                timeline.append(sample_raw(market,frame,tape,market_cal[row.date_id],row))
            for phase_id in ("gate","forward"):
                subset=v[v.year.eq(2017)] if phase_id=="gate" else phase
                loc=card.market.eq(market)&card.frame.eq(frame)&card.phase.eq(phase_id)
                for a,b,pop in (("named","continuous","all_visits"),("matched","shifted","distance_matched")):
                    x=subset if pop=="all_visits" else subset[subset.has_match]
                    delta,fills=independent_prob(x,a,b)
                    part=card[loc&card.statistic.eq("resolved_brier")&card.test.eq(a)&card.base.eq(b)&card.population.eq(pop)].iloc[0]
                    np.testing.assert_allclose(delta.mean(),part.gain,rtol=1e-10,atol=1e-9)
                    assert fills==int(part.paired_resolved)
                g=d.load(f"BOOK_{phase_id}_{name}.parquet")
                for arm in ("price","named","matched","shifted",*(["all"] if frame==15 else [])):
                    independent_book(g,arm)
                read_pair(g,card,loc&card.statistic.eq("bps_per_session")&card.test.eq("named")&card.base.eq("price"),
                          ("named","price"))
                checked+=len(g)
            findings[name]={"real_forecasts":len(v),"development_real_visits":len(phase),
                            "paired_support":int(phase.has_match.sum()),"strict_support":int(phase.strict_match.sum()),
                            "independent_touch_and_execution_probes":timeline}
    d.put("VERIFICATION.json",{"status":"PASS","cells":findings,"scheduled_book_clock_rows_checked":checked,
                                "recomputed":["known-at sources","minute-evidenced visits","crossed fills and fees",
                                              "paired issued forecasts","primary paired loss","one-position censored paths"],
                                "reserve_outcome_reads":0})
    if (d.ROOT/"DELIVERY.json").exists():
        d.verify("DELIVERY.json")
    print("verified",len(findings),"cells",checked,"scheduled book clocks")
