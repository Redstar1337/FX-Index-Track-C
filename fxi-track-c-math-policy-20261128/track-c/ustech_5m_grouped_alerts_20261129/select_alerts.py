"""Create episode notifications, clock-matched comparison sets and the fixed grid."""
import sys
import numpy as np
import pandas as pd
from records import ROOT, FREEZE, SETTINGS_SHA, METHODS, check, read, source, parquet, seal, verify


def notifications(times, high, supported):
    armed=True
    last_alert=None
    last_throttle=None
    run=0
    previous_missing=False
    rows=[]
    for t,is_high,known in zip(times,high,supported,strict=True):
        notify=False
        throttle=False
        start_after_gap=False
        if not known:
            state="missing"
        elif not is_high:
            armed=True
            state="low"
        else:
            if last_throttle is None or t-last_throttle>=35:
                throttle=True
                last_throttle=t
            if armed:
                run+=1
                armed=False
                start_after_gap=previous_missing
                notify=last_alert is None or t-last_alert>=35
                if notify:
                    last_alert=t
                state="notify" if notify else "start_suppressed"
            else:
                state="continuation"
        rows.append((state,run if known and is_high else None,notify,throttle,start_after_gap))
        previous_missing=not known
    return pd.DataFrame(rows,columns=["state","run","grouped","cooldown","start_after_gap"]).astype({"run":"Int64"})


def controlled_clocks(f):
    pos=np.flatnonzero(f.grouped)
    matches=[]
    for i in pos:
        controls=f.loc[f.band.eq(f.band.iat[i])&f.t.ne(f.t.iat[i]),"t"].to_numpy()
        assert len(controls) in (4,5)
        matches.extend((f.date.iat[i],int(f.t.iat[i]),int(t)) for t in controls)
    started=f.t.to_numpy()[pos]
    grid=f.iloc[::7][["date","date_id","year","t"]].copy()
    assert len(grid)==11
    linked=[]
    for G in grid.t:
        idx=started[(started<=G)&(G<started+30)]
        assert len(idx)<=1
        linked.append(int(idx[0]) if len(idx) else None)
    grid["covering_notification"]=pd.array(linked,dtype="Int64")
    assert not grid.covering_notification.dropna().duplicated().any()
    return matches,grid


def fixtures():
    for values,expected,cool in [
        ([None,1,1,None,1,0,1,1,1,1,0,1], [1,11], [1,8]),
        ([1]*16,[0],[0,7,14]),
        ([1,0,0,0,0,0,1,1,0,1],[0,9],[0,7]),
        ([1,0,0,0,0,0,0,1],[0,7],[0,7]),
        ([None,0,None,1,0,1,0],[3],[3]),
        ([0,None,0,0],[],[])]:
        t=5*np.arange(len(values))
        state=notifications(t,[x==1 for x in values],[x is not None for x in values])
        assert list(np.flatnonzero(state.grouped))==expected
        assert list(np.flatnonzero(state.cooldown))==cool
        for stop in range(1,len(values)+1):
            prefix=values[:stop]
            partial=notifications(t[:stop],[x==1 for x in prefix],[x is not None for x in prefix])
            pd.testing.assert_frame_equal(state.iloc[:stop],partial)
    return 6


def issue():
    verify("DESIGN_LOCK.json")
    check(FREEZE,SETTINGS_SHA)
    cuts=read(FREEZE)["alert_boundaries"]
    roster=pd.read_csv(source("CONFIRMATION_ROSTER.csv"))
    book=pd.read_parquet(source("FORECASTS.parquet"),columns=["date","date_id","year","t","fill","exit","mature",
        "feature_supported","additive","simple","additive_alert","simple_alert"]).sort_values("t")
    expected=roster[roster.clock_supported]
    assert len(roster)==730 and len(expected)==494 and list(book.date.unique())==list(expected.session)
    assert book.date.min()>="2022-01-01" and book.date.max()<"2024-01-01"
    assert not book.t.duplicated().any() and (book["fill"]==book.t+1).all() and (book["exit"]==book.t+31).all()
    assert (book.mature==book.t+32).all() and book.groupby("date").size().eq(71).all()
    frames,matches,grid=[],[],[]
    starts=expected.set_index("session").ny_start
    for date,group in book.groupby("date",sort=False):
        f=group.reset_index(drop=True).copy()
        times=f.t.to_numpy()
        assert np.array_equal(times,starts.loc[date]+np.arange(5,356,5))
        supported=f.feature_supported.to_numpy(dtype=bool)
        assert np.array_equal(supported,f[["additive","simple"]].notna().all(axis=1))
        for m in ["additive","simple"]:
            assert np.array_equal(supported,f[f"{m}_alert"].notna())
            assert np.array_equal(f[f"{m}_alert"].fillna(False),f[m]>=cuts[m])
        f["slot"]=np.arange(len(f))
        f["band"]=f.slot//6
        f["raw"]=f.additive.ge(cuts["additive"])&f.feature_supported
        result=notifications(times,f.raw,supported)
        f=pd.concat([f,result],axis=1)
        f["simple_grouped"]=notifications(times,f.simple.ge(cuts["simple"]),supported).grouped
        for m in ["grouped","cooldown","simple_grouped"]:
            assert (np.diff(f.loc[f[m],"t"])>=35).all()
        assert not f.loc[f.grouped,"band"].duplicated().any()
        pairs,times_grid=controlled_clocks(f)
        matches.extend(pairs)
        grid.append(times_grid)
        frames.append(f)
    calls=pd.concat(frames,ignore_index=True)
    mates=pd.DataFrame(matches,columns=["date","head_t","control_t"])
    grid=pd.concat(grid,ignore_index=True)
    assert len(calls)==35074 and int(calls.feature_supported.sum())==35033
    assert not mates.control_t.isin(calls.loc[calls.grouped,"t"]).any() and not mates.control_t.duplicated().any()
    parquet("DECISIONS.parquet",calls)
    parquet("MATCHES.parquet",mates)
    parquet("REFERENCE_GRID.parquet",grid)
    seal("NOTIFICATION_LOCK.json",["DESIGN_LOCK.json","DECISIONS.parquet","MATCHES.parquet","REFERENCE_GRID.parquet"],
         scheduled=len(calls),full_sessions=len(frames),source_forecast_sha256=read(ROOT/"DESIGN_LOCK.json")["parent_files"]["FORECASTS.parquet"],
         grouping_counts={m:int(calls[m].sum()) for m in METHODS},grid_clocks=len(grid),comparison_rows=len(mates),
         secondary_analysis_settlement_reads_before_lock=0,fixture_scenarios=fixtures())
    print("Sealed",len(calls),"scheduled clocks;",int(calls.grouped.sum()),"notifications.")


if __name__=="__main__":
    if sys.argv[1:]==["fixture"]:
        print(fixtures())
    elif sys.argv[1:]==["issue"]:
        issue()
    else:
        raise SystemExit("Use fixture or issue.")
