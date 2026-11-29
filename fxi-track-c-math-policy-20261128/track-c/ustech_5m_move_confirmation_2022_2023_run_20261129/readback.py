"""Independent endpoint, indicator-coverage and score readback of the sealed result."""
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import math
import struct
import numpy as np
import pandas as pd
from basis import (ROOT,RAW,PRE,MODEL,LANE,check,digest,read,verify,seal,csv_file,SNAPSHOT_HASH)
from source import METHODS, freeze


def table(name):
    return pd.read_csv(ROOT/name,float_precision="round_trip")


def read_endpoints():
    forecast=pd.read_parquet(ROOT/"FORECASTS.parquet")
    settlement=pd.read_parquet(ROOT/"SETTLEMENT.parquet")
    joined=forecast.merge(settlement,on=["date","t","fill","exit","mature"],validate="one_to_one")
    assert len(joined)==len(forecast)==len(settlement)
    snap=(RAW/"SNAPSHOT.json").read_bytes()
    assert sha256(snap).hexdigest()==SNAPSHOT_HASH
    records={r["path"]:r for r in json.loads(snap)["files"]}
    fields=struct.Struct(">5if")
    by_time={}
    for datestr,rows in joined.groupby("date"):
        day=date.fromisoformat(datestr)
        assert date(2022,1,1)<=day<=date(2023,12,31)
        midnight=int(datetime(day.year,day.month,day.day,tzinfo=timezone.utc).timestamp()/60)
        cache={}
        for side in ["BID","ASK"]:
            path=f"{day.year}/{day.month-1:02d}/{day.day:02d}/{side}_candles_min_1.bi5"
            if path in records:
                raw=(RAW/path).read_bytes()
                assert sha256(raw).hexdigest()==records[path]["sha256"] and len(raw)==1440*fields.size
                cache[side]=raw
        for t in sorted(set(rows["fill"])|set(rows["exit"])):
            index=t-midnight
            assert 0<=index<1440
            if len(cache)!=2:
                by_time[t]=None
                continue
            b,a=[fields.unpack_from(cache[s],index*fields.size) for s in ["BID","ASK"]]
            for sec,op,close,low,high,vol in [b,a]:
                assert sec==index*60
                if vol>0:
                    assert 0<low<=min(op,close)<=max(op,close)<=high
            supported=(b[5]>0 and a[5]>0 and a[1]>b[1] and a[2]>=b[2])
            by_time[t]=(b[1],a[1]) if supported else None
    new=[]
    max_bps_difference=0.
    for row in joined.itertuples(index=False):
        entry,exit_=by_time[row.fill],by_time[row.exit]
        assert row.entry_observed==(entry is not None) and row.exit_observed==(exit_ is not None)
        for actual,pair in [((row.entry_bid,row.entry_ask),entry),((row.end_bid,row.end_ask),exit_)]:
            if pair is None:
                assert np.isnan(actual).all()
            else:
                assert tuple(round(x*1000) for x in actual)==pair
        if entry is None or exit_ is None:
            assert pd.isna(row.event) and pd.isna(row.terminal_log_bps)
            new.append(np.nan)
        else:
            ratio=sum(exit_)/sum(entry)
            bps=10000*math.log(ratio)
            max_bps_difference=max(max_bps_difference,abs(bps-row.terminal_log_bps))
            event=int(ratio>=math.exp(.001) or ratio<=math.exp(-.001))
            assert event==row.event
            new.append(event)
    assert max_bps_difference<1e-10
    check(RAW/"SNAPSHOT.json",SNAPSHOT_HASH)
    return joined.assign(recount=new),{"unique_endpoint_minutes":len(by_time),"scheduled_clock_pairs":len(joined),
            "known_targets":int(joined.event.notna().sum()),"integer_endpoint_label_differences":0,
            "max_difference_bps_using_integer_prices":max_bps_difference}


def comparisons(issued, anchor, end):
    y=issued.recount
    start_id=(date.fromisoformat(anchor)-date(1970,1,1)).days
    blocks=(date.fromisoformat(end)-date.fromisoformat(anchor)).days//28+1
    rng=np.random.default_rng(291129)
    signs=rng.choice([-1.,1.],size=(8192,blocks))
    report=[]
    means={}
    for treatment in ["resolved","adverse","favorable"]:
        details=[]
        for method in ["price_vol","simple"]:
            # Difference of Bernoulli Brier losses, expanded as a product.
            diff=issued[method]-issued.additive
            loss_0=diff*(issued[method]+issued.additive)
            loss_1=loss_0-2*diff
            gain=(loss_0-2*diff*y).copy()
            if treatment!="resolved":
                select=np.minimum if treatment=="adverse" else np.maximum
                gain=gain.where(y.notna(),select(loss_0,loss_1))
            sessions=gain.groupby(issued.date_id).mean().dropna()
            mean=float(sessions.mean())
            means[(treatment,method)]=mean
            index=(sessions.index.to_numpy()-start_id)//28
            assert index.min()>=0 and index.max()<blocks
            centered=(sessions-mean).groupby(index).sum()
            represented=len(centered)
            influence=centered.reindex(range(blocks),fill_value=0).to_numpy()*math.sqrt(represented/(represented-1))/len(sessions)
            se=math.sqrt(sum(x*x for x in influence))
            details.append((method,mean,se,influence/se,len(sessions),represented))
        pivots=np.maximum(*(np.abs(signs@d[3]) for d in details))
        c=float(np.sort(pivots)[math.ceil(.95*(len(pivots)-1))])
        for method,mean,se,_,n,b in details:
            report.append({"comparator":method,"outcome_treatment":treatment,"days":n,"blocks":b,"gain":mean,
                           "low":mean-c*se,"high":mean+c*se})
    return pd.DataFrame(report)


def old_readback(settings):
    deliver=MODEL/"DELIVERY.json"
    check(deliver,settings["inputs"][deliver.relative_to(LANE).as_posix()])
    lock=MODEL/"SCORE_LOCK.json"
    check(lock,read(deliver)["files"][lock.name])
    labels=MODEL/"FORWARD_USTech.parquet"
    check(labels,read(lock)["files"][labels.name])
    target=pd.read_parquet(labels,columns=[*freeze.KEY,"label"])
    calls=pd.read_parquet(freeze.SOLVER/"FORECASTS.parquet",
        filters=[("market","==","USTech"),("frame","==",5),("scope","==","stocked")],
        columns=[*freeze.KEY,"feature_supported","converged_additive_p0","converged_additive_p2","best_single_p0","best_single_p2"])
    prefix=freeze.stage_prefix("forward")
    assert pd.to_datetime(prefix.mature,unit="m",utc=True).max()<pd.Timestamp("2022-01-01",tz="UTC")
    old=prefix[[*freeze.KEY,"volatility30","feature_supported"]].merge(calls,on=[*freeze.KEY,"feature_supported"],validate="one_to_one")
    old=old[old.feature_supported].merge(target,on=freeze.KEY,how="left",validate="one_to_one")
    old["additive"]=old.converged_additive_p0+old.converged_additive_p2
    old["price_vol"]=old.best_single_p0+old.best_single_p2
    simple=settings["simple_reference"]
    old["simple"]=np.array(simple["cell_rates"])[freeze.cells(old,simple["volatility30_quartiles"])]
    old["recount"]=old.label.ne(1).astype(float).where(old.label.notna())
    assert old.label.dropna().isin([0,1,2]).all()
    original=comparisons(old,"2018-01-01","2021-12-31")
    earlier_gain=read(PRE/"VERIFICATION.json")["original_binary_brier_gain"]
    actual=original.query("comparator=='price_vol' and outcome_treatment=='resolved'").gain.item()
    assert abs(actual-earlier_gain)<1e-13,(actual,earlier_gain)
    csv_file("HISTORICAL_COMPARISON.csv",original)
    return {"period":"2018-01-01 to 2021-12-20","comparison_dates":int(old.date_id.nunique()),
            "issued":len(old),"graded":int(old.recount.notna().sum()),"event_count":int(old.recount.sum()),
            "primary_resolved_gain":actual,"earlier_outcomes_sha256":digest(labels)}


def run():
    seals=["AUTHORIZATION.json","ROSTER_LOCK.json","PARITY_LOCK.json","SCORE_SPEC_LOCK.json","FORECAST_LOCK.json","RESULTS_LOCK.json"]
    for name in seals:
        verify(name)
    times=[pd.Timestamp(read(ROOT/name)["utc"]) for name in seals]
    assert all(a<b for a,b in zip(times,times[1:]))
    settings=read(PRE/"FROZEN_SETTINGS.json")
    book,endpoint_info=read_endpoints()
    roster=table("CONFIRMATION_ROSTER.csv")
    for day,group in book.groupby("date"):
        start=int(roster.loc[roster.session==day,"ny_start"].iloc[0])
        assert list(group.t)==list(range(start+5,start+356,5))
    assert set(book.date)==set(roster.loc[roster.clock_supported,"session"])
    issued=book[book.feature_supported]
    assert issued[METHODS].notna().all().all() and book.loc[~book.feature_supported,METHODS].isna().all().all()
    independently=comparisons(issued,"2021-12-27","2023-12-31")
    same=independently.merge(table("INTERVALS.csv"),on=["comparator","outcome_treatment"],validate="one_to_one",suffixes=("_r","_main"))
    max_difference=0.
    for k in ["days","blocks","gain","low","high"]:
        delta=float((same[f"{k}_r"]-same[f"{k}_main"]).abs().max())
        assert delta<2e-14,(k,delta)
        max_difference=max(max_difference,delta)
    summary=table("ALERTS.csv")
    reliab=table("RELIABILITY.csv")
    for s in summary.itertuples(index=False):
        subset=issued if s.period=="all" else issued[issued.year==int(s.period)]
        flags=subset[s.method]>=settings["alert_boundaries"][s.method]
        y=subset.recount
        assert (s.alerts,s.hits,s.false_alerts,s.missed,s.alert_unknown,s.nonalert_unknown)==(
            int(flags.sum()),int((flags&y.eq(1)).sum()),int((flags&y.eq(0)).sum()),int((~flags&y.eq(1)).sum()),
            int((flags&y.isna()).sum()),int((~flags&y.isna()).sum()))
        bins=reliab[(reliab.period==s.period)&(reliab.method==s.method)]
        assert len(bins)==10
        for b in bins.itertuples(index=False):
            test=subset[(subset[s.method]>=b.lower)&((subset[s.method]<b.upper) if b.upper<1 else (subset[s.method]<=1))]
            assert (len(test),int(test.recount.count()),int(test.recount.sum()))==(b.issued,b.graded,b.events)
    historic=old_readback(settings)
    seal("VERIFICATION.json",["readback.py","HISTORICAL_COMPARISON.csv",*seals],
         result="PASS",raw_integer_price_check=endpoint_info,max_absolute_score_or_limit_difference=max_difference,
         chronological_locks=True,alert_counts_recounted=len(summary),reliability_bins_recounted=len(reliab),
         prior_study_separate=historic,first_confirmation="2022-01-01",last_confirmation="2023-12-31",
         latest_raw_confirmation_filename=book.date.max(),later_price_payloads_opened=0)
    print("VERIFIED",endpoint_info, "bounds max delta",max_difference, "historic",historic)


if __name__=="__main__":
    run()
