"""Score the fixed terminal occurrence estimates with equal-session weight."""
from datetime import date, timedelta
import json
import sys
import numpy as np
import pandas as pd
from basis import (ROOT, PRE, read, digest, verify, seal, csv_file, parquet_file)
from source import clock_quotes, source_days, METHODS


def intervals(series):
    start=np.datetime64("2021-12-27","D").astype(int)
    last=np.datetime64("2023-12-31","D").astype(int)
    blocks=(last-start)//28+1
    influences,records=[],[]
    for name,observations in series.items():
        observations=observations.dropna().sort_index()
        index=(observations.index.to_numpy(dtype=int)-start)//28
        assert len(index)>1 and np.all((index>=0)&(index<blocks))
        counts=np.bincount(index,minlength=blocks)
        sums=np.bincount(index,weights=observations.to_numpy(),minlength=blocks)
        mean=float(observations.mean())
        used=int(np.count_nonzero(counts))
        assert used>=2
        influences.append((sums-mean*counts)/len(observations)*np.sqrt(used/(used-1)))
        records.append({"comparator":name,"days":len(observations),"blocks":used,"gain":mean})
    inf=np.stack(influences)
    sigma=np.linalg.norm(inf,axis=1)
    z=np.divide(inf,sigma[:,None],out=np.zeros_like(inf),where=sigma[:,None]>1e-15)
    rng=np.random.default_rng(291129)
    mx=np.concatenate([np.abs(rng.choice([-1.,1.],size=(512,blocks))@z.T).max(axis=1) for _ in range(16)])
    critical=float(np.quantile(mx,.95,method="higher"))
    table=pd.DataFrame(records)
    table["block_se"]=sigma
    table["family_critical"]=critical
    table["low"]=table.gain-critical*sigma
    table["high"]=table.gain+critical*sigma
    return table


def gains(book):
    issued=book.loc[book.feature_supported].copy()
    y=issued.event
    by_method={}
    for method in ["price_vol","simple"]:
        ref,add=issued[method],issued.additive
        resolved=(ref-y)**2-(add-y)**2
        zero=ref**2-add**2
        one=(ref-1)**2-(add-1)**2
        by_method[method]={"resolved":resolved,"adverse":resolved.fillna(np.minimum(zero,one)),
                           "favorable":resolved.fillna(np.maximum(zero,one))}
    bounds,annual,daily=[],[],[]
    for basis in ["resolved","adverse","favorable"]:
        groups={key:values[basis].groupby(issued.date_id).mean().dropna() for key,values in by_method.items()}
        bounds.append(intervals(groups).assign(outcome_treatment=basis,primary_family=basis=="adverse"))
        for method,s in groups.items():
            dates=pd.to_datetime(s.index.to_numpy(),unit="D")
            day_tab=pd.DataFrame({"date":dates.strftime("%Y-%m-%d"),"date_id":s.index.to_numpy(),
                                  "comparator":method,"outcome_treatment":basis,"gain":s.to_numpy()})
            daily.append(day_tab)
            for year,vec in s.groupby(dates.year):
                annual.append({"year":int(year),"comparator":method,"outcome_treatment":basis,
                               "days":len(vec),"gain":float(vec.mean())})
    return pd.concat(bounds,ignore_index=True), pd.DataFrame(annual),pd.concat(daily,ignore_index=True)


def alert_tables(book, thresholds):
    summary,reliability,losses=[],[],[]
    for period,s in [("all",book),("2022",book[book.year==2022]),("2023",book[book.year==2023])]:
        issued=s[s.feature_supported]
        known=issued[issued.event.notna()]
        event=known.event.eq(1)
        n_days=int(s.date.nunique())
        assert int(known.date.nunique())==n_days or len(known)<len(s)
        for method in METHODS:
            flagged=issued[f"{method}_alert"].astype(bool)
            graded_flag=known[f"{method}_alert"].astype(bool)
            assert np.array_equal(flagged,issued[method].ge(thresholds[method]))
            true=int((event&graded_flag).sum())
            false=int((~event&graded_flag).sum())
            missed=int((event&~graded_flag).sum())
            loss=(known[method]-known.event)**2
            losses.append({"period":period,"method":method,"graded":len(known),
                           "mean_session_brier":loss.groupby(known.date_id).mean().mean()})
            total_alerts=int(flagged.sum())
            summary.append({"period":period,"method":method,"threshold":thresholds[method],"scheduled":len(s),
                "sessions":n_days,"issued":len(issued),"graded":len(known),"unknown":len(issued)-len(known),
                "events":int(event.sum()),"incidence":float(event.mean()),"mean_predicted":float(known[method].mean()),
                "alerts":total_alerts,"alerts_per_session":total_alerts/n_days,"alert_fraction":float(flagged.mean()),
                "hits":true,"false_alerts":false,"false_per_session":false/n_days,"missed":missed,"missed_per_session":missed/n_days,
                "alert_unknown":total_alerts-true-false,"nonalert_unknown":len(issued)-len(known)-(total_alerts-true-false),
                "precision":true/(true+false) if true+false else None,
                "recall":true/(true+missed) if true+missed else None})
            # Stored intervals are [i/10,(i+1)/10); the last contains probability one.
            edges=np.arange(11)/10.
            bins=np.minimum(np.searchsorted(edges,issued[method].to_numpy(),side="right")-1,9)
            for i in range(10):
                g=issued.iloc[np.flatnonzero(bins==i)]
                v=g[g.event.notna()]
                reliability.append({"period":period,"method":method,"lower":i/10,"upper":(i+1)/10,
                    "issued":len(g),"graded":len(v),"unknown":len(g)-len(v),"events":int(v.event.sum()),
                    "mean_p_issued":g[method].mean(),"mean_p_graded":v[method].mean(),"event_rate":v.event.mean()})
    return pd.DataFrame(summary),pd.DataFrame(reliability),pd.DataFrame(losses)


def selfcheck():
    # Hand-check both possible missing-label assignments and the equal-day weight.
    f=pd.DataFrame({"t":range(6),"date_id":[19000]*4+[19028]*2,"event":[1.,1.,0.,np.nan,0.,0.],
                    "feature_supported":[True]*6,"price_vol":[.4]*6,"simple":[.2]*6,"additive":[.7]*6})
    c,_,_=gains(f)
    ix=c.set_index(["outcome_treatment","comparator"])
    # y=1 gives +.27, y=0 gives -.33 for the first comparator.
    assert abs(ix.loc[("resolved","price_vol"),"gain"]-((.27+.27-.33)/3-.33)/2)<1e-14
    assert abs(ix.loc[("adverse","price_vol"),"gain"]-((.27+.27-.33-.33)/4-.33)/2)<1e-14
    assert abs(ix.loc[("favorable","price_vol"),"gain"]-((.27+.27-.33+.27)/4-.33)/2)<1e-14
    assert (c.low<=c.gain).all() and (c.high>=c.gain).all()


def lock():
    verify("PARITY_LOCK.json")
    selfcheck()
    seal("SCORE_SPEC_LOCK.json",["grade.py","PARITY_LOCK.json"],scoring_code_exercised="constructed six-row missing-label fixture",
         comparator_family=["price_vol","simple"],primary_intervals="adverse labels",
         block_anchor="2021-12-27",block_days=28,rademacher_draws=8192,seed=291129,quantile="higher",
         park_criterion="adverse primary upper interval against price_vol below registered size floor",
         auxiliary_families=["resolved","favorable"],labels_opened=0)


def settle():
    verify("FORECAST_LOCK.json")
    verify("SCORE_SPEC_LOCK.json")
    settings=read(PRE/"FROZEN_SETTINGS.json")
    book=pd.read_parquet(ROOT/"FORECASTS.parquet")
    assert book.date.min()>="2022-01-01" and book.date.max()<"2024-01-01"
    days=[date.fromisoformat(s) for s in sorted(book.date.unique())]
    prices,source=source_days(days,"settle")
    original_source=pd.read_csv(ROOT/"DAILY_SOURCE_BINDINGS.csv").set_index("date")
    pd.testing.assert_frame_equal(source,original_source.loc[source.date].reset_index(),check_dtype=False)
    enter,ok_e=clock_quotes(prices,book["fill"].to_numpy(),"open")
    leave,ok_x=clock_quotes(prices,book["exit"].to_numpy(),"open")
    valid=ok_e&ok_x
    change=1e4*np.log(leave.sum(axis=1)/enter.sum(axis=1))
    assert np.array_equal(np.isfinite(change),valid)
    book["entry_observed"]=ok_e
    book["exit_observed"]=ok_x
    book["event"]=np.where(valid,(np.abs(change)>=10).astype(float),np.nan)
    marks=book[["date","t","fill","exit","mature","entry_observed","exit_observed","event"]].copy()
    for key,x in [("entry_bid",enter[:,0]),("entry_ask",enter[:,1]),("end_bid",leave[:,0]),("end_ask",leave[:,1]),
                  ("terminal_log_bps",change)]:
        marks[key]=x
    parquet_file("SETTLEMENT.parquet",marks)
    daily_coverage=book.assign(issued=book.feature_supported,graded=book.feature_supported&valid,
             missing_issued=book.feature_supported&~valid,events=book.event.where(book.feature_supported),
             no_entry=~ok_e,no_end=~ok_x).groupby(["date","date_id","year"],as_index=False).agg(
             scheduled=("t","size"),issued=("issued","sum"),graded=("graded","sum"),
             missing_issued=("missing_issued","sum"),events=("events","sum"),no_entry=("no_entry","sum"),no_end=("no_end","sum"))
    daily_coverage["block"]=(daily_coverage.date_id-np.datetime64("2021-12-27","D").astype(int))//28
    csv_file("DAILY_COVERAGE.csv",daily_coverage)
    interval,annual,daily=gains(book)
    alerts,reliability,loss=alert_tables(book,settings["alert_boundaries"])
    csv_file("INTERVALS.csv",interval)
    csv_file("GAIN_BY_YEAR.csv",annual)
    csv_file("DAILY_GAINS.csv",daily)
    csv_file("ALERTS.csv",alerts)
    csv_file("RELIABILITY.csv",reliability)
    csv_file("BRIER.csv",loss)
    weekly=book.assign(iso_week=pd.to_datetime(book.date).dt.strftime("%G-W%V"),graded=book.feature_supported&valid).groupby(
            "iso_week",as_index=False).agg(sessions=("date","nunique"),scheduled=("t","size"),issued=("feature_supported","sum"),
                                           graded=("graded","sum"))
    csv_file("WEEKLY_COVERAGE.csv",weekly)
    adverse=interval.query("outcome_treatment=='adverse'").set_index("comparator")
    primary=interval.query("outcome_treatment=='resolved' and comparator=='price_vol'").gain.item()
    floor=float(settings["minimum_binary_brier_gain"])
    gain_gate=bool(primary>=floor)
    two_positive=bool((adverse.low>0).all())
    verdict=("retain_for_further_alert_validation" if gain_gate and two_positive else
             "park_material_gain" if adverse.loc["price_vol","high"]<floor else "inconclusive")
    names=["FORECAST_LOCK.json","SCORE_SPEC_LOCK.json","SETTLEMENT.parquet","DAILY_COVERAGE.csv","INTERVALS.csv",
           "GAIN_BY_YEAR.csv","DAILY_GAINS.csv","ALERTS.csv","RELIABILITY.csv","BRIER.csv","WEEKLY_COVERAGE.csv"]
    seal("RESULTS_LOCK.json",names,protocol_verdict=verdict,minimum_gain=floor,size_gate_met=gain_gate,
         both_adverse_lower_bounds_positive=two_positive,scheduled=len(book),issued=int(book.feature_supported.sum()),
         unsupported=int((~book.feature_supported).sum()),issued_and_graded=int((book.feature_supported&valid).sum()),
         issued_missing_target=int((book.feature_supported&~valid).sum()),all_scheduled_with_endpoints=int(valid.sum()),
         all_scheduled_known_events=int(book.event.sum()),weeks=len(weekly),instrument="USATECHIDXUSD",
         reserve_from="2024-01-01",new_fits=0)
    print(verdict,interval[["comparator","outcome_treatment","gain","low","high"]].to_string(index=False),sep="\n")


if __name__=="__main__":
    {"lock":lock,"settle":settle}[sys.argv[1]]()
