"""Independent predictive and execution endpoints for the locked model comparison."""
from common import *
import sys
import numpy as np
import pandas as pd


def interval(series):
    first=np.datetime64("2018-01-01","D").astype(int)
    end=np.datetime64("2021-12-20","D").astype(int)
    blocks=(end-first)//28+1
    draws=np.random.default_rng(291129).choice([-1.,1.],size=(8192,blocks))
    estimates=[];z=[]
    for comp,s in series.items():
        s=s.dropna().sort_index()
        i=(s.index.to_numpy(dtype=int)-first)//28
        assert np.all((i>=0)&(i<blocks))
        cnt=np.bincount(i,minlength=blocks)
        tot=np.bincount(i,weights=s.to_numpy(float),minlength=blocks)
        n=len(s);used=int((cnt>0).sum());mean=float(s.mean())
        inf=(tot-mean*cnt)*np.sqrt(used/(used-1))/n if used>=2 else np.zeros(blocks)
        se=float(np.linalg.norm(inf))
        z.append(inf/se if se>1e-15 else np.zeros(blocks))
        yr=s.groupby(pd.to_datetime(s.index.to_numpy(),unit="D").year).mean()
        estimates.append({"comparator":comp,"mean":mean,"sessions":n,"blocks":used,"se":se,**{f"y{k}":v for k,v in yr.items()}})
    critical=float(np.quantile(np.max(np.abs(draws@np.stack(z).T),axis=1),.95,method="higher"))
    d=pd.DataFrame(estimates);d["critical"]=critical
    d["low"]=(d["mean"]-critical*d.se).where(d.blocks>=2)
    d["high"]=(d["mean"]+critical*d.se).where(d.blocks>=2)
    return d


def loss(p,y,name):
    if name=="brier":
        return (p-y)**2
    p=np.clip(p,1e-12,1-1e-12)
    return -np.where(y==1,np.log(p),np.log1p(-p))


def compare(f):
    ds=[];di=[]
    for name in ["brier","logloss"]:
        for treatment in ["resolved","adverse","favorable"]:
            series={}
            for cmp in ["A","B","D"]:
                a=loss(f[cmp],f.ylo,name)-loss(f.C,f.ylo,name)
                b=loss(f[cmp],f.yhi,name)-loss(f.C,f.yhi,name)
                if treatment=="resolved":
                    x=np.where(f.ylo==f.yhi,a,np.nan)
                elif treatment=="adverse":
                    x=np.minimum(a,b)
                else:
                    x=np.maximum(a,b)
                d=pd.DataFrame({"date_id":f.date_id.to_numpy(),"value":np.asarray(x)}).groupby("date_id").value.mean()
                series[cmp]=d
                ds.append(d.rename("value").reset_index().assign(metric=name,treatment=treatment,comparator=cmp))
            di.append(interval(series).assign(metric=name,treatment=treatment))
    return pd.concat(di,ignore_index=True),pd.concat(ds,ignore_index=True)


def all_periods(f):
    yield "all",f
    for year,g in f.groupby("year"):
        yield str(year),g


def levels(f):
    scores=[];bins=[]
    for period,g in all_periods(f):
        known=g[g.ylo==g.yhi]
        for m in ARMS:
            y=known.ylo.to_numpy();p=known[m].to_numpy()
            bins_id=np.minimum(np.searchsorted(np.arange(11)/10.,g[m].to_numpy(),side="right")-1,9)
            reliability=0.
            for i in range(10):
                b=g.iloc[np.flatnonzero(bins_id==i)]
                k=b[b.ylo==b.yhi]
                bins.append({"period":period,"arm":m,"low":i/10,"high":(i+1)/10,"issued":len(b),"known":len(k),"ambiguous":len(b)-len(k),
                    "mean_p":k[m].mean(),"observed":k.ylo.mean(),"mean_p_issued":b[m].mean(),"distinct_sessions":b.date_id.nunique()})
                if len(k):
                    reliability+=len(k)*abs(k[m].mean()-k.ylo.mean())/len(known)
            brier=pd.Series(loss(p,y,"brier")).groupby(known.date_id.to_numpy()).mean().mean()
            log=pd.Series(loss(p,y,"logloss")).groupby(known.date_id.to_numpy()).mean().mean()
            scores.append({"period":period,"arm":m,"issued":len(g),"graded":len(known),"unknown":len(g)-len(known),
                "issued_dates":g.date_id.nunique(),"graded_dates":known.date_id.nunique(),"events_known":int(y.sum()),
                "mean_p_graded":p.mean(),"observed_graded":y.mean(),"min_possible_events_all":int(g.ylo.sum()),
                "max_possible_events_all":int(g.yhi.sum()),"equal_session_brier":brier,"equal_session_logloss":log,
                "mean_abs_fixed_bin_gap_graded":reliability})
    return pd.DataFrame(scores),pd.DataFrame(bins)


def cash_prices(side,x0,x1):
    entry=x0+side*.375
    exit_px=x1-side*.375
    net=side*(exit_px-entry)-.61
    return 1e4*net/entry, 1e4*(net-.25)/(entry+side*.125)


def cashbooks(book):
    daily=[];orders=[]
    for (day,dayid,year),sub in book.groupby(["date","date_id","year"],sort=True):
        assert len(sub)==71
        for m in ARMS:
            busy=-1;known_net=[];stress=[];unresolved=0;blocked=0;signals=0;accepted=0
            for r in sub.itertuples(index=False):
                if not r.eligible or not getattr(r,m+"_flag") or r.side==0:
                    continue
                signals+=1
                if r.t<=busy:
                    blocked+=1
                    continue
                accepted+=1
                if not np.isfinite(r.mid_entry+r.mid_exit):
                    unresolved+=1;busy=r.session_end-1
                    orders.append((day,dayid,year,m,r.t,r.side,busy,"entry_unknown" if not np.isfinite(r.mid_entry) else "exit_unknown",np.nan,np.nan))
                else:
                    net,st=cash_prices(r.side,r.mid_entry,r.mid_exit);busy=r.t+31
                    known_net.append(net);stress.append(st)
                    orders.append((day,dayid,year,m,r.t,r.side,busy,"priced",net,st))
            assert signals==blocked+accepted
            daily.append({"date":day,"date_id":dayid,"year":year,"arm":m,"scheduled":len(sub),"signals":signals,
                "accepted":accepted,"blocked":blocked,"unknown":unresolved,"priced":len(known_net),
                "known_net":sum(known_net),"net":sum(known_net) if not unresolved else np.nan,
                "known_stress":sum(stress),"stress":sum(stress) if not unresolved else np.nan})
    od=pd.DataFrame(orders,columns=["date","date_id","year","arm","t","side","release_t","status","net","stress"])
    days=pd.DataFrame(daily);summ=[]
    for period,q in all_periods(days):
        for arm,z in q.groupby("arm"):
            t=od[od.arm.eq(arm)]
            if period!="all":
                t=t[t.year==int(period)]
            v=t[t.status=="priced"];win=v[v.net>0].net;los=v[v.net<0].net
            summ.append(dict(period=period,arm=arm,scheduled_days=len(z),scheduled=int(z.scheduled.sum()),signals=int(z.signals.sum()),
                accepted=len(t),priced=len(v),unknown=int(z.unknown.sum()),incomplete_days=int(z.net.isna().sum()),
                trade_days=v.date_id.nunique(),win_count=len(win),loss_count=len(los),scratch_count=int(v.net.eq(0).sum()),
                hit_rate=len(win)/len(v) if len(v) else np.nan,avg_win=win.mean(),avg_loss_abs=-los.mean(),
                payoff_ratio=win.mean()/(-los.mean()) if len(win) and len(los) else np.nan,net_per_priced_trade=v.net.mean(),
                known_subtotal_per_all_scheduled_day=z.known_net.sum()/len(z),complete_date_normal_mean=z.net.mean(),
                complete_date_stress_mean=z.stress.mean(),all_scheduled_mean=z.net.mean() if z.net.notna().all() else np.nan,
                all_scheduled_stress=z.stress.mean() if z.stress.notna().all() else np.nan,
                missing_net_bp_each_to_break_even=-z.known_net.sum()/z.unknown.sum() if z.unknown.sum() else np.nan))
    pivot=days.pivot(index="date_id",columns="arm",values="net")
    comparisons={k:pivot.C-pivot[k] for k in ["A","B","D"]}
    comparisons["cash"]=pivot.C
    return days,od,pd.DataFrame(summ),interval(comparisons)


def fixtures():
    p=np.array([.4,.4,.4]);q=np.array([.7,.7,.7])
    z=np.array([0,1,0]);zz=np.array([0,1,1])
    a=loss(p,z,"brier")-loss(q,z,"brier");b=loss(p,zz,"brier")-loss(q,zz,"brier")
    np.testing.assert_allclose(np.minimum(a,b),[-.33,.27,-.33],rtol=0,atol=1e-14)
    np.testing.assert_allclose(np.maximum(a,b),[-.33,.27,.27],rtol=0,atol=1e-14)
    assert cash_prices(1,10000,10000)[0]<0 and cash_prices(-1,10000,10000)[1]<cash_prices(-1,10000,10000)[0]
    return True


def run():
    verify("FORECAST_LOCK.json");verify("FORWARD_LABEL_LOCK.json");verify("SCORER_LOCK.json");assert fixtures()
    forecasts=pd.read_parquet(ROOT/"FORECASTS.parquet")
    y=pd.read_parquet(ROOT/"FORWARD_LABELS.parquet")
    book=forecasts.merge(y,on=["date","date_id","year","t"],validate="one_to_one",how="inner")
    assert len(book)==len(forecasts)==len(y)
    f=book[book.eligible]
    a,g=levels(f);ci,ds=compare(f)
    dd,od,cs,ic=cashbooks(book)
    for n,obj in [("PROBABILITY_LEVELS.csv",a),("RELIABILITY.csv",g),("PAIRED_INTERVALS.csv",ci),
        ("CASH_LEVELS.csv",cs),("CASH_INTERVALS.csv",ic)]:
        csvout(n,obj)
    for n,obj in [("DAILY_PROBABILITY_GAINS.parquet",ds),("SESSION_BOOKS.parquet",dd),("ORDERS.parquet",od)]:
        pqout(n,obj)
    primary=ci[(ci.metric=="brier")&(ci.treatment=="adverse")]
    passed=bool(primary.low.gt(0).all()) and len(primary)==3
    seal("RESULTS_LOCK.json",["SCORER_LOCK.json","FORECAST_LOCK.json","FORWARD_LABEL_LOCK.json","PROBABILITY_LEVELS.csv",
         "RELIABILITY.csv","PAIRED_INTERVALS.csv","CASH_LEVELS.csv","CASH_INTERVALS.csv","DAILY_PROBABILITY_GAINS.parquet",
         "SESSION_BOOKS.parquet","ORDERS.parquet"],nomination_increment_over_all_controls=passed,scheduled=len(book),
         issued=len(f),graded=int(f.ylo.eq(f.yhi).sum()),cash_model_sides="fixed HMA20 slope sign",reserve_sealed_from="2022-01-01")
    print("Nomination gate",passed)
    print(primary[["comparator","mean","low","high"]].to_string(index=False))
    print(cs.query("period=='all'")[["arm","priced","unknown","complete_date_normal_mean","complete_date_stress_mean"]].to_string(index=False))


if __name__=="__main__":
    if sys.argv[1:]==["fixture"]:
        print("Scoring fixtures",fixtures())
    else:
        run()
