"""Independently rebuild quote labels, probability calls and familywise intervals."""
from datetime import datetime
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from scipy.stats import t as student
import replication_data as d
from asym_scores import Cell

ORIGIN=int(pd.Timestamp("2018-01-01",tz="UTC").timestamp()*1000)


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-10,atol=2e-10,equal_nan=True)


def inspect_calendar(market,table,other,sch):
    base=d.calendar(market)
    times=table[table.eligible].decision_ms.to_numpy()//d.MIN
    old=base.loc[base.eligible,"decision_ms"].to_numpy()//d.MIN
    other_times=other[other.eligible].decision_ms.to_numpy()//d.MIN
    def shared(pool,hi):
        sampled=np.unique((pool[:,None]+np.arange(-1,hi+1)).ravel())
        return np.isin(times[:,None]+np.arange(-1,17),sampled).any(axis=1).sum()
    assert shared(old,16)==shared(other_times,16)==0
    assert shared(old,46)==(0 if sch=="separate" else len(times))
    zone=ZoneInfo("Europe/London" if market in d.FX else "America/New_York")
    if sch=="separate":
        expected=["13:00","14:00","15:00","16:00"] if market in d.FX else ["09:45","10:30","11:15","12:00"]
    else:
        expected=["09:20","10:20","11:20","12:20"] if market in d.FX else ["13:05","13:50","14:35","15:20"]
    stamps=pd.to_datetime(table.decision_ms,unit="ms",utc=True).dt.tz_convert(zone)
    np.testing.assert_array_equal(stamps.dt.strftime("%H:%M"),np.asarray(expected)[table.slot])
    same(table.decision_ms-table.support_15_close_ms,0 if sch=="separate" else 5*d.MIN)


def verify_marks(tape,y):
    at=y.decision_ms.to_numpy()
    def read(stamps,kind):
        original_shape=stamps.shape
        idx=tape.index.get_indexer(stamps.ravel())
        pos=idx.clip(0)
        bid=tape.x["bid_"+kind][pos]
        ask=tape.x["ask_"+kind][pos]
        valid=(idx>=0)&tape.valid[pos]
        mid=np.rint(bid*tape.unit)+np.rint(ask*tape.unit)
        return tuple(z.reshape(original_shape) for z in (bid,ask,mid,valid))
    _,_,baseline,k=read(at-d.MIN,"close")
    _,_,nexts,seen=read(at[:,None]+d.MIN*np.arange(15),"close")
    seen &= k[:,None]
    complete=seen.all(axis=1)
    path=np.c_[np.zeros(len(at)),np.where(seen,1e4*np.log(nexts/baseline[:,None]),np.nan)]
    u=np.where(k,np.nanmax(path,axis=1),np.nan)
    down=np.where(k,-np.nanmin(path,axis=1),np.nan)
    same(u,y.partial_up)
    same(down,y.partial_down)
    same(np.where(complete,u,np.nan),y.u)
    same(np.where(complete,down,np.nan),y.d)
    same(complete,y.complete)
    eb,ea,_,entry=read(at+d.MIN,"open")
    xb,xa,_,exit_ok=read(at+16*d.MIN,"open")
    if tape.market not in d.FX:
        entry &= ea>eb
        exit_ok &= xa>xb
    same(entry,y.entry_seen);same(exit_ok,y.exit_seen)
    for raw,key,ok in ((eb,"entry_bid",entry),(ea,"entry_ask",entry),(xb,"exit_bid",exit_ok),(xa,"exit_ask",exit_ok)):
        same(np.where(ok,raw,np.nan),y[key])
    em=(eb+ea)/2;xm=(xb+xa)/2
    for side,sign in (("long",1),("short",-1)):
        if tape.market in d.FX:
            en,ex=(ea,xb) if sign==1 else (eb,xa)
            net=1e4*(sign*(ex/en-1)-.00005*(ex/en+1))
        else:
            mult,fee=(5,4.97) if tape.market=="USA500" else (2,2.72)
            net=1e4*(sign*(xm-em)-fee/mult)/(em+sign*.375)
        same(np.where(entry&exit_ok,net,np.nan),y[side])
    true=np.select([~(entry&exit_ok),y.long>0,y.short>0],[-1,2,0],default=1)
    same(true,y.profitable)


def verify_model(market,inp,calls,fit,source):
    c=calls.merge(inp[["decision_ms",*d.BASE,*d.HIST]],on="decision_ms",validate="one_to_one")
    for yr in (2017,2018):
        model=fit["stages"][yr]
        orig=source["stages"][yr]
        assert model["original"]==orig["original"]
        info=model["info"]
        assert pd.Timestamp(info["train_last_label_ms"],unit="ms",tz="UTC").year<=yr-2
        assert pd.Timestamp(info["cal_last_label_ms"],unit="ms",tz="UTC").year<=yr-1
        f=c[c.year.eq(2017) if yr==2017 else c.year.ge(2018)].reset_index(drop=True)
        width=model["original"]
        linear=width["model"]
        mat=f[width["recipe"]["base"]].to_numpy(float)
        z=np.clip((mat-np.array(linear["mu"]))/linear["sd"],-8,8)
        rv=np.clip(np.exp(np.clip(z@linear["w"]+linear["a"],-9,9))*width["mean_factor"],1e-5,1e4)
        same(np.sqrt(rv)*width["band_factors"][-1],f.width)
        s=f.iloc[np.unique(np.linspace(0,len(f)-1,31,dtype=int))].copy()
        z=s[d.BASE+d.HIST].to_numpy(float)
        qu=np.maximum(.025,np.expm1(model["qu"].predict(z)))
        qd=np.maximum(.025,np.expm1(model["qd"].predict(z)))
        s["amount"]=(qu+qd)/2
        same(s.tilt,2*np.clip(qu/(qu+qd),.1,.9)-1)
        for arm,head in fit["models"].items():
            mdl,classes,count=head["classifier"]["profitable"]
            px=np.full((len(s),3),.5/(count+1.5))
            if mdl is None:px[:,classes[0]]+=count/(count+1.5)
            else:px[:,mdl.classes_]+=mdl.predict_proba(s[head["columns"]].to_numpy(float))*count/(count+1.5)
            same(px,s[[arm+"."+k for k in ("short","neither","long")]])
    if "decision_train_last_maturity_ms" in fit:
        assert pd.Timestamp(fit["decision_train_last_maturity_ms"],unit="ms",tz="UTC").year==2016
    for arm in d.ARMS:
        m=c.m0.to_numpy();implied=m*(1+c[arm+".gross_bps"].to_numpy()/1e4)
        if market in d.FX:
            bid,ask=c.at_bid.to_numpy(),c.at_ask.to_numpy()
            long=(implied*bid/m-ask)-.00005*(implied*bid/m+ask)
            short=(bid-implied*ask/m)-.00005*(implied*ask/m+bid)
        else:
            mult,cost=(5,4.97) if market=="USA500" else (2,2.72)
            long=(implied-m)*mult-cost
            short=(m-implied)*mult-cost
        same(np.where(long>0,1,np.where(short>0,-1,0)),c[arm+".action"])
    return len(c)*len(d.ARMS)


def calculate(f,claim,ctrl):
    if claim=="down_pinball":
        budget,alt=ctrl.split("_")
        w=f.width.to_numpy() if budget=="retained" else f.matched_width.to_numpy()
        split=w*(1-f.tilt.to_numpy())
        skew={"equal":0.,"slot":f.slot_tilt.to_numpy(),"swapped":-f.tilt.to_numpy()}[alt]
        other=w*(1-skew)
        def diff(target):
            err1=target-other;err2=target-split
            return np.where(err1<0,-.1*err1,.9*err1)-np.where(err2<0,-.1*err2,.9*err2)
        ok=f.complete.to_numpy()
        g=diff((f.d/f.b).to_numpy())
        bound=np.minimum(diff((f.partial_down/f.b).to_numpy()),.9*(split-other))
    else:
        q1=f[["split."+k for k in ("short","neither","long")]].to_numpy()
        q0=f[[ctrl+"."+k for k in ("short","neither","long")]].to_numpy()
        target=f.profitable.to_numpy(int)
        ok=target>=0
        if claim=="short_brier":
            diff=(q0[:,0]**2-q1[:,0]**2)[:,None]-2*(q0[:,0]-q1[:,0])[:,None]*np.array([1.,0.,0.])
        else:
            diff=np.log(q1/q0)
        g=diff[np.arange(len(f)),np.maximum(0,target)]
        bound=diff.min(axis=1)
    return g,ok,np.where(ok,g,bound)


def verify_stats(market,sch,version,f,rows,influence):
    block=(f.decision_ms.to_numpy()-ORIGIN)//(28*d.DAY)
    for r in rows.itertuples():
        gain,ok,lo=calculate(f,r.claim,r.control)
        assert ok.sum()==r.known
        avg=gain[ok].mean()
        same(avg,r.gain);same(lo.mean(),r.worst_missing_point)
        ids=np.unique(block[ok])
        for i in ids:
            use=ok&(block==i)
            influence[r.Index,i]=len(gain[use])*(gain[use].mean()-avg)/ok.sum()*np.sqrt(len(ids)/(len(ids)-1))
        same(np.linalg.norm(influence[r.Index]),r.se)


def date_readback(m,claim,new):
    cell=Cell(m,5)
    if claim=="down_pinball":
        old,ok,_,_=cell.band_result("down","retained","equal")
        control="retained_equal"
    else:
        old,ok,_,_=cell.probability_result("profitable","lower" if claim=="short_brier" else "log","pooled")
        control="pooled"
    g,available,_=calculate(new,claim,control)
    earlier=pd.DataFrame(dict(anchor_ms=cell.f.decision_ms,old=np.where(ok,old,np.nan)))
    both=pd.DataFrame(dict(anchor_ms=new.anchor_ms,new=np.where(available,g,np.nan))).merge(earlier,on="anchor_ms").dropna()
    both["day"]=both.anchor_ms//d.DAY
    daily=both.groupby("day")[["old","new"]].mean()
    delta=(both.new-both.old).to_numpy()
    blocks=(both.anchor_ms.to_numpy()-ORIGIN)//(28*d.DAY)
    idx=np.unique(blocks)
    se=np.sqrt(len(idx)/(len(idx)-1)*sum(((delta[blocks==i]-delta.mean()).sum())**2 for i in idx))/len(delta)
    margin=student.ppf(.975,len(idx)-1)*se
    return dict(market=m,claim=claim,matched_slots=len(both),matched_days=len(daily),daily_old_new_corr=daily.old.corr(daily.new),
        original_gain=both.old.mean(),new_gain=both.new.mean(),difference=delta.mean(),
        descriptive_point_low=delta.mean()-margin,descriptive_point_high=delta.mean()+margin)


def main():
    d.verify("FORECAST_SEAL.json")
    seal=datetime.fromisoformat(d.load(d.ROOT/"FORECAST_SEAL.json")["utc"]).timestamp()
    scores=pd.read_csv(d.ROOT/"CONTRASTS.csv")
    inf=np.zeros((len(scores),52))
    mark_count=decision_count=0
    matched=[]
    for m in d.MARKETS:
        tape=d.Tape(m)
        source=joblib.load(d.SOURCE/f"FITS_{m}_5.joblib")
        inputs={s:pd.read_parquet(d.ROOT/f"INPUT_{m}_{s}.parquet") for s in d.SCHEDULES}
        for s in d.SCHEDULES:
            ypath=d.ROOT/f"FORWARD_{m}_{s}.parquet"
            assert ypath.stat().st_mtime>seal
            y=pd.read_parquet(ypath)
            inspect_calendar(m,inputs[s],inputs["nearby" if s=="separate" else "separate"],s)
            verify_marks(tape,y)
            mark_count+=len(y)
            previous=None
            for version in d.VERSIONS:
                call=pd.read_parquet(d.ROOT/f"CALL_{m}_{s}_{version}.parquet")
                fit=source if version=="frozen" else joblib.load(d.ROOT/f"FIT_{m}_{s}.joblib")
                decision_count+=verify_model(m,inputs[s],call,fit,source)
                if previous is None:previous=call.width.to_numpy()
                else:np.testing.assert_array_equal(previous,call.width.to_numpy())
                f=call[call.year.ge(2018)].merge(y.drop(columns="year"),on="decision_ms",validate="one_to_one")
                rows=scores[scores.market.eq(m)&scores.schedule.eq(s)&scores.version.eq(version)]
                verify_stats(m,s,version,f,rows,inf)
                if s=="separate" and version=="frozen":
                    matched.extend(date_readback(m,c,f) for c in d.CLAIMS[m])
        print("Verified",m,flush=True)
    sd=np.linalg.norm(inf,axis=1)
    rng=np.random.default_rng(281126)
    stats=[np.max(abs(rng.choice([-1,1],size=(512,52))@(inf/sd[:,None]).T),axis=1) for _ in range(16)]
    critical=np.quantile(np.concatenate(stats),.95,method="higher")
    same(scores.joint_low,scores.gain-critical*sd)
    same(scores.joint_high,scores.gain+critical*sd)
    reg=pd.read_csv(d.ROOT/"REGISTRY.csv")
    for row in reg.itertuples():
        group=scores[scores.market.eq(row.market)&scores.schedule.eq(row.schedule)&scores.version.eq(row.version)&scores.claim.eq(row.claim)]
        directional=(group.positive_years.ge(3)&group.worst_missing_point.gt(0)&group.gain.gt(0)).all()
        stat="replicated" if directional and group.joint_low.gt(0).all() else "nominal" if directional and group.iloc[0].point_low>0 else "did_not_replicate"
        assert stat==row.tier
    d.save_csv(d.ROOT/"MATCHED_DAY_READBACK.csv",pd.DataFrame(matched))
    d.save(d.ROOT/"VERIFICATION.json",dict(status="PASS",raw_eligible_forward_path_and_cash_records=mark_count,
        economic_decisions_reconstructed=decision_count,source_and_refit_probability_probe_clocks=3*2*2*2*31,
        simultaneous_intervals_reproduced=len(scores),dispositions_reproduced=len(reg),
        unchanged_retained_half_width_all_forecasts=True,forecast_seal_precedes_all_new_forward_artifacts=True))
    print("PASS",mark_count,decision_count,len(scores),len(reg))


if __name__=="__main__":
    main()
