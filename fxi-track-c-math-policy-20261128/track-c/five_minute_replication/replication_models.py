"""Freeze exact discovery models and unchanged-recipe, relocated-schedule refits."""
from io import BytesIO
import sys
import replication_data as d
import numpy as np
import pandas as pd
import joblib
from asym_models import earlier, first_stage, generate, predicted, head_fit
from asym_scores import Cell


def reproduce_scores(market):
    source=pd.read_csv(d.SOURCE/"CONTRASTS.csv")
    cell=Cell(market,5)
    out=[]
    for name in d.CLAIMS[market]:
        if name=="down_pinball":
            for budget in ("retained","matched"):
                for ctrl in ("equal","slot","swapped"):
                    vec,ok,_,_=cell.band_result("down",budget,ctrl)
                    out.append((name,"band_down",budget+"_"+ctrl,float(vec[ok].mean())))
        else:
            method="lower" if name=="short_brier" else "log"
            for ctrl in d.CONTROLS:
                vec,ok,_,_=cell.probability_result("profitable",method,ctrl)
                out.append((name,"profitable_"+method,ctrl,float(vec[ok].mean())))
    result=[]
    for name,claim,ctrl,mean in out:
        match=source[source.market.eq(market)&source.frame.eq(5)&source.claim.eq(claim)&source.control.eq(ctrl)].iloc[0]
        np.testing.assert_allclose(mean,match.gain,rtol=1e-11,atol=1e-12)
        result.append(dict(market=market,claim=name,control=ctrl,original_gain=mean,original_joint_low=match.joint_low,
                           original_joint_high=match.joint_high))
    return pd.DataFrame(result)


def flatten(pred):
    data={}
    for key in ("decision_ms","year","slot","b","m0","at_bid","at_ask","cost","width","matched_width",
                "tilt","slot_tilt","raw_share","raw_up","raw_down"):
        data[key]=pred[key]
    for arm in d.ARMS:
        probs=pred[arm+".profitable"]
        for j,kind in enumerate(("short","neither","long")):data[arm+"."+kind]=probs[:,j]
        for k in ("action","long_value","short_value","gross_bps"):data[arm+"."+k]=pred[arm+"."+k]
    return pd.DataFrame(data)


def generate_two_periods(market, f, fits):
    parts=[]
    for year in (2017,2018):
        mask=f.year.eq(2017) if year==2017 else f.year.ge(2018)
        part=f[f.joint&mask]
        stage=fits["stages"][year]
        call=flatten(predicted(market,5,generate(stage,part),fits["models"]))
        assert np.array_equal(call.decision_ms,part.decision_ms)
        call["anchor_ms"]=part.anchor_ms.to_numpy()
        call["support_15_close_ms"]=part.support_15_close_ms.to_numpy()
        parts.append(call)
    return pd.concat(parts,ignore_index=True)


def refit(market, full, labels, source):
    past=full[full.eligible&full.year.lt(2018)].merge(labels.drop(columns="year"),on="decision_ms",validate="one_to_one")
    stages={}
    stack=[]
    for year in (2015,2016,2017,2018):
        stage=first_stage(market,5,year,past,full)
        stage["original"]=source["stages"][year]["original"]
        stage["info"]["original_source"]="unchanged original stage at this vintage"
        stages[year]=stage
        if year<=2016:
            target=past[past.supported&past.year.eq(year)]
            assert stage["info"]["cal_last_label_ms"]<target.decision_ms.min()
            stack.append(generate(stage,target))
    train=earlier(pd.concat(stack,ignore_index=True),full,2015,2016)
    assert train.decision_ms.max()+17*d.MIN<int(pd.Timestamp("2017-01-01",tz="UTC").timestamp())*1000
    return dict(stages=stages,models={name:head_fit(train,cols) for name,cols in d.MENUS.items()},
                decision_train_rows=len(train),decision_train_last_maturity_ms=int(train.decision_ms.max()+17*d.MIN))


def make_reference(rehearsal, labels):
    past=rehearsal.merge(labels[["decision_ms","profitable"]],on="decision_ms",validate="one_to_one")
    good=past.profitable.ge(0)
    assert (past.year==2017).all()
    rates=[]
    for slot in range(4):
        subset=past[good&past.slot.eq(slot)]
        n=np.bincount(subset.profitable.to_numpy(int),minlength=3)
        rates.append(dict(slot=slot,n=int(n.sum()),class_counts=n.tolist(),p=((n+.5)/(n.sum()+1.5)).tolist()))
    edges={}
    for cls in ("short","neither","long"):
        cuts=np.quantile(past["pooled."+cls],[.2,.4,.6,.8])
        edges[cls]=np.unique(cuts).tolist()
    return dict(slot_rates=rates,bin_edges=edges)


def fit_market(market):
    d.verify("IMPLEMENTATION.json")
    d.verify(f"PRIOR_SEAL_{market}.json")
    source=joblib.load(d.SOURCE/f"FITS_{market}_5.joblib")
    d.save_csv(d.ROOT/f"ORIGINAL_{market}.csv",reproduce_scores(market))
    for sch in d.SCHEDULES:
        f=pd.read_parquet(d.ROOT/f"INPUT_{market}_{sch}.parquet")
        prior=pd.read_parquet(d.ROOT/f"PRIOR_{market}_{sch}.parquet")
        local=refit(market,f,prior,source)
        buf=BytesIO()
        joblib.dump(local,buf,compress=3)
        d.put(d.ROOT/f"FIT_{market}_{sch}.joblib",buf.getvalue())
        old=None
        for version,fit in (("frozen",source),("refit",local)):
            y=generate_two_periods(market,f,fit)
            if old is None:
                old=y[["decision_ms","width","b"]].copy()
            else:
                for col in old:np.testing.assert_array_equal(old[col],y[col])
            for arm in d.ARMS:
                prob=y[[arm+"."+v for v in ("short","neither","long")]].to_numpy()
                np.testing.assert_allclose(prob.sum(axis=1),1.,atol=1e-12)
                assert (prob>0).all()
            rec=make_reference(y[y.year.eq(2017)],prior)
            d.save(d.ROOT/f"REFERENCE_{market}_{sch}_{version}.json",rec)
            d.save_frame(d.ROOT/f"CALL_{market}_{sch}_{version}.parquet",y)
        print(market,sch,"frozen/refit common forecasts",len(y),flush=True)


def implementation():
    d.check_base()
    names=["REGISTRATION.json","replication_data.py","replication_models.py","replication_scores.py"]
    for m in d.MARKETS:
        d.verify(f"PRIOR_SEAL_{m}.json")
        names.append(f"PRIOR_SEAL_{m}.json")
    d.seal("IMPLEMENTATION.json",names,{"new_forward_outcomes_joined":0})


def end():
    d.verify("IMPLEMENTATION.json")
    names=["IMPLEMENTATION.json"]
    for m in d.MARKETS:
        names.append(f"ORIGINAL_{m}.csv")
        for s in d.SCHEDULES:
            names.append(f"FIT_{m}_{s}.joblib")
            for v in d.VERSIONS:
                names.extend([f"CALL_{m}_{s}_{v}.parquet",f"REFERENCE_{m}_{s}_{v}.json"])
    assert not list(d.ROOT.glob("FORWARD_*.parquet"))
    d.seal("FORECAST_SEAL.json",names,dict(new_forward_outcomes_joined=0,unchanged_symmetric_width_all_schedules=True))


if __name__=="__main__":
    if sys.argv[1]=="code":implementation()
    elif sys.argv[1]=="seal":end()
    else:fit_market(sys.argv[1])
