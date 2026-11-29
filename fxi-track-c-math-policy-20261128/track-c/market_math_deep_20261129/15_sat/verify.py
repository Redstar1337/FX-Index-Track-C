"""Independent readback of the finite objectives, model calls and quote scope."""

from itertools import product
import sys

import study as s
import finite as f
import numpy as np
import pandas as pd

STAGES=("REGISTRATION","FIT_LOCK","FORECAST_LOCK","LABEL_LOCK","SCORE_LOCK")


def probability_readback(a,group,prior,positive,digits):
    effect=np.broadcast_to(prior[group],(len(a),3)).copy()
    for j,v in enumerate(digits):
        effect[:,positive[j]]*=np.where(a[:,j],np.exp(.45*v),1.)
    return effect/effect.sum(axis=1,keepdims=True)


def exact_fixture():
    rng=np.random.default_rng(5327)
    flags=rng.random((123,6))>.53
    group=rng.integers(4,size=len(flags))
    each=rng.random((4,3))
    prior=each/each.sum(axis=1,keepdims=True)
    y=rng.integers(3,size=len(flags))
    w=rng.uniform(.1,2.,size=len(flags))
    promote=[0,2,1,1,0,2]
    left=[]
    for dims in product(range(3),repeat=6):
        p=probability_readback(flags,group,prior,promote,dims)
        left.append(np.average(-np.log(p[np.arange(len(y)),y]),weights=w))
    exact,_=f.exact(f.grouped_inputs(flags,group,y,w),prior,promote)
    delta=float(np.max(np.abs(exact-left)))
    assert delta<=5e-14
    for clause in f.grammar():
        bits=np.array(list(product((0,1,2),repeat=len(clause.axes))),dtype="int8")
        x=np.zeros((len(bits),10),dtype="int8")
        x[:,clause.axes]=bits
        a,k=clause.apply(x)
        for i,line in enumerate(bits.tolist()):
            observed=2 not in line
            match=(tuple(line)==clause.rhs) if clause.kind=="and" else ((sum(line)%2)==clause.rhs[0])
            assert k[i]==observed and a[i]==(observed and match)
    return {"scalar_vs_compressed_729_max_abs_error":delta,"ternary_clause_truth_tables_checked":len(f.grammar())}


def fit_readback(market,bundle,info):
    x=s.features(market,"prior")
    x=x[x.phase.eq("selection")]
    y=x.merge(s.labels(x,"prior"),on=s.KEY,validate="one_to_one")
    y=y[y["mask"].isin([1,2,4])]
    assert len(y)==info["source_fold_counts"]["selection"]
    bb=s.encoded(y,bundle["thresholds"])
    law=np.array(info["fold_initial"])
    q=s.classes(y["mask"].to_numpy())
    w=s.reference.wave.weights(y.date_id)
    valid=s.frame_side(y)
    detail=[]
    graph=[(x["support_axes"],x["xor"]) for x in info["learned_relations"]]
    raw=np.array(info["fold_loss_profile"])
    orig=np.array(list(product(range(3),repeat=6)))
    active=orig>0
    violations=np.zeros(len(raw))
    for vars,rhs in graph:
        violations+=(active[:,vars].sum(axis=1)%2)!=rhs
    objectives={"unpenalized":raw,"sparse":raw+.001*active.sum(axis=1),
                "soft":raw+.001*active.sum(axis=1)+.002*violations}
    for arm in info["optimizers"]:
        n=arm["arm"]
        fit_bank, digits=bundle["logic"][n]
        if n in objectives:
            assert float(objectives[n][arm["grid_index"]])-objectives[n].min()<1e-13
        g=f.activations(bb,fit_bank)
        p=probability_readback(g,valid,law,[r["promote"] for r in fit_bank],digits)
        loss=np.average(-np.log(p[np.arange(len(q)),q]),weights=w)
        np.testing.assert_allclose(loss,arm["earlier_loss_2016"],atol=1.2e-13,rtol=0)
        detail.append({"name":n,"direct_2016_log_loss":float(loss)})
    assert bundle["models"]["logit_clauses"].n_features_in_==8
    assert bundle["models"]["logit_full"].n_features_in_==28
    return detail


def read_mask(x,start,end,u,d):
    answer=0
    for i in range(start,end+1):
        z=x[i]
        if not np.isfinite(z[0]):
            return answer|7
        if z[0]>=u:
            return answer|1
        if z[0]<=d:
            return answer|2
        if i==end:
            return answer|4
        if z[5]>=u:
            answer|=1
        if z[2]<=d:
            answer|=2
        if z[4]>=u or z[3]<=d:
            return answer
    raise AssertionError("Called a negative horizon")


def quote_audit(market,table):
    tape=s.reference.wave.source.Tape(market)
    days=s.reference.sessions(market).set_index("date_id")
    detail=[]
    for fr,pool in table[(table["mask"]>0)&table.t.ge(60)].groupby("frame"):
        x=pool.iloc[0]
        day=days.loc[x.date_id]
        a,ex=s.reference.wave.source.market_day(tape,day.open_minute,day.close_minute)
        t=int(x.t)
        sd=int(x.side)
        j=0 if sd==1 else 1
        midpoint=(a[t-1,3]+a[t-1,7])/2
        width=np.log1p(.20*day.adr/midpoint)
        np.testing.assert_allclose(x.width_bps,1e4*width,rtol=0,atol=1e-9)
        assert x.decision==day.open_minute+t
        fill=ex[j,t+1,6]
        np.testing.assert_allclose(sd*fill,x.entry,atol=1e-11,rtol=0)
        mask=read_mask(ex[j],t+1,t+60,fill*np.exp(sd*width),fill*np.exp(-sd*width))
        assert mask==x["mask"]
        ret=[]
        for n in (15,60):
            piece=a[t-n:t]
            if np.isfinite(piece).all():
                old=(piece[0,0]+piece[0,4])/2
                signed=1e4*sd*np.log(midpoint/old)
                assert int(signed>0)==x[f"return{n}_aligned"]
                ret.append(float(signed))
            else:
                assert x[f"return{n}_aligned"]==2
                ret.append(None)
        state,_=s.reference.project.lookup(market,int(fr),np.array([x.decision],dtype="int64"),sd)
        for field,bit in zip(("macd","rads_level","rads_gap"),s.BIT_NAMES[-3:],strict=True):
            value=state[field].iloc[0]
            assert (int(value>0) if np.isfinite(value) else 2)==x[bit]
        detail.append({"market":market,"frame":int(fr),"utc_decision":int(x.decision),
                       "latest_closed_source_minute":int(x.decision)-1,"opening_utc_minute":int(x.decision)+1,
                       "side":sd,"fill":float(sd*fill),"raw_open_bid_ask":a[t+1,[0,4]].tolist(),
                       "event_mask":mask,"signed_prefix_returns_15_60_bps":ret,
                       "archive_macd_and_rads_bits_matched":True})
    return detail


def held_readback(m,bundle):
    data=s.read_frame(f"CALLS_{m}.parquet").merge(s.read_frame(f"LABELS_{m}.parquet"),on=s.KEY,validate="one_to_one")
    assert (data.year.max()<=2021) and not data.duplicated(["decision","side"]).any()
    assert (data.decision.mod(15)==np.where(data.frame.eq(5),5,0)).all()
    ready=data[data.issued]
    bits=ready[list(s.BIT_NAMES)].to_numpy("int8")
    b,weights=bundle["logic"]["soft"]
    history=f.activations(bits,b)
    np.testing.assert_array_equal(history,ready[[f"exact_clause_{j}" for j in range(6)]].to_numpy())
    clean=probability_readback(history,s.frame_side(ready),bundle["baseline"],[q["promote"] for q in b],weights)
    np.testing.assert_allclose(ready[[f"soft_{j}" for j in range(3)]],clean,atol=4e-8,rtol=0)
    ledger=pd.read_csv(s.ROOT/"PAIRED_FORECAST.csv")
    score=[]
    for fr,view in ready[ready["mask"].isin((1,2,4))].groupby("frame"):
        true=s.classes(view["mask"].to_numpy())
        p=view[[f"soft_{j}" for j in range(3)]].to_numpy(float)
        q=view[[f"logit_full_{j}" for j in range(3)]].to_numpy(float)
        p/=p.sum(axis=1,keepdims=True)
        q/=q.sum(axis=1,keepdims=True)
        ii=np.arange(len(p))
        delta=np.log(p[ii,true]/q[ii,true])
        reconstructed=float(pd.Series(delta).groupby(view.date_id.to_numpy()).mean().mean())
        core=ledger[(ledger.market==m)&(ledger.frame==fr)&(ledger["test"]=="soft")&(ledger.control=="logit_full")
                    &(ledger.metric=="log_loss")&(ledger.treatment=="resolved")]
        assert len(core)==1 and int(core.resolved_sides.iloc[0])==len(view)
        np.testing.assert_allclose(reconstructed,core.gain.iloc[0],atol=1e-13,rtol=0)
        score.append({"frame":int(fr),"log_loss_gain":reconstructed,"resolved":len(view)})
    return {"predictions_recovered":len(ready),"paired_scores":score,"quote_witnesses":quote_audit(m,data)}


def main():
    for stage in STAGES:
        s.verify(stage+".json")
    suite={"finite_fixture":exact_fixture(),"reserve_decoded":False,"market":{}}
    for m in s.MARKETS:
        local=s.joblib.load(s.ROOT/f"MODEL_{m}.joblib")
        info=s.load_json(s.ROOT/f"TRAINING_{m}.json")
        suite["market"][m]={"earlier_direct_objective":fit_readback(m,local,info),
                            "held":held_readback(m,local)}
    if sys.argv[1:]==["record"]:
        s.put_json("VERIFICATION.json",suite)
    if (s.ROOT/"DELIVERY.json").exists():
        s.verify("DELIVERY.json")
    print(suite)


if __name__=="__main__":
    main()
