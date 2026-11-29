"""Read back original marginal scores, coherent masks and paired capacity gains."""

import sys

import capacity as c
import numpy as np
import pandas as pd

sys.path.insert(0,str(c.ROOT))
import score as s

STAGES=("DESIGN_LOCK","PARITY_LOCK","FORECAST_LOCK","SCORE_LOCK")


def forward_states(masks):
    states=np.full(len(masks),4,dtype=np.uint8)
    for values in masks.T:
        reachable=states.copy()
        reachable[(states&4)!=0]|=3
        states=reachable&values
    return (states[:,None]&s.BITS)>0


def readback():
    for stage in STAGES:
        c.verify(stage+".json")
    baseline=pd.read_csv(c.original_file("PAIRED_PHYSICAL.csv"))
    primary=pd.read_csv(c.ROOT/"PRIMARY_ADVERSE.csv")
    fit_info=c.read_json(c.ROOT/"FITS.json")
    tests=[]
    for market in c.e.m.MARKETS:
        old=c.original_model(market)
        frame=c.read_frame(f"CALLS_{market}.parquet").merge(s.outcome(market),on=s.TIGHT_KEYS,validate="one_to_one")
        assert frame.year.max()<=2021
        f=frame[frame.year.ge(2018)&frame.mask_60.gt(0)].copy()
        states=f[["mask_15","mask_30","mask_60"]].to_numpy(np.uint8)
        inverse=forward_states(states)
        np.testing.assert_array_equal(inverse,s.possible_after_60(states))
        assert inverse.any(axis=1).all()
        cases=[]
        for budget in c.BUDGETS:
            date=f.date_id.to_numpy()
            estimates={}
            for arm in c.ARMS:
                p=f[c.columns(arm,budget)].to_numpy(float)
                assert np.isfinite(p).all()
                p/=p.sum(axis=1,keepdims=True)
                estimates[arm]=np.stack([((p-y)**2).sum(axis=1) for y in np.eye(3)],axis=1)
            gains=estimates["direct"]-estimates["residual"]
            if budget==40:
                raw=(states[:,2,None]&s.BITS)>0
                paired=baseline[(baseline.basis==market)&(baseline.geometry=="tight")&(baseline.deadline==60)
                                &(baseline["test"]=="residual_geometry")&(baseline.control=="direct_geometry")
                                &(baseline.treatment=="adverse")]
                pnt=s.daily(date,np.min(np.where(raw,gains,np.inf),axis=1)).mean()
                assert len(paired)==1 and paired.paid_rows.iloc[0]==len(f)
                np.testing.assert_allclose(pnt,paired.gain.iloc[0],atol=2e-13,rtol=0)
            else:
                pnt=s.daily(date,np.min(np.where(inverse,gains,np.inf),axis=1)).mean()
                p=primary[(primary.market==market)&(primary.rounds==budget)]
                assert len(p)==1 and p.paid_sides.iloc[0]==len(f)
                np.testing.assert_allclose(pnt,p.gain.iloc[0],atol=2e-13,rtol=0)
            cases.append({"rounds":budget,"gain":float(pnt)})
        for arm in c.ARMS:
            model=c.e.xgb.Booster(model_file=str(c.ROOT/f"MODEL_{market}_{arm}.ubj"))
            assert model.num_boosted_rounds()==320 and model.num_features()==len(c.GEOM)
            assert model[:40].get_dump(dump_format="json")==c.booster(old,arm).get_dump(dump_format="json")
        assert len(fit_info[market]["training_mixture"])==12
        tests.append({"market":market,"checked_paid_sides":len(f),"baseline_and_budget_readback":cases})
    return {"independently_rebuilt":tests,"forward_reserve_decoded":False}


if __name__=="__main__":
    out=readback()
    if sys.argv[1:]==["record"]:
        c.put_json("VERIFICATION.json",out)
    if (c.ROOT/"DELIVERY.json").exists():
        c.verify("DELIVERY.json")
    print(out)
