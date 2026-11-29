"""Independent checks of the frozen probability, key and model ledgers."""

import sys

import experiment as e
import numpy as np
import pandas as pd


def native_agreement():
    cols=e.m.KEY+["scenario","decision"]
    cohorts={}
    for basis in ("USTech","NQ_padded","NQ_trade"):
        c=e.read_table(f"CALLS_{basis}.parquet",columns=cols,filters=[("geometry","==",1),("year",">=",2018)])
        y=e.read_table(f"LABELS_{basis}.parquet",filters=[("geometry","==",1)])
        cohorts[basis]=c.merge(y,on=e.m.KEY,validate="one_to_one")
    results=[]
    for left,right in (("USTech","NQ_padded"),("NQ_padded","NQ_trade")):
        c=cohorts[left].merge(cohorts[right],on=e.m.KEY,validate="one_to_one",suffixes=("_1","_2"))
        assert c.decision_1.equals(c.decision_2)
        for h,row in c.groupby("deadline"):
            issued=row.scenario_1&row.scenario_2
            known=row.mask_1.isin([1,2,4])&row.mask_2.isin([1,2,4])
            results.append({"left":left,"right":right,"deadline":int(h),"shared_eligible":len(row),
                            "shared_issued":int(issued.sum()),"common_resolved":int(known.sum()),
                            "exact_agreement":int((known&row.mask_1.eq(row.mask_2)).sum())})
    return results


def readback():
    ledger=pd.read_csv(e.ROOT/"PAIRED_PHYSICAL.csv")
    stages=("REGISTRATION","PRE_FIT_FIX","PRE_FIT_FIX_V2","FIT_LOCK","FORECAST_LOCK","LABEL_LOCK",
            "SCORE_LOCK","DAILY_CALL_LOCK","DAILY_LOCK")
    for stage in stages:
        e.verify(stage+".json")
    solver=e.read_json(e.ROOT/"SOLVER_AUDIT.json")
    assert len(solver["cases"])==13 and solver["worst_error"]<.0013
    replay=pd.read_csv(e.ROOT/"WAVE_MASK_REPLAY.csv")
    assert len(replay)==6 and replay.mismatches.eq(0).all()
    report=[]
    for basis in e.BASIS:
        fields=e.m.KEY+["year","scenario","decision"]+[
            f"{n}_{c}" for n in ("direct_geometry","residual_geometry","diff_flat") for c in range(3)
        ]
        forecasts=e.read_table(f"CALLS_{basis}.parquet",columns=fields)
        y=e.read_table(f"LABELS_{basis}.parquet")
        np.testing.assert_array_equal(forecasts[e.m.KEY],y[e.m.KEY])
        assert not forecasts.duplicated(e.m.KEY).any()
        assert forecasts.year.max()<=2021 and forecasts.date_id.max()<=e.m.last_day
        assert not (y["mask"].gt(0)&~forecasts.scenario).any()
        ok=forecasts.year.ge(2018)&forecasts.geometry.eq(1)&forecasts.deadline.eq(30)&y["mask"].gt(0)
        f=forecasts[ok]
        base=int(f.date_id.nunique())
        direct=f[[f"direct_geometry_{c}" for c in range(3)]].to_numpy(float)
        residual=f[[f"residual_geometry_{c}" for c in range(3)]].to_numpy(float)
        available=np.isfinite(direct).all(axis=1)&np.isfinite(residual).all(axis=1)
        if not available.any() or basis.startswith("NQ"):
            continue
        d=direct[available]
        r=residual[available]
        d/=d.sum(axis=1,keepdims=True)
        r/=r.sum(axis=1,keepdims=True)
        mask=y.loc[f.index,"mask"].to_numpy()[available]
        feasible=(mask[:,None]&np.array([1,2,4]))>0
        difference=[]
        for target in np.eye(3):
            difference.append(((d-target)**2).sum(axis=1)-((r-target)**2).sum(axis=1))
        losses=np.column_stack(difference)
        dates=f.date_id.to_numpy()[available]
        adverse=np.where(feasible,losses,np.inf).min(axis=1)
        point=float(pd.Series(adverse).groupby(dates).mean().mean())
        printed=ledger[(ledger.basis==basis)&(ledger.geometry=="equal20")&(ledger.deadline==30)&
                       (ledger.test=="residual_geometry")&(ledger.control=="direct_geometry")&
                       (ledger.treatment=="adverse")]
        assert len(printed)==1
        np.testing.assert_allclose(point,printed.gain.iloc[0],atol=2e-13,rtol=0)
        model=e.joblib.load(e.ROOT/f"FIT_{basis}.joblib")
        manifests={}
        for name, raw in model["trees"].items():
            b=e.xgb.Booster(model_file=bytearray(raw))
            assert b.num_boosted_rounds()==e.ROUNDS
            manifests[name]={"rounds":b.num_boosted_rounds(),"feature_count":b.num_features()}
        report.append({"basis":basis,"days":base,"same_shape_adverse_gain":point,"paid":int(available.sum()),
                       "booster_readback":manifests})
    for m in e.m.MARKETS:
        d=e.read_table(f"DAILY_LABELS_{m}.parquet")
        assert d.barrier_mask.isin([0,1,2,3,4]).all()
        assert d.terminal_mask.isin([0,1,2,4]).all()
    return {"scenario_comparison":report,"independent_solver_max_abs_error":solver["worst_error"],
            "reserve_decoded":False,"wave_paid_scenarios_reproduced":int(replay.compared.sum()),
            "native_equal20_class_readback":native_agreement()}


def main():
    out=readback()
    if sys.argv[1:]==["record"]:
        e.write_json("VERIFICATION.json",out)
    if (e.ROOT/"DELIVERY.json").exists():
        e.verify("DELIVERY.json")
    print(out)


if __name__=="__main__":
    main()
