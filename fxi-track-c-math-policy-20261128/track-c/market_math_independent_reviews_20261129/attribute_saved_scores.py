"""Decompose existing experiment 17 probability scores without fitting or pricing."""
from pathlib import Path
import hashlib
import json
import os
import sys

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent/"market_math_deep_20261129"
SUB=STUDY/"stack_solver_review"
WAVE=HERE.parent/"market_math_wave1_20261129"
sys.path.insert(0,str(WAVE))
from common import interval_table


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write_once(name,blob):
    path=HERE/name
    if path.exists():
        assert path.read_bytes()==blob, path
    else:
        with path.open("xb") as stream:
            stream.write(blob)


def prob(view,name):
    p=view[[f"{name}_p{i}" for i in range(3)]].to_numpy(dtype=float)
    assert np.all((p>0)&(p<1))
    np.testing.assert_allclose(p.sum(axis=1),1.,atol=2e-12,rtol=0)
    return p


def log_binary(p,y):
    return -np.where(y,np.log(p),np.log1p(-p))


def terms(probs, labels):
    outer=labels!=1
    sign=labels-1
    m=probs[:,0]+probs[:,2]
    d=probs[:,2]-probs[:,0]
    q=probs[:,2]/m
    brier=((probs-np.eye(3)[labels])**2).sum(axis=1)
    size=1.5*(m-outer)**2
    side=.5*(d-sign)**2
    nll=-np.log(probs[np.arange(len(labels)),labels])
    nll_move=log_binary(m,outer)
    nll_side=np.where(outer,log_binary(q,labels==2),0.)
    np.testing.assert_allclose(brier,size+side,atol=1e-12,rtol=0)
    np.testing.assert_allclose(nll,nll_move+nll_side,atol=5e-12,rtol=0)
    correct=np.where(q==.5,.5,((q>.5)==(labels==2)).astype(float))
    return {"brier":brier,"brier_move":size,"brier_signed":side,"logloss":nll,
            "logloss_move":nll_move,"logloss_side_all_rows":nll_side,
            "conditional_sign_logloss":np.where(outer,log_binary(q,labels==2),np.nan),
            "conditional_sign_hit":np.where(outer,correct,np.nan)}


def main():
    assert digest(HERE/"INDEPENDENCE.json")=="6c15903608decd8a5602a09523317809d24b0ac132f2dec61146e47a42855691"
    assert digest(STUDY/"DELIVERY.json")=="75435827524ff91227a0f34a7b68104787eb277c75c33a303ba1273674ade498"
    master=json.loads((STUDY/"DELIVERY.json").read_bytes())
    binding=json.loads((SUB/"LABEL_BINDING.json").read_bytes())
    forecast_name="stack_solver_review/FORECASTS.parquet"
    assert digest(STUDY/forecast_name)==master["files"][forecast_name]
    assert digest(SUB/"LABEL_BINDING.json")==master["files"]["stack_solver_review/LABEL_BINDING.json"]
    assert digest(SUB/"PAIRED.csv")==master["files"]["stack_solver_review/PAIRED.csv"]
    old=pd.read_csv(SUB/"PAIRED.csv")
    calls=pd.read_parquet(STUDY/forecast_name)
    assert calls.year.between(2018,2021).all()
    assert (calls.exit==calls.t+31).all() and (calls.fill==calls.t+1).all()
    assert pd.to_datetime(calls.exit,unit="m",utc=True).max()<pd.Timestamp("2021-12-21",tz="UTC")
    assert not calls.duplicated(["market","scope","t","frame"]).any()
    metadata,series,levels=[],[],[]
    for market,records in calls.groupby("market"):
        label_name=f"FORWARD_{market}.parquet"
        labfile=STUDY/"17_combinations"/label_name
        assert digest(labfile)==binding[label_name]
        label=pd.read_parquet(labfile,columns=["market","t","fill","exit","date_id","label"])
        keys=["market","t","fill","exit","date_id"]
        for (scope,frame),all_rows in records.groupby(["scope","frame"]):
            issued=all_rows[all_rows.feature_supported]
            joined=issued.merge(label,on=keys,validate="one_to_one",how="left",indicator=True)
            assert joined._merge.eq("both").all()
            g=joined[joined.label.notna()].copy()
            y=g.label.to_numpy(int)
            dates=g.date_id.to_numpy(int)
            flags=y!=1
            base=terms(prob(g,"best_single"),y)
            for solver in ("original","converged"):
                p=prob(g,solver+"_additive")
                this=terms(p,y)
                magnitude=p[:,0]+p[:,2]
                neutral=terms(np.column_stack((magnitude/2,1.-magnitude,magnitude/2)),y)
                meta={"market":market,"scope":scope,"clock":int(frame),"solver":solver,"views":len(all_rows),
                      "issued":len(issued),"graded":len(g),"outer":int(flags.sum()),"up":int((y==2).sum()),
                      "down":int((y==0).sum()),"ungraded_issued":len(issued)-len(g)}
                for name,values in (("best_single",base),("additive",this),("same_magnitude_neutral",neutral)):
                    dates_frame=pd.DataFrame(values,index=dates).groupby(level=0).mean()
                    levels.append({**meta,"model":name,**dates_frame.mean().to_dict()})
                def add(ref,which,delta):
                    daily=pd.Series(delta,index=dates).groupby(level=0).mean().dropna()
                    metadata.append({**meta,"control":ref,"metric":which})
                    series.append(daily)
                    return float(daily.mean())
                for metric in ("brier","brier_move","brier_signed","logloss","logloss_move","logloss_side_all_rows","conditional_sign_logloss"):
                    val=add("best_single",metric,base[metric]-this[metric])
                    if metric=="brier":
                        row=old[(old.market==market)&(old.frame==frame)&(old.scope==scope)&(old.population=="all")&
                                (old.test=="additive")&(old.control=="best_single")&(old.solver==solver)].iloc[0]
                        assert row.graded==len(g)
                        np.testing.assert_allclose(val,row.gain,atol=2e-12,rtol=0)
                for metric in ("brier","conditional_sign_logloss"):
                    add("same_magnitude_neutral",metric,neutral[metric]-this[metric])
                add("same_magnitude_neutral","conditional_sign_accuracy",this["conditional_sign_hit"]-neutral["conditional_sign_hit"])
    assert len(metadata)==80
    bands=interval_table(metadata,series,"forward")
    write_once("ATTRIBUTION_INTERVALS.csv",bands.to_csv(index=False,lineterminator="\n").encode())
    write_once("ATTRIBUTION_ABSOLUTE.csv",pd.DataFrame(levels).to_csv(index=False,lineterminator="\n").encode())
    inputs=[HERE/"INDEPENDENCE.json",HERE/"ATTRIBUTION_READBACK_DESIGN.md",HERE/"ATTRIBUTION_CONTROL_ADDENDUM.md",
            STUDY/forecast_name,SUB/"LABEL_BINDING.json",SUB/"PAIRED.csv",WAVE/"common.py"]
    inputs.extend(STUDY/"17_combinations"/n for n in binding)
    checked={"existing_files":{p.name:digest(p) for p in inputs},"script_sha256":digest(Path(__file__)),
             "intervals_sha256":digest(HERE/"ATTRIBUTION_INTERVALS.csv"),"levels_sha256":digest(HERE/"ATTRIBUTION_ABSOLUTE.csv"),
             "family_comparisons":len(bands),"forecast_views":len(calls),"fits":0,"orders":0,"new_labels":0,
             "possible_claim":"Post-study explanation of the existing scores only."}
    write_once("ATTRIBUTION_VERIFIED.json",(json.dumps(checked,indent=2)+"\n").encode())
    keep=bands[(bands.market=="USTech")&(bands.clock==5)&(bands.scope=="stocked")&(bands.solver=="converged")]
    print(keep[["graded","outer","control","metric","gain","low","high"]].to_string(index=False))

if __name__=="__main__":
    main()
