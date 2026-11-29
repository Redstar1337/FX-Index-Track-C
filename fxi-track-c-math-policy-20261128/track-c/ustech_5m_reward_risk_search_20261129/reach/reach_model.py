"""Transfer the frozen movement score to the chosen target-before-stop conditions."""
from pathlib import Path
import sys
import warnings
import os
for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from packet import ROOT,INPUT,read,verify,sha,seal,csv_out,parquet_out,check,geometry
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

HERE=Path(__file__).resolve().parent
BASE=["p_price","abs_price_side","abs_return5","abs_return15","volatility30","current_range_bps",
      "prior_range_bps","prior_position","spread_bps","elapsed_sin","elapsed_cos","adr_bp"]


def prefix():
    verify("inputs/INPUTS.json")
    p=pd.read_parquet(INPUT)
    assert not p.t.duplicated().any() and p.groupby("date").size().eq(71).all()
    assert p.year.isin([2018,2019,2020,2021]).all()
    p["abs_price_side"]=p.p_price_up_minus_down.abs()
    p["abs_return5"]=p.return5.abs()
    p["abs_return15"]=p.return15.abs()
    p["adr_bp"]=10000*p.adr/p.mid_decision
    return p.sort_values("t")


def chosen():
    entry=read(ROOT/"learn/2019_SELECTION.json")
    ids=sorted(map(int,entry["selected_config_ids"]))
    assert 1<=len(ids)<=3 and len(set(ids))==len(ids) and all(0<=i<56 for i in ids)
    return ids


def outcomes(year,ids,net=False):
    if year>=2020:
        lock=verify("EVAL_CALL_LOCK.json")
        assert list(map(int,lock["selected_config_ids"]))==list(ids)
    else:
        verify("DESIGN_LOCK.json")
    rs=ROOT/f"paths/PATHS_{year}.json"
    verify(rs)
    cols=["date_id","t","side","config_id","status","target_first_lo","target_first_hi"]
    if net:
        cols+=["net_bps"]
    f=pd.read_parquet(ROOT/f"paths/PATHS_{year}.parquet",columns=cols,filters=[("config_id","in",list(ids))],use_threads=False)
    k=["date_id","t","config_id"]
    assert set(f.config_id)==set(ids) and set(f.side)=={-1,1} and not f.duplicated([*k,"side"]).any()
    short=f[f.side==-1].set_index(k).sort_index()
    long=f[f.side==1].set_index(k).sort_index()
    assert short.index.equals(long.index)
    assert np.array_equal(short.status.eq(0),long.status.eq(0))
    result=pd.DataFrame(index=long.index)
    result["path_ready"]=long.status.ne(0)
    result["lo"]=np.maximum(long.target_first_lo,short.target_first_lo)
    result["hi"]=np.maximum(long.target_first_hi,short.target_first_hi)
    for name in ["lo","hi"]:
        assert result.loc[result.path_ready,name].isin([0,1]).all(),(year,name)
    assert (result.lo[result.path_ready]<=result.hi[result.path_ready]).all()
    for name,g in [("long",long),("short",short)]:
        result[f"{name}_lo"]=g.target_first_lo
        result[f"{name}_hi"]=g.target_first_hi
        if net:
            result[f"{name}_net"]=g.net_bps.where(g.status.isin([1,4]))
            assert (g.loc[g.status==1,"net_bps"]==0).all()
    return result.reset_index()


def features(f,cols,params=None):
    x=f[cols].to_numpy(dtype=float,copy=True)
    mask=np.isfinite(x)
    if params is None:
        med=np.array([np.median(x[ok,i]) if ok.any() else 0. for i,ok in enumerate(mask.T)])
        a=np.column_stack([np.where(mask,x,med),~mask]).astype(float)
        mean=a.mean(axis=0)
        sd=a.std(axis=0)
        sd[sd<1e-12]=1.
    else:
        med,mean,sd=params
        a=np.column_stack([np.where(mask,x,med),~mask]).astype(float)
    return (a-mean)/sd,(med,mean,sd)


def train(f,cols):
    assert f.lo.eq(f.hi).all() and f.eligible.all() and f.year.max()<=2019
    x,scale=features(f,cols)
    y=f.lo.to_numpy(dtype=int)
    w=(1/f.groupby("date_id").t.transform("size")).to_numpy()
    w/=w.mean()
    if np.unique(y).size<2:
        model=float((w@y+.5)/(w.sum()+1))
    else:
        model=LogisticRegression(C=1.,solver="lbfgs",max_iter=2000,tol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            model.fit(x,y,sample_weight=w)
    return {"cols":cols,"scaling":scale,"fitted":model}


def predict(f,mod):
    result=np.full(len(f),np.nan)
    ok=f.eligible.to_numpy(bool)
    if np.any(ok):
        x,_=features(f.iloc[np.flatnonzero(ok)],mod["cols"],mod["scaling"])
        clf=mod["fitted"]
        result[ok]=clf.predict_proba(x)[:,1] if hasattr(clf,"predict_proba") else clf
    return result


def issue():
    verify("REACH_CODE_LOCK.json")
    ids=chosen()
    p=prefix()
    train_ref=pd.concat([outcomes(y,ids) for y in [2018,2019]],ignore_index=True)
    tr=train_ref.merge(p,on=["date_id","t"],validate="many_to_one")
    assert (tr.path_ready==tr.eligible).all() and len(tr)==len(ids)*int(p.year.lt(2020).sum())
    evalx=p[p.year>=2020]
    out=[]
    mods={}
    fit_support=[]
    for i in ids:
        obs=tr[tr.config_id.eq(i)&tr.eligible&tr.lo.eq(tr.hi)]
        assert len(obs) and obs.year.max()==2019
        issued=evalx[["date","date_id","year","t","eligible"]].copy()
        issued["config_id"]=i
        pair={}
        for name,cols in [("ordinary",BASE),("augmented",[*BASE,"p_move"])]:
            pair[name]=train(obs,cols)
            issued[name]=predict(evalx,pair[name])
            assert np.array_equal(issued[name].notna(),issued.eligible)
        out.append(issued)
        mods[i]=pair
        fit_support.append({"config_id":i,"known_training_rows":len(obs),"sessions":int(obs.date_id.nunique()),
                         "positive":int(obs.lo.sum()),"eligible_training_rows":int((tr.config_id.eq(i)&tr.eligible).sum())})
    preds=pd.concat(out,ignore_index=True).sort_values(["config_id","t"])
    parquet_out(HERE/"REACH_FORECASTS.parquet",preds)
    with (HERE/"REACH_MODELS.joblib").open("xb") as f:
        joblib.dump(mods,f,compress=3)
    csv_out(HERE/"TRAIN_SUPPORT.csv",pd.DataFrame(fit_support))
    paths=[HERE/k for k in ["reach_model.py","REACH_FORECASTS.parquet","REACH_MODELS.joblib","TRAIN_SUPPORT.csv"]]
    paths.extend([INPUT,ROOT/"REACH_CODE_LOCK.json",ROOT/"learn/2019_SELECTION.json",
                  ROOT/"paths/PATHS_2018.json",ROOT/"paths/PATHS_2019.json"])
    seal("reach/REACH_FORECAST_SEAL.json",paths,selected_config_ids=ids,rows=len(preds),last_fit=int(tr.t.max()),
         earliest_evaluation=int(preds.t.min()),evaluation_labels_opened=0)
    print("Issued reachability forecasts",len(preds),"configurations",ids,flush=True)


if __name__=="__main__":
    issue()
