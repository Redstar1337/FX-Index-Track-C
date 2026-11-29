"""Fit once on pre-2018 observations and seal predictions before admitting forward labels."""

from io import BytesIO
from datetime import datetime,timezone
import sys
from study_data import HERE, PANEL, SYMBOLS, check_parent, digest, load, put, save
import numpy as np
import pandas as pd
from learners import (PATHS,calc,fit_paths,fit_surface,fit_wait,linear_fit,path_forecasts,surface,wait_forecasts)

ORDER=("EURUSD","GBPUSD","USA500","USTech")
SPECTRAL=[f"{name}_{form}" for name in ("zero","shift","fourier","decay") for form in ("raw","res")]
SURF_VOL=["slot","base","scale","regime",*SPECTRAL]
SURF_DIR=["base",*SPECTRAL]


def features_for(market,frame):
    seal=load(HERE/f"INPUT_SEAL_{market}.json")
    assert seal["sha256"]==digest(HERE/seal["file"])
    f=pd.read_parquet(HERE/seal["file"])
    return f[f.frame.eq(frame)].reset_index(drop=True)


def actuals(market,stage):
    name="PRIOR_V2" if stage=="prior" else stage.upper()
    seal=load(HERE/f"{name}_SEAL_{market}.json")
    assert seal["sha256"]==digest(HERE/seal["file"])
    return pd.read_parquet(HERE/seal["file"])


def past(market,frame):
    f=features_for(market,frame)
    f=f[(f.year<2018)&f.supported]
    y=actuals(market,"prior").drop(columns=["year","b","market"])
    merged=f.merge(y,on="decision_ms",validate="one_to_one")
    return merged[merged.year<2017].reset_index(drop=True),merged[merged.year==2017].reset_index(drop=True)


def fit_models(market,frame,full):
    tr,ca=past(market,frame)
    vs=SURF_VOL if full else ["slot","base"]
    ds=SURF_DIR if full else ["base"]
    m={"v":{sp:fit_surface(tr,ca,sp,"variance") for sp in vs},
       "d":{sp:fit_surface(tr,ca,sp,"direction") for sp in ds},
       "w":fit_wait(tr),"p":fit_paths(tr,5,full),"calibration":{},
       "source_market":market,"source_frame":frame,"train_n":len(tr),"calibration_n":len(ca),
       "last_fit_maturity":int(tr.decision_ms.max()+47*60_000),"last_cal_maturity":int(ca.decision_ms.max()+47*60_000)}
    if frame==15 and not full:m["native"]=fit_paths(tr,15,False)
    p=predictions(m,ca)
    ok=ca.gross.notna()&ca.b.notna()
    y=(ca.gross[ok]/ca.b[ok]).to_numpy()
    for key,value in p.items():
        if key.startswith(("d.","p.","w.")):
            score=signal(key,value)
            m["calibration"][key]=linear_fit(score[ok][:,None],y,"ridge")
    assert m["last_fit_maturity"]<int(pd.Timestamp("2017-01-01",tz="UTC").timestamp())*1000
    assert m["last_cal_maturity"]<int(pd.Timestamp("2018-01-01",tz="UTC").timestamp())*1000
    return m


def predictions(m,f):
    out={}
    for group in ("d","v"):
        for sp,model in m[group].items():
            out[f"{group}.{sp}"]=surface(model,f)
    for sp,value in wait_forecasts(m["w"],f).items():out["w."+sp]=value
    for sp,value in path_forecasts(m["p"],f).items():out["p."+sp]=value
    if "native" in m: out["n.markov"]=path_forecasts(m["native"],f)["markov"]
    return out


def signal(key,v):
    group=key.split(".")[0]
    if group=="d":return 2*v-1
    if group=="w":return v[:,-3]-v[:,-2]
    if group=="p":return v@((PATHS-1).sum(axis=1)/3)
    raise ValueError(key)


def bind_implementation():
    check_parent()
    names=("study_data.py","learners.py","experiment.py","registry.py","score_study.py","PROTOCOL.md","DECISION_DETAILS.md","REGISTRATION.json")
    rec={"files":{n:digest(HERE/n) for n in names},"inputs":{m:digest(HERE/f"INPUT_SEAL_{m}.json") for m in ORDER},
         "prior_labels":{m:digest(HERE/f"PRIOR_V2_SEAL_{m}.json") for m in ORDER}}
    save(HERE/"MODEL_CODE_SEAL.json",rec)


def check_code():
    for n,h in load(HERE/"MODEL_CODE_SEAL.json")["files"].items():
        assert h==digest(HERE/n)


def fits(market):
    check_code()
    if market=="EURUSD":
        m=fit_models(market,5,True)
        save(HERE/"SOURCE_MODEL.json",m)
        print("frozen source",m["train_n"],m["calibration_n"],"null repeats",len(m["p"]["nulls"]))
    for frame in (5,15):
        m=fit_models(market,frame,False)
        save(HERE/f"LOCAL_{market}_{frame}.json",m)
    print("local fits",market)


def forecast(market):
    check_code()
    src=load(HERE/"SOURCE_MODEL.json")
    for frame in (5,15):
        df=features_for(market,frame)
        f=df[(df.year>=2018)&df.joint].reset_index(drop=True)
        data={"t":f.decision_ms.to_numpy(),"b":f.b.to_numpy(),"cost":f.cost.to_numpy()}
        for label,m in (("S",src),("L",load(HERE/f"LOCAL_{market}_{frame}.json"))):
            pre=predictions(m,f)
            for k,v in pre.items():
                assert np.isfinite(v).all()
                key=label+"."+k
                data[key]=v
                if k in m["calibration"]:
                    gross=calc(m["calibration"][k],signal(k,v)[:,None])*f.b.to_numpy()
                    data["act."+key]=np.where(gross>f.cost,1,np.where(gross < -f.cost,-1,0)).astype(np.int8)
            if label=="S":
                # Seal null path distributions compactly as their training tables/tilts.
                assert len(m["p"]["nulls"])==200
        p=HERE/f"PRED_{market}_{frame}.npz"
        mem=BytesIO();np.savez_compressed(mem,**data);put(p,mem.getvalue())
    print("forecasts",market)


def seal():
    check_code()
    examples={}
    for market in ORDER:
        for frame in (5,15):
            f=features_for(market,frame);row=f[(f.year>=2018)&f.joint].iloc[0]
            with np.load(HERE/f"PRED_{market}_{frame}.npz") as src:
                q80=src["S.v.scale"][0,1:]*row.b
                paths=src["S.p.soft"][0]; top=np.argsort(-paths,kind="stable")[:3]
                examples[f"{market}_{frame}"]={"decision_ms":int(row.decision_ms),"last_mid":float(row.m0),"b_bps":float(row.b),
                    "scale_80_halfwidth_bps_at_5_10_15":q80.tolist(),"zeta_upper_lower_none_at_15":src["S.w.zeta"][0,-3:].tolist(),
                    "zero_filter_up_probability":float(src["S.d.zero_res"][0]),
                    "top_soft_three_bar_paths":[{"path":["down" if i==0 else "quiet" if i==1 else "up" for i in PATHS[k]],
                                                 "probability":float(paths[k])} for k in top]}
    save(HERE/"FORECAST_EXAMPLES.json",examples)
    files={path.name:digest(path) for pattern in ("PRED_*.npz","LOCAL_*.json","SOURCE_MODEL.json","MODEL_CODE_SEAL.json")
           for path in HERE.glob(pattern)}
    assert len(files)==18
    files["FORECAST_EXAMPLES.json"]=digest(HERE/"FORECAST_EXAMPLES.json")
    p=HERE/"FORWARD_SEAL.json"
    if p.exists():assert files==load(p)["files"]
    else:save(p,{"files":files,"sealed_utc":datetime.now(timezone.utc).isoformat(),"joined_forward_labels":0})
    print("All eight forecast artifacts sealed with the single source model")


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="bind":bind_implementation()
    elif cmd=="fit":fits(sys.argv[2])
    elif cmd=="predict":forecast(sys.argv[2])
    elif cmd=="seal":seal()
    else:raise SystemExit("bind/fit/predict/seal")
