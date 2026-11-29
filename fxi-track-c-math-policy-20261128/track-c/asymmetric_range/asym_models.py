"""Chronological excursion heads, nested local controls, and naturally selected trades."""

from datetime import datetime,timezone
from io import BytesIO
import sys
from asym_data import (BASE, FX, HIST, MENUS, PARENT, ROOT, SIGNED, SYMBOLS, bind_parent, digest,
                       fdata, labels, load, put, save, save_frame)
from learners import fit_surface,surface
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor

TARGETS=("dominance","terminal","first","profitable")
DAY=86_400_000
QOPT=dict(max_iter=50,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=2.,learning_rate=.06,
          early_stopping=False,random_state=20261128)
DECOPT=dict(max_iter=40,max_leaf_nodes=5,min_samples_leaf=60,l2_regularization=4.,learning_rate=.05,
            early_stopping=False,random_state=20261128)


def earlier(full,unfiltered,first,last):
    dates=np.unique(unfiltered.loc[unfiltered.eligible & unfiltered.year.eq(last),"decision_ms"].to_numpy()//DAY)
    assert len(dates)>15
    cut=dates[-10]*DAY
    result=full[full.year.between(first,last)&full.supported&(full.decision_ms+17*60_000<cut)].copy()
    assert result.decision_ms.max()+17*60_000<cut
    return result


def fit_q(x,y,pooled=False):
    options=dict(QOPT)
    if pooled:options["min_samples_leaf"]*=2
    m=HistGradientBoostingRegressor(loss="quantile",quantile=.9,**options)
    m.fit(x,y,sample_weight=np.full(len(y),.5) if pooled else None)
    return m


def marginal(model,x):
    return np.maximum(.025,np.expm1(model.predict(x)))


def first_stage(market,frame,year,full,all_inputs):
    core=earlier(full,all_inputs,2013,year-2);cal=earlier(full,all_inputs,year-1,year-1)
    if year==2018:
        symmetric=load(PARENT/f"LOCAL_{market}_{frame}.json")["v"]["base"]
    else:
        symmetric=fit_surface(core,cal,"base","variance")
    tr=core[core.complete];ca=cal[cal.complete]
    cols=BASE+HIST
    x=tr[cols].to_numpy(float); xc=ca[cols].to_numpy(float)
    up=(tr.u/tr.b).to_numpy();dn=(tr.d/tr.b).to_numpy()
    qu=fit_q(x,np.log1p(up));qd=fit_q(x,np.log1p(dn))
    pq=fit_q(np.vstack((x,x)),np.log1p(np.r_[up,dn]),True)
    cu,cd,cp=(marginal(m,xc) for m in (qu,qd,pq))
    real_u=(ca.u/ca.b).to_numpy();real_d=(ca.d/ca.b).to_numpy()
    pool_scale=float(np.quantile(np.maximum(real_u,real_d)/cp,.8))
    raw_scale=float(np.quantile(np.maximum(real_u/cu,real_d/cd),.8))
    slots=[]
    for slot in range(4):
        mask=ca.slot.to_numpy()==slot
        assert mask.sum()>=10
        u,d=np.quantile(real_u[mask],.9),np.quantile(real_d[mask],.9)
        slots.append(float(np.clip(u/max(u+d,1e-9),.1,.9)))
    return {"qu":qu,"qd":qd,"pq":pq,"pool_scale":pool_scale,"raw_scale":raw_scale,"slot_share":slots,
            "original":symmetric,"info":{"year":year,"train_complete":len(tr),"cal_complete":len(ca),
            "train_last_label_ms":int(tr.decision_ms.max()+17*60_000),"cal_last_label_ms":int(ca.decision_ms.max()+17*60_000),
            "original_source":"retained sealed model" if year==2018 else "earlier-only replica"}}


def generate(stage,f):
    f=f.reset_index(drop=True).copy()
    cols=BASE+HIST
    x=f[cols].to_numpy(float)
    qu,qd,qp=(marginal(stage[n],x) for n in ("qu","qd","pq"))
    f["raw_share"]=qu/(qu+qd)
    share=np.clip(f.raw_share.to_numpy(),.1,.9)
    f["tilt"]=2*share-1
    f["amount"]=(qu+qd)/2
    f["width"]=surface(stage["original"],f)[:,3]
    f["matched_width"]=qp*stage["pool_scale"]
    f["slot_tilt"]=2*np.asarray(stage["slot_share"])[f.slot.to_numpy(int)]-1
    f["raw_up"]=qu;f["raw_down"]=qd
    f["cal_up"]=qu*stage["raw_scale"];f["cal_down"]=qd*stage["raw_scale"]
    reflect=x.copy()
    for j,col in enumerate(cols):
        if col in SIGNED:reflect[:,j]*=-1
    mu,md=(marginal(stage[n],reflect) for n in ("qu","qd"))
    f["reflected_tilt"]=2*np.clip(mu/(mu+md),.1,.9)-1
    return f


def oriented(f,cols,side):
    x=f[cols].to_numpy(float,copy=True)
    for j,c in enumerate(cols):
        if c in SIGNED:x[:,j]*=side
    return np.column_stack([x,np.full(len(x),side)])


def head_fit(train,cols):
    m={"classifier":{},"columns":cols,"counts":{}}
    for target in TARGETS:
        usable=train[target].ge(0)
        if target in ("dominance","first"):usable &=train.complete
        use=train[usable]
        x=use[cols].to_numpy(float);y=use[target].to_numpy(int)
        model=None
        if len(np.unique(y))>1:model=HistGradientBoostingClassifier(**DECOPT).fit(x,y)
        m["classifier"][target]=(model,np.unique(y),len(y))
        m["counts"][target]=np.bincount(y,minlength=3).tolist()
    priced=train[train.gross.notna()]
    xx=np.vstack((oriented(priced,cols,1),oriented(priced,cols,-1)))
    g=(priced.gross/priced.b).to_numpy()
    options={**DECOPT,"min_samples_leaf":120}
    m["pay"]=HistGradientBoostingRegressor(loss="squared_error",**options).fit(
        xx,np.r_[g,-g],sample_weight=np.full(2*len(g),.5))
    m["gross_train_clocks"]=len(priced)
    return m


def three_prob(info,x):
    clf,classes,n=info
    p=np.zeros((len(x),3))
    if clf is None:p[:,classes[0]]=1
    else:p[:,clf.classes_]=clf.predict_proba(x)
    return (n*p+.5)/(n+1.5)


def decision_values(market,f,gross_bps):
    mid=f.m0.to_numpy();implied=mid*(1+gross_bps/1e4)
    assert (implied>0).all()
    out={}
    for side,name in ((1,"long"),(-1,"short")):
        if market in FX:
            e=f["at_ask" if side==1 else "at_bid"].to_numpy()
            x=implied*f["at_bid" if side==1 else "at_ask"].to_numpy()/mid
            net=1e4*(side*(x-e)-.00005*(e+x))/e
        else:
            point=5 if market=="USA500" else 2
            e=mid+side*.375;x=implied-side*.375
            net=1e4*(side*(x-e)*point-1.22)/(e*point)
        out[name]=net
    assert not ((out["long"]>0)&(out["short"]>0)).any()
    return out


def predicted(market,frame,aug,models):
    f=aug.reset_index(drop=True)
    keep=["decision_ms","year","slot","m0","b","at_bid","at_ask","cost","width","matched_width","tilt","slot_tilt",
          "raw_share","reflected_tilt","raw_up","raw_down","cal_up","cal_down","amount"]
    out={k:f[k].to_numpy() for k in keep}
    for arm,m in models.items():
        x=f[m["columns"]].to_numpy(float)
        for target in TARGETS:out[arm+"."+target]=three_prob(m["classifier"][target],x)
        raw=[m["pay"].predict(oriented(f,m["columns"],s)) for s in (1,-1)]
        gross=f.b.to_numpy()*(raw[0]-raw[1])/2
        v=decision_values(market,f,gross)
        action=np.select([(v["long"]>0)&(v["long"]>v["short"]),(v["short"]>0)&(v["short"]>v["long"])],[1,-1],default=0)
        out[arm+".gross_bps"]=gross
        out[arm+".long_value"]=v["long"];out[arm+".short_value"]=v["short"]
        out[arm+".action"]=action.astype(np.int8)
    return out


def save_npz(name,data):
    stream=BytesIO();np.savez_compressed(stream,**data);put(ROOT/name,stream.getvalue())


def join_prior(f,market):
    y=labels(market,"prior").drop(columns=["year","market","b"])
    return f[f.eligible&f.year.lt(2018)].merge(y,on="decision_ms",validate="one_to_one")


def run_cell(market,frame):
    check_code()
    f=fdata(market,frame);past=join_prior(f,market)
    stages={};stack=[]
    for yr in (2015,2016,2017):
        stages[yr]=first_stage(market,frame,yr,past,f)
        target=past[(past.year==yr)&(past.joint if yr==2017 else past.supported)]
        stack.append(generate(stages[yr],target))
    train=earlier(pd.concat(stack[:2],ignore_index=True),f,2015,2016)
    models={name:head_fit(train,cols) for name,cols in MENUS.items()}
    rehearsal=predicted(market,frame,stack[2],models)
    save_npz(f"REHEARSAL_{market}_{frame}.npz",rehearsal)
    stages[2018]=first_stage(market,frame,2018,past,f)
    forward=generate(stages[2018],f[f.year.ge(2018)&f.joint])
    pred=predicted(market,frame,forward,models)
    with np.load(PARENT/f"PRED_{market}_{frame}.npz") as prior:
        assert np.array_equal(prior["t"],pred["decision_ms"])
        np.testing.assert_allclose(pred["width"],prior["L.v.base"][:,3],atol=1e-12,rtol=1e-12)
    save_npz(f"PRED_{market}_{frame}.npz",pred)
    stored=BytesIO();joblib.dump({"stages":stages,"models":models},stored,compress=3)
    model_path=ROOT/f"FITS_{market}_{frame}.joblib";put(model_path,stored.getvalue())
    dates={str(k):v["info"] for k,v in stages.items()}
    for yr,k in ((2015,0),(2016,1),(2017,2)):
        assert stages[yr]["info"]["cal_last_label_ms"]<stack[k].decision_ms.min()
    save(ROOT/f"CELL_{market}_{frame}.json",{"stages":dates,"meta_train_rows":len(train),
         "meta_last_label_ms":int(train.decision_ms.max()+17*60_000),"first_rehearsal_ms":int(rehearsal["decision_ms"].min()),
         "first_forward_ms":int(forward.decision_ms.min()),"models":{k:{"counts":v["counts"],"gross_train_clocks":v["gross_train_clocks"]} for k,v in models.items()},
         "files":{p.name:digest(p) for p in (model_path,ROOT/f"REHEARSAL_{market}_{frame}.npz",ROOT/f"PRED_{market}_{frame}.npz")}})
    print("sealed cell",market,frame,len(train),len(rehearsal["decision_ms"]),len(pred["decision_ms"]))


def check_code():
    for n,h in load(ROOT/"IMPLEMENTATION.json")["files"].items():assert digest(ROOT/n)==h


def code_seal():
    bind_parent()
    names=["PROTOCOL.md","METHODS.md","REGISTRATION.json","asym_data.py","asym_models.py","asym_scores.py"]
    save(ROOT/"IMPLEMENTATION.json",{"files":{n:digest(ROOT/n) for n in names},
         "inputs":{m:digest(ROOT/f"INPUT_SEAL_{m}.json") for m in SYMBOLS},
         "prior":{m:digest(ROOT/f"PRIOR_SEAL_{m}.json") for m in SYMBOLS},
         "parameters":{"quantile":QOPT,"classifier":DECOPT,"economic_min_oriented_rows":120,"seed":20261128}})


def final_seal():
    check_code()
    files={};examples={};prior_records=[]
    for market in SYMBOLS:
        for frame in (5,15):
            p=ROOT/f"CELL_{market}_{frame}.json";r=load(p)
            assert r["meta_last_label_ms"]<r["first_rehearsal_ms"]<r["first_forward_ms"]
            for n,h in r["files"].items():assert digest(ROOT/n)==h
            files.update(r["files"]);files[p.name]=digest(p)
            with np.load(ROOT/f"REHEARSAL_{market}_{frame}.npz") as z:
                w=pd.to_datetime(z["decision_ms"],unit="ms",utc=True).strftime("%G-%V").to_numpy()
                for arm in MENUS:
                    side=z[arm+".action"]
                    for sign,name in ((1,"long"),(-1,"short")):
                        mask=side==sign
                        prior_records.append({"market":market,"frame":frame,"arm":arm,"side":name,"clocks":len(side),
                            "orders":int(mask.sum()),"active_weeks":int(len(np.unique(w[mask]))),
                            "max_expected_net_bps":float(np.max(z[f"{arm}.{name}_value"]))})
            with np.load(ROOT/f"PRED_{market}_{frame}.npz") as z:
                i=0;w=float(z["b"][i]*z["width"][i]);a=float(z["tilt"][i])
                examples[f"{market}_{frame}"]={"decision_ms":int(z["decision_ms"][i]),"mid":float(z["m0"][i]),
                    "symmetric_bps":w,"upper_bps":w*(1+a),"lower_bps":w*(1-a),
                    "terminal_down_tie_up":z["split.terminal"][i].tolist(),"expected_long_net_bps":float(z["split.long_value"][i]),
                    "expected_short_net_bps":float(z["split.short_value"][i]),"action":int(z["split.action"][i])}
    save_frame(ROOT/"REHEARSAL_SUPPORT.parquet",pd.DataFrame(prior_records))
    save(ROOT/"EXAMPLES.json",examples)
    for n in ("IMPLEMENTATION.json","EXAMPLES.json","REHEARSAL_SUPPORT.parquet"):files[n]=digest(ROOT/n)
    p=ROOT/"FORWARD_SEAL.json"
    if p.exists():assert load(p)["files"]==files
    else:save(p,{"utc":datetime.now(timezone.utc).isoformat(),"files":files,"new_forward_labels_joined":0})
    print("Eight cells, rehearsal support and example predictions sealed.")


if __name__=="__main__":
    if sys.argv[1]=="bind":code_seal()
    elif sys.argv[1]=="fit":
        for frame in (5,15):run_cell(sys.argv[2],frame)
    else:final_seal()
