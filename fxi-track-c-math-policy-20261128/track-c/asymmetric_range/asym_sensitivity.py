"""Pre-settlement review checks; do not refit or replace any registered candidate."""

from datetime import datetime,timezone
import sys
from asym_models import (BASE,DECOPT,HIST,MENUS,ROOT,SYMBOLS,earlier,fit_surface,surface,
                         fdata,generate,join_prior,predicted,save_npz,three_prob)
from asym_data import digest,labels,load,save,save_csv
from sklearn.ensemble import HistGradientBoostingClassifier
import joblib
import numpy as np
import pandas as pd


def prepare(market):
    assert not list(ROOT.glob("FORWARD_*.parquet"))
    for frame in (5,15):
        allf=fdata(market,frame);past=join_prior(allf,market)
        path=ROOT/f"FITS_{market}_{frame}.joblib";assert digest(path)==load(ROOT/f"CELL_{market}_{frame}.json")["files"][path.name]
        fit=joblib.load(path);st=fit["stages"][2018];f=allf[allf.joint&allf.year.ge(2018)]
        core=earlier(past,allf,2013,2016);ca=earlier(past,allf,2017,2017)
        replica=fit_surface(core,ca,"base","variance")
        original=generate(st,f)
        aug=original.copy();aug["width"]=surface(replica,f)[:,3]
        repl=predicted(market,frame,aug,fit["models"])
        final_ca=ca[ca.complete];uu=final_ca.u/final_ca.b;dd=final_ca.d/final_ca.b
        uq,dq=np.quantile(uu,.9),np.quantile(dd,.9);overall=float(np.clip(uq/(uq+dq),.1,.9))
        nslot=[int(sum(final_ca.slot==j)) for j in range(4)]
        sh=np.array([v if n>=100 else overall for n,v in zip(nslot,st["slot_share"])])
        out={"t":repl["decision_ms"],"replica":aug.width.to_numpy(),"pooled_raw":aug.matched_width.to_numpy()/st["pool_scale"],
             "stable_slot_tilt":2*sh[f.slot.to_numpy(int)]-1}
        sub=pd.concat([generate(fit["stages"][yr],past[past.supported&past.year.eq(yr)]) for yr in (2015,2016)],ignore_index=True)
        training=earlier(sub,allf,2015,2016)
        inc=training[training["first"].ge(0)];extra=int((~inc.complete).sum())
        for arm,cols in MENUS.items():
            for key in ("terminal","first","action"):out["rep."+arm+"."+key]=repl[arm+"."+key]
            info=fit["models"][arm]["classifier"]["first"]
            if extra:
                yy=inc["first"].to_numpy(int)
                clf=HistGradientBoostingClassifier(**DECOPT).fit(inc[cols].to_numpy(float),yy)
                info=(clf,np.unique(yy),len(yy))
            out["inclusive."+arm]=three_prob(info,original[cols].to_numpy(float))
        fn=f"SUPPLEMENT_{market}_{frame}.npz";save_npz(fn,out)
        save(ROOT/f"SUPPLEMENT_MODEL_{market}_{frame}.json",{"file":fn,"sha256":digest(ROOT/fn),
             "calibration_examples_by_slot":nslot,"full_calibration_share":overall,"slot_shares":sh.tolist(),
             "additional_identified_first_crossing_train_rows":extra,"inclusive_training_size":len(inc)})
    print("pre-settlement sensitivities",market)


def seal():
    assert not list(ROOT.glob("FORWARD_*.parquet"))
    paths=[ROOT/"PRE_SETTLEMENT_ADDENDUM.md",ROOT/"asym_sensitivity.py",ROOT/"FORWARD_SEAL.json"]
    for m in SYMBOLS:
        for fr in (5,15):
            p=ROOT/f"SUPPLEMENT_MODEL_{m}_{fr}.json";r=load(p)
            assert digest(ROOT/r["file"])==r["sha256"]
            paths.extend((p,ROOT/r["file"]))
    save(ROOT/"SUPPLEMENT_SEAL.json",{"utc":datetime.now(timezone.utc).isoformat(),"files":{p.name:digest(p) for p in paths},
         "new_forward_labels_joined":0})
    print("Sensitivity forecasts sealed.")


def readback():
    from asym_scores import Cell,pin
    rows=[]
    for m in SYMBOLS:
        for fr in (5,15):
            c=Cell(m,fr);y=c.y;ok=c.complete;uu=y.u.to_numpy()/c.b;dd=y.d.to_numpy()/c.b
            with np.load(ROOT/f"SUPPLEMENT_{m}_{fr}.npz") as v:
                assert np.array_equal(c.z["decision_ms"],v["t"])
                out={"market":m,"frame":fr,"known_first":int(y["first"].ge(0).sum()),"complete":int(ok.sum()),
                      "replica_width_mean_change_bps":float(np.mean((v["replica"]-c.z["width"])*c.b)),
                      "replica_split_action_changes":int(np.sum(v["rep.split.action"]!=c.z["split.action"])),
                      "raw_up_gain_over_pooled":(pin(uu[ok],v["pooled_raw"][ok])-pin(uu[ok],c.z["raw_up"][ok])).mean(),
                      "raw_down_gain_over_pooled":(pin(dd[ok],v["pooled_raw"][ok])-pin(dd[ok],c.z["raw_down"][ok])).mean()}
                for budget,w in (("retained",c.z["width"]),("matched",c.z["matched_width"]),("replica",v["replica"])):
                    a=c.z["tilt"];b=v["stable_slot_tilt"]
                    out[budget+"_gain_stable_slot"]=.5*(pin(uu[ok],(w*(1+b))[ok])-pin(uu[ok],(w*(1+a))[ok])
                        +pin(dd[ok],(w*(1-b))[ok])-pin(dd[ok],(w*(1-a))[ok])).mean()
                for arm in ("pooled","split"):
                    out["replica_"+arm+"_action_changes"]=int(sum(v[f"rep.{arm}.action"]!=c.z[arm+".action"]))
                    for task in ("terminal","first"):
                        for label,mask in (("complete",ok),("identified",y[task].ge(0).to_numpy())):
                            truth=y.loc[mask,task].to_numpy(int)
                            for key,probs in (("primary",c.z[f"{arm}.{task}"]),("replica",v[f"rep.{arm}.{task}"])):
                                out[f"{arm}_{task}_{label}_{key}_nll"]=-np.log(probs[mask,truth]).mean()
                            if task=="first":
                                out[f"{arm}_{task}_{label}_inclusive_nll"]=-np.log(v["inclusive."+arm][mask,truth]).mean()
                rows.append(out)
    save_csv(ROOT/"REVIEW_SENSITIVITIES.csv",pd.DataFrame(rows))


if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare(sys.argv[2])
    elif sys.argv[1]=="seal":seal()
    else:readback()
