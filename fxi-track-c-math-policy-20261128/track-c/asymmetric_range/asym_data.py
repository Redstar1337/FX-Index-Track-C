"""Version binding, decision-time history and separate path targets."""

from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import sys
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"zeta_sat_transfer"
PARENT_DIGEST="bdb6af6456c0baceb98544e0c4e51fe55d1ff05d20abd9787e9f7646de4983e8"
sys.path.insert(0,str(PARENT))
import numpy as np
import pandas as pd
from study_data import BASE, FX, MIN, SYMBOLS, Tape, digest, load, put, save
from experiment import actuals,features_for
from panel_market import save_frame,save_csv

HIST=["semivar15","semivar60","last_skew15","prior_skew15"]
SIGNED={"mom1","mom3","mom12","location",*HIST,"tilt"}
MENUS={"price":BASE,"symmetric":BASE+["width"],"direct":BASE+["width",*HIST],
       "pooled":BASE+["width",*HIST,"amount"],"split":BASE+["width",*HIST,"amount","tilt"]}
FAMILIES=("retained","matched")
WIDTH_ARMS=("equal","slot","split","swapped")


def register():
    assert digest(PARENT/"DELIVERY.json")==PARENT_DIGEST
    receipt=load(PARENT/"DELIVERY.json")
    assert all(digest(PARENT/n)==h for n,h in receipt["files_sha256"].items())
    review=load(ROOT/"DESIGN_REVIEW.json")
    assert digest(ROOT/"OPUS_DESIGN.txt")==review["local_sha256"]
    path=ROOT/"REGISTRATION.json"
    files={k:digest(ROOT/k) for k in ("PROTOCOL.md","METHODS.md","OPUS_DESIGN.txt","DESIGN_REVIEW.json")}
    rec={"parent_delivery_sha256":PARENT_DIGEST,"files":files,"new_forward_outcomes_joined":0,
         "markets":list(SYMBOLS),"frames":[5,15],"terminal_clock_minutes":15,"fill_slots":[1,16],
         "forward_years":[2018,2019,2020,2021],"reserved_years_decoded":0}
    if path.exists():
        old=load(path);old.pop("registered_utc");assert old==rec
    else:save(path,{**rec,"registered_utc":datetime.now(timezone.utc).isoformat()})
    print("Registered the four-market two-sided study.")


def bind_parent():
    r=load(ROOT/"REGISTRATION.json")
    assert digest(PARENT/"DELIVERY.json")==r["parent_delivery_sha256"]
    assert all(digest(ROOT/n)==h for n,h in r["files"].items())


def ticks(tape,kind):
    return (np.rint(tape.x[f"bid_{kind}"]*tape.unit).astype(np.int64)+
            np.rint(tape.x[f"ask_{kind}"]*tape.unit).astype(np.int64))


def indices(tape,grid):
    pos=tape.index.get_indexer(grid.ravel()).reshape(grid.shape)
    ix=np.maximum(pos,0)
    return ix,(pos>=0)&tape.valid[ix]


def add_history(tape,base):
    t=base.decision_ms.to_numpy()
    ix,valid=indices(tape,t[:,None]-MIN*np.arange(60,0,-1))
    good=valid.all(axis=1)&base.eligible.to_numpy()
    assert np.array_equal(good,base.base_ok)
    initial=ticks(tape,"open")[ix[:,0]]
    closes=ticks(tape,"close")[ix]
    prices=np.c_[initial,closes]
    r=1e4*np.log(prices[:,1:]/prices[:,:-1])
    ans={}
    for h in (15,60):
        rr=r[:,-h:]
        var=(rr**2).sum(axis=1)
        ans[f"semivar{h}"]=np.divide((rr*abs(rr)).sum(axis=1),var,out=np.zeros(len(t)),where=var>0)
    for label,first,last in (("last_skew15",45,60),("prior_skew15",30,45)):
        z=1e4*np.log(prices[:,first:last+1]/prices[:,first,None])
        u=z.max(axis=1);d=-z.min(axis=1);total=u+d
        ans[label]=np.divide(u-d,total,out=np.zeros(len(t)),where=total>0)
    for kind in ("bid","ask"):
        ans["at_"+kind]=tape.x[kind+"_close"][ix[:,-1]]
    return pd.DataFrame({k:np.where(good,v,np.nan) for k,v in ans.items()})


def inputs(market):
    bind_parent()
    tape=Tape(market)
    f=features_for(market,5)
    new=add_history(tape,f)
    basecols=["market","frame","decision_ms","year","slot","eligible","calendar_reason","supported","joint","base_ok","b","m0","cost",*BASE]
    parts=[]
    for frame in (5,15):
        ff=features_for(market,frame)
        assert np.array_equal(ff.decision_ms,f.decision_ms)
        parts.append(pd.concat([ff[basecols].reset_index(drop=True),new],axis=1))
    path=ROOT/f"INPUTS_{market}.parquet";save_frame(path,pd.concat(parts,ignore_index=True))
    save(ROOT/f"INPUT_SEAL_{market}.json",{"file":path.name,"sha256":digest(path),"data_code":digest(Path(__file__)),
         "latest_decoded_normalized_minute":tape.receipt["latest_decoded_normalized_minute"],
         "source_archive":tape.receipt["archive_sha256"]})
    print(market,len(f),"scheduled clocks",int((f.joint & f.year.ge(2018)).sum()),"joint forward")


def fdata(market,frame):
    receipt=load(ROOT/f"INPUT_SEAL_{market}.json")
    assert receipt["sha256"]==digest(ROOT/receipt["file"])
    f=pd.read_parquet(ROOT/receipt["file"])
    return f[f.frame.eq(frame)].reset_index(drop=True)


def build_labels(market,period):
    bind_parent()
    assert period in ("prior","forward")
    if period=="forward":
        seal=load(ROOT/"FORWARD_SEAL.json")
        assert all(digest(ROOT/n)==h for n,h in seal["files"].items())
    f=fdata(market,5)
    f=f[f.eligible&(f.year.lt(2018) if period=="prior" else f.year.ge(2018))].reset_index(drop=True)
    old=actuals(market,period).set_index("decision_ms").loc[f.decision_ms].reset_index()
    tape=Tape(market);t=f.decision_ms.to_numpy()
    assert np.all(t+17*MIN<int(pd.Timestamp("2018-01-01" if period=="prior" else "2022-01-01",tz="UTC").timestamp())*1000)
    ix,valid=indices(tape,t[:,None]+MIN*np.arange(15))
    previous,present=indices(tape,t-MIN)
    c=ticks(tape,"close");init=c[previous]
    v=c[ix];valid &=present[:,None]
    least=np.minimum(init,np.where(valid,v,np.iinfo(np.int64).max).min(axis=1))
    greatest=np.maximum(init,np.where(valid,v,0).max(axis=1))
    # Products fit int64 at the registered native FX and CFD price scales.
    assert max(greatest.max(),init.max())<np.sqrt(np.iinfo(np.int64).max)
    u=np.where(present,1e4*np.log(greatest/init),np.nan)
    d=np.where(present,1e4*np.log(init/least),np.nan)
    complete=valid.all(axis=1)
    signed_extreme=np.sign(greatest*least-init*init).astype(int)
    endpoint=np.sign(v[:,-1]-init).astype(int)
    fclass=np.where(old.k>0,1+old.hit_side.fillna(0),1)
    first_known=f.base_ok & ((old.k>0)|(old.prefix==15))
    priced=old.entry_seen.to_numpy()&old.exit_seen.to_numpy()
    assert not ((old.long>0)&(old.short>0)).any()
    out=old[["market","decision_ms","year","gross","long","short","entry_seen","exit_seen","entry_bid","entry_ask","exit_bid","exit_ask"]].copy()
    out["complete"]=complete;out["partial_up"]=u;out["partial_down"]=d
    out["u"]=np.where(complete,u,np.nan);out["d"]=np.where(complete,d,np.nan)
    out["dominance"]=np.where(complete,1+signed_extreme,-1)
    out["terminal"]=np.where(valid[:,-1],1+endpoint,-1)
    out["first"]=np.where(first_known,fclass,-1).astype(int)
    out["profitable"]=np.where(priced,np.where(old.long>0,2,np.where(old.short>0,0,1)),-1)
    out["rv15"]=old.rv15;out["max15"]=old.max15
    for h in (5,10):
        out[f"max{h}"]=old[f"max{h}"]
    out["complete15"]=complete;out["b"]=f.b
    np.testing.assert_allclose(np.maximum(out.u,out.d),old.max15,rtol=1e-10,atol=5e-12,equal_nan=True)
    assert np.array_equal(complete,old.complete15)
    path=ROOT/f"{period.upper()}_{market}.parquet";save_frame(path,out)
    save(ROOT/f"{period.upper()}_SEAL_{market}.json",{"file":path.name,"sha256":digest(path),
         "max_maturity_ms":int(t.max()+17*MIN),"outcomes":len(out),"data_code":digest(Path(__file__))})
    print(market,period,len(out),"paired opportunity targets")


def labels(market,period):
    seal=load(ROOT/f"{period.upper()}_SEAL_{market}.json")
    assert digest(ROOT/seal["file"])==seal["sha256"]
    return pd.read_parquet(ROOT/seal["file"])


if __name__=="__main__":
    if sys.argv[1:] == ["register"]:register()
    elif sys.argv[1]=="inputs":inputs(sys.argv[2])
    else:build_labels(sys.argv[2],sys.argv[1])
