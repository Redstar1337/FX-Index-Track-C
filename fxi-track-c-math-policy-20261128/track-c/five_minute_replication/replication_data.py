"""Versioned inputs, calendar separation, historical targets and forecast-independent checks."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import os

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"asymmetric_range"
sys.path.insert(0,str(SOURCE))
import numpy as np
import pandas as pd
import joblib
from asym_data import BASE, HIST, MENUS, MIN, FX, Tape, ticks, indices, add_history, digest, load, save, put, fdata
from panel_market import calendar, save_csv, save_frame
from study_data import common, make_frame
from asym_models import generate, predicted

MARKETS=("EURUSD","USA500","USTech")
SCHEDULES=("separate","nearby")
VERSIONS=("frozen","refit")
OLD_HASH="91ed3026934a006f4c93bb77fb9d51ad8c878717c3c62cae960dd3acf8736c19"
DAY=86_400_000
ARMS=tuple(MENUS)
CONTROLS=("pooled","direct","symmetric","price")
CLAIMS={"EURUSD":("profit_log",),"USA500":("short_brier",),"USTech":("short_brier","down_pinball")}


def seal(name, files, extras):
    record={"files":{n:digest(ROOT/n) for n in files},**extras}
    out=ROOT/name
    if out.exists():
        prior=load(out)
        prior.pop("utc")
        assert prior==record
    else:
        save(out,{**record,"utc":datetime.now(timezone.utc).isoformat()})


def verify(name):
    assert all(digest(ROOT/n)==v for n,v in load(ROOT/name)["files"].items())


def register():
    orig=load(SOURCE/"DELIVERY.json")
    assert digest(SOURCE/"DELIVERY.json")==OLD_HASH
    assert all(digest(SOURCE/n)==v for n,v in orig["files_sha256"].items())
    assert not list(ROOT.glob("FORWARD_*.parquet"))
    seal("REGISTRATION.json",["PROTOCOL.md","DESIGN_REVIEWS.json","OPUS_DESIGN.txt","FABLE_DESIGN.txt"],
         dict(original_delivery=OLD_HASH,original_files=len(orig["files_sha256"]),new_forward_outcomes_joined=0,
              claims={k:list(v) for k,v in CLAIMS.items()},market_hours="local",reserved_years_decoded=0))


def check_base():
    verify("REGISTRATION.json")
    assert digest(SOURCE/"DELIVERY.json")==OLD_HASH


def overlap(a,b,other_end):
    """Count inclusive [a−1,a+16] windows intersecting any [b−1,b+other_end] in minutes."""
    if not len(a):return 0
    i=np.searchsorted(b+other_end*MIN,a-MIN,side="left")
    return int(np.count_nonzero((i<len(b))&(b[np.minimum(i,len(b)-1)]-MIN<=a+16*MIN)))


def roster(market, schedule):
    base=calendar(market)
    original=base.decision_ms.to_numpy()
    delta=0 if schedule=="original" else 20 if schedule=="nearby" else 240 if market in FX else -180
    return base.assign(anchor_ms=original,decision_ms=original+delta*MIN)


def calendar_audit(market):
    original=roster(market,"original")
    far=roster(market,"separate")
    near=roster(market,"nearby")
    out=[]
    for period in ("all","forward"):
        mask=original.eligible & (True if period=="all" else original.year.ge(2018))
        orig=original.loc[mask,"decision_ms"].to_numpy()
        alt=near.loc[mask,"decision_ms"].to_numpy()
        sep=far.loc[mask,"decision_ms"].to_numpy()
        assert not np.intersect1d(alt,sep).size
        for sch,vector in (("separate",sep),("nearby",alt)):
            assert (np.diff(vector)>17*MIN).all()
            assert not np.intersect1d(orig,vector).size
            assert overlap(vector,orig,16)==0
            extended=overlap(vector,orig,46)
            assert extended==(0 if sch=="separate" else len(vector))
            assert overlap(vector,alt if sch=="separate" else sep,16)==0
            out.append(dict(market=market,schedule=sch,period=period,eligible=len(vector),
                shared_discovery_timestamps=0,overlapping_discovery_15m_envelopes=0,overlapping_old_45m_envelopes=extended,
                overlaps_other_new_schedule=0,min_spacing_within_schedule_minutes=int(np.diff(vector).min()//MIN)))
    return out


def history(tape, r):
    base=common(tape,r)
    five=make_frame(tape,r,base,5)
    slower=r.copy()
    slower["decision_ms"]=(r.decision_ms//(15*MIN))*(15*MIN)
    assert ((r.decision_ms-slower.decision_ms).isin([0,5*MIN])).all()
    fifteen=make_frame(tape,slower,common(tape,slower),15)
    out=five[["market","frame","decision_ms","anchor_ms","year","slot","eligible","calendar_reason",
              "base_ok","supported","m0","b","cost",*BASE]].copy()
    out["support_15_close_ms"]=slower.decision_ms
    out["support_15"]=fifteen.supported
    out["joint"]=five.supported & fifteen.supported
    return pd.concat([out.reset_index(drop=True),add_history(tape,five)],axis=1)


def original_compatibility(tape, fits):
    market=tape.market
    ours=history(tape,roster(market,"original"))
    old=fdata(market,5)
    assert np.array_equal(ours.decision_ms,old.decision_ms)
    assert np.array_equal(ours.joint,old.joint)
    for field in [*BASE,*HIST,"m0","b","cost","at_bid","at_ask"]:
        np.testing.assert_allclose(ours[field],old[field],rtol=1e-13,atol=1e-13,equal_nan=True)
    view=ours[ours.joint&ours.year.ge(2018)]
    calls=predicted(market,5,generate(fits["stages"][2018],view),fits["models"])
    with np.load(SOURCE/f"PRED_{market}_5.npz") as expected:
        assert set(calls)==set(expected.files)
        for key in calls:np.testing.assert_allclose(calls[key],expected[key],rtol=1e-13,atol=1e-13,equal_nan=True)
    return dict(original_eligible=int(ours.eligible.sum()),matched_original_forward_forecasts=len(view),
                forecast_arrays_reproduced=len(calls),asof_fields_reproduced=len(BASE)+len(HIST)+5)


def label_frame(tape, f, period):
    mask=f.eligible & (f.year.lt(2018) if period=="PRIOR" else f.year.ge(2018))
    f=f[mask].reset_index(drop=True)
    t=f.decision_ms.to_numpy()
    cutoff=int(pd.Timestamp("2018-01-01" if period=="PRIOR" else "2022-01-01",tz="UTC").timestamp())*1000
    assert t.max()+17*MIN<cutoff
    grid=t[:,None]+MIN*np.arange(15)
    ix,ok=indices(tape,grid)
    previous,seen=indices(tape,t-MIN)
    q=ticks(tape,"close")
    initial=q[previous]
    close=q[ix]
    ok &= seen[:,None]
    greatest=np.maximum(initial,np.where(ok,close,0).max(axis=1))
    least=np.minimum(initial,np.where(ok,close,np.iinfo(np.int64).max).min(axis=1))
    assert max(greatest.max(),initial.max())<np.sqrt(np.iinfo(np.int64).max)
    u=np.where(seen,1e4*np.log(greatest/initial),np.nan)
    d=np.where(seen,1e4*np.log(initial/least),np.nan)
    complete=ok.all(axis=1)
    path=1e4*np.log(close/initial[:,None])
    prefix=np.cumprod(ok,axis=1).astype(bool)
    hit=(np.abs(path)>=f.b.to_numpy()[:,None])&prefix
    first=np.where(hit.any(axis=1),1+np.sign(path[np.arange(len(f)),hit.argmax(axis=1)]),1)
    eb,ea,ek,_=tape.opens(t+MIN)
    xb,xa,xk,_=tape.opens(t+16*MIN)
    em,xm=(eb+ea)/2,(xb+xa)/2
    vals=dict(decision_ms=t,year=f.year,complete=complete,complete15=complete,partial_up=u,partial_down=d,
        u=np.where(complete,u,np.nan),d=np.where(complete,d,np.nan),
        dominance=np.where(complete,1+np.sign(greatest*least-initial**2),-1),
        terminal=np.where(ok[:,-1],1+np.sign(close[:,-1]-initial),-1),
        first=np.where(f.base_ok&(complete|hit.any(axis=1)),first,-1).astype(int),
        rv15=np.where(complete,(np.diff(path,axis=1,prepend=0)**2).sum(axis=1),np.nan),
        entry_seen=ek,exit_seen=xk,entry_bid=eb,entry_ask=ea,exit_bid=xb,exit_ask=xa,gross=1e4*(xm/em-1))
    for n in (5,10,15):
        vals[f"max{n}"]=np.where(ok[:,:n].all(axis=1),np.abs(path[:,:n]).max(axis=1),np.nan)
    for sign,name in ((1,"long"),(-1,"short")):
        if tape.market in FX:
            en,ex=(ea,xb) if sign==1 else (eb,xa)
            pnl=1e4*(sign*(ex-en)-.00005*(en+ex))/en
        else:
            point,fee=(5,4.97) if tape.market=="USA500" else (2,2.72)
            pnl=1e4*(sign*(xm-em)*point-fee)/((em+sign*.375)*point)
        vals[name]=pnl
    assert not ((vals["long"]>0)&(vals["short"]>0)).any()
    vals["profitable"]=np.where(ek&xk,np.where(vals["long"]>0,2,np.where(vals["short"]>0,0,1)),-1)
    return pd.DataFrame(vals)


def data_phase(market,period):
    check_base()
    if period=="FORWARD":verify("FORECAST_SEAL.json")
    tape=Tape(market)
    records={}
    if period=="PRIOR":
        fits=joblib.load(SOURCE/f"FITS_{market}_5.joblib")
        info=original_compatibility(tape,fits)
        save(ROOT/f"COMPAT_{market}.json",info)
        save_csv(ROOT/f"CALENDAR_{market}.csv",pd.DataFrame(calendar_audit(market)))
    for sch in SCHEDULES:
        if period=="PRIOR":
            f=history(tape,roster(market,sch))
            save_frame(ROOT/f"INPUT_{market}_{sch}.parquet",f)
        else:
            proof=load(ROOT/f"PRIOR_SEAL_{market}.json")
            n=f"INPUT_{market}_{sch}.parquet"
            assert digest(ROOT/n)==proof["files"][n]
            f=pd.read_parquet(ROOT/n)
        name=f"{period}_{market}_{sch}.parquet"
        y=label_frame(tape,f,period)
        save_frame(ROOT/name,y)
        records[sch]={"eligible":len(y),"joint_2018_21":int((f.joint&f.year.ge(2018)).sum())}
    names=[f"{period}_{market}_{s}.parquet" for s in SCHEDULES]
    if period=="PRIOR":names += [f"INPUT_{market}_{s}.parquet" for s in SCHEDULES]+[f"COMPAT_{market}.json",f"CALENDAR_{market}.csv"]
    seal(f"{period}_SEAL_{market}.json",names,dict(market=market,data_code=digest(Path(__file__)),rosters=records,
        latest_decoded_normalized_minute=tape.receipt["latest_decoded_normalized_minute"],archive=tape.receipt["archive_sha256"]))
    print(market,period,records,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="register":register()
    else:data_phase(sys.argv[2],sys.argv[1])
