"""Input custody, scheduled sessions and executable paired-minute coordinates."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,hashlib
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
LANE=ROOT.parent
EV=LANE.parent.parent
sys.path.insert(0,str(LANE/"multi_market_ew"))
from panel_market import Tape, save_frame, save_csv
from bind_inputs import digest,save,put,load,FX
MARKETS=("EURUSD","GBPUSD","USA500","USTech")
FRAMES=(5,15)
ROUTES=("break","fade","retest")
LEVELS=np.array([.10,.20,.25,.30,.50])
FIRST="2013-01-01"
LAST="2021-12-20"
MIN=60000
FXROOT=EV/"fxi-two-tracks-20261126"/"track-b"
CASHROOT=EV/"fxi-entry-clock-and-proxy-validation-20261127"/"track-b"/"supplement"/"cash-range"
BIDROOT=EV/"fxi-track-a-market-first-20261126"/"coordinator_fx_daily"
CLOCK=EV/"fxi-track-b-cash-close-20261128"/"track-b"/"CALENDAR_ROSTER.csv"
NOTE=EV/"fxi-track-c-adr-design-discussion-20261129"/"COORDINATOR_NOTE.md"
READINESS=EV/"fxi-entry-clock-and-proxy-validation-20261127"/"track-a"/"supplement"/"source-repair-plan"/"RANGE_DATES.csv"
PARENT=LANE/"adr_leg_framework_20261129"/"FRAMEWORK.md"


def seal(name,files,extra):
    obj={"files":{str(k):digest(ROOT/k) for k in files},**extra}
    path=ROOT/name
    if path.exists():
        old=load(path);old.pop("utc")
        if old!=obj:raise ValueError("Receipt differs: "+name)
    else:save(path,{**obj,"utc":datetime.now(timezone.utc).isoformat()})


def verify(name):
    obj=load(ROOT/name)
    for k,v in obj["files"].items():
        if digest(ROOT/k)!=v:raise ValueError(name+": "+k)
    return obj


def source_files(m):
    if m in FX:
        r=FXROOT/"07_development"/(m+"-5m")
        return [r/"SESSIONS.parquet",r/"COMPLETE.json",FXROOT/"03_range_reconciliation"/(m+"-RANGES.parquet"),
                BIDROOT/(m+"_NY17_D1.parquet"),READINESS,BIDROOT/"VERIFIED.json"]
    return [CASHROOT/m/"CASH_RANGES.parquet",CASHROOT/m/"SOURCE_SEAL.json",CLOCK,CASHROOT/"SOURCE_VERIFICATION.json"]


def register():
    assert digest(NOTE)=="23d76d30d786861ff9cc0a3515bda769b4c0c69726616f8cc972c3f13db0a5a6"
    assert digest(PARENT)=="4facbe8d595f62bda48d02a2f84d4e655a62f8d1d304834e19b647ae3c56fda4"
    files={str(p):digest(p) for p in {NOTE,PARENT,LANE/"multi_market_ew"/"panel_market.py",LANE/"multi_market_ew"/"SOURCES.json",
                                       *(p for m in MARKETS for p in source_files(m))}}
    for m in MARKETS:
        if m in FX:
            a,b,*_=source_files(m);assert load(b)["files"][a.name]==digest(a)
    assert digest(CLOCK)=="521f4f90fc8b2036b5a57113617057bbe732e4cb12bc5cbc2f6446001c64c273"
    save(ROOT/"SOURCES.json",files)
    seal("DESIGN_SEAL.json",["PROTOCOL.md","METHODS.md","PREFORWARD_REVISIONS.md","OPUS_DESIGN.txt","DESIGN_REVIEW.json","SOURCES.json"],
         {"new_forward_payoffs_opened":0,"reserve_start":"2022-01-01","source_tip":"10e4cf1c032222a519db8f633043fbed235f8baf"})


def lagged(values,mask):
    return values.where(mask).loc[mask].shift().rolling(14,min_periods=14).mean().reindex(values.index)


def schedule(m):
    binding=load(ROOT/"SOURCES.json")
    for p in source_files(m):assert digest(p)==binding[str(p)]
    paths=source_files(m)
    if m in FX:
        s=pd.read_parquet(paths[0])
        ranges=pd.read_parquet(paths[2]).set_index("session").loc[s.session].reset_index()
        primary=ranges.reconciled_adr14
        counted=s.calendar_status.ne("documented_closed")
        np.testing.assert_allclose(primary,lagged(ranges.reconciled_range,counted),equal_nan=True)
        strict=s.strict_m1_adr14
        base=pd.read_parquet(paths[3]).set_index("session").loc[s.session].reset_index()
        val=(base.bid_h1_high-base.bid_h1_low).where(base.bid_h1_supported,
            (base.bid_m1_high-base.bid_m1_low).where(base.bid_m1_supported))
        bid=lagged(val,counted)
        admitted=s.calendar_status.isin(["ordinary","documented_early_close"])
        s=s.assign(adr=primary,strict=strict,bid_only=bid,admitted=admitted)
        # Independently published mask is tied to the eligible current session.
        ready=pd.read_csv(READINESS)
        ready=ready[ready.market.eq("JFOREX_"+m)].set_index("session").loc[s.session]
        expected=ready.bid_only_range_supported.fillna(0).to_numpy(bool)
        if not np.array_equal((s.bid_only.notna()&s.admitted).to_numpy(),expected & s.admitted.to_numpy()):
            # Enforce the published source support even on broader offline reconstructions.
            s.loc[~expected,"bid_only"]=np.nan
        assert (s.bid_only.notna()|~(expected & s.admitted.to_numpy())).all()
    else:
        s=pd.read_parquet(paths[0])
        c=pd.read_csv(CLOCK,usecols=["date","market","traded_calendar_status","calendar_eligible"])
        c=c[c.market.eq(m)].set_index("date").loc[s.session]
        counted=s.state.eq("scheduled")
        np.testing.assert_allclose(s.adr14_cash_range_h1_m1_qualified,lagged(s.cash_range_h1_m1_qualified,counted),equal_nan=True)
        s=s.assign(adr=s.adr14_cash_range_h1_m1_qualified,strict=s.adr14_strict_cash_m1_range,bid_only=np.nan,
                   admitted=c.calendar_eligible.to_numpy(bool),calendar_status=c.traded_calendar_status.to_numpy(),
                   flatten_minute=s.close_minute-1)
    s=s[s.session.between(FIRST,LAST)].reset_index(drop=True)
    assert s.session.is_unique and (s.flatten_minute[s.admitted]==s.close_minute[s.admitted]-1).all()
    s["date_id"]=pd.to_datetime(s.session).to_numpy(dtype="datetime64[D]").astype(np.int64)
    s["year"]=s.session.str[:4].astype(int)
    return s[["session","date_id","year","open_minute","close_minute","flatten_minute","admitted",
              "calendar_status","adr","strict","bid_only"]]


def numbers(m):
    return (.00001,0.,.00005,0.) if m in FX else (.25,.375,0.,.61/(5 if m=="USA500" else 2))


def market_day(tape,start,end):
    t=np.arange(start,end,dtype=np.int64)*MIN
    pos=tape.index.get_indexer(t);ix=pos.clip(0)
    good=(pos>=0)&tape.valid[ix]
    if tape.market not in FX:good &= tape.x["ask_open"][ix]>tape.x["bid_open"][ix]
    keys=[side+"_"+field for side in ("bid","ask") for field in ("open","high","low","close")]
    a=np.column_stack([tape.x[k][ix] for k in keys])
    a[~good]=np.nan
    bo,bh,bl,bc,ao,ah,al,ac=a.T
    ex=np.empty((2,len(a),7))
    if tape.market in FX:
        ex[0]=np.column_stack((bo,bc,bl,bl,bh,bh,ao))
        ex[1]=np.column_stack((-ao,-ac,-ah,-ah,-al,-al,-bo))
    else:
        o=(bo+ao)/2;c=(bc+ac)/2
        low=(bl+al)/2;high=(bh+ah)/2
        q1=(bh+al)/2;q2=(bl+ah)/2
        low_known=np.minimum.reduce([q1,q2,o,c,al])
        high_known=np.maximum.reduce([q1,q2,o,c,bh])
        pad=.375
        ex[0]=np.column_stack((o-pad,c-pad,low-pad,low_known-pad,high_known-pad,high-pad,o+pad))
        ex[1]=np.column_stack((-o-pad,-c-pad,-high-pad,-high_known-pad,-low_known-pad,-low-pad,-o+pad))
    return a,ex


def native(a,frame):
    n=len(a)//frame
    g=a[:n*frame].reshape(n,frame,8)
    bars=np.column_stack((g[:,0,0],g[:,:,1].max(1),g[:,:,2].min(1),g[:,-1,3],
                          g[:,-1,7],g[:,0,4],(g[:,-1,7]+g[:,-1,3])/2))
    bars[~np.isfinite(g).all(axis=(1,2))]=np.nan
    return bars


if __name__=="__main__":
    register()
