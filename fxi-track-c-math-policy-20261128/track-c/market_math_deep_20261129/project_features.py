"""Look up the project's as-of market features at exact closed UTC minutes on either side."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parents[2]/"fxi-track-b-cross-timeframe-20261126"/"run"
ARCHIVE_PIN="4178b9c2408a1f4bc276e5e28b00578a62640bac6b62e8cb8e598f80f51464de"
FIELD_PINS={37:"1675a0c14b132c4e5104fc6746b250780a7f8b27fe0289f55d62ce378fa94742",48:"6470272ac23be5abb7db64460f470ee7a875cf81ed3e6a2d83fd724dc5ebc450"}
MARKETS=("EURUSD","GBPUSD","USA500","USTech")
FRAMES=(1,3,5,15,30)
LOW=int(pd.Timestamp("2013-01-01",tz="UTC").timestamp()//60)
HIGH=int(pd.Timestamp("2022-01-01",tz="UTC").timestamp()//60)
MOMENTUM=("macd","macd_change","rads_level","rads_gap","ema174_distance")
EXTRA=("macd_signal","macd_gap","macd_slope","macd_curvature","rads_slope","rads_cross","ema89_slope","ema89_distance","ema174_slope","ema729_slope","ema729_distance")

def digest(p):
    with Path(p).open("rb") as f:return file_digest(f,"sha256").hexdigest()
def pin(p,expected):
    if digest(p)!=expected:raise ValueError(f"Source digest mismatch {p}")
    return p
def load_json(p):return json.loads(p.read_bytes())

@lru_cache(maxsize=1)
def manifest():return load_json(pin(ARCHIVE/"DELIVERY.json",ARCHIVE_PIN))["partitions_sha256"]

@lru_cache(maxsize=3)
def tape(market,frame):
    if market not in MARKETS or frame not in FRAMES:raise ValueError((market,frame))
    rel=f"04_development_tapes/{market}-{frame}m";p=ARCHIVE/rel
    seal=manifest()[rel+"/COMPLETE.json"]
    meta=load_json(pin(p/"COMPLETE.json",seal))
    n=48 if frame in (5,15) else 37
    if (meta["market"],meta["width"],meta["start"],meta["end"])!=(market,frame,"2013-01-01","2022-01-01"):raise ValueError("Unexpected tape scope")
    files=meta["files"]
    if files["FIELDS.json"]!=FIELD_PINS[n]:raise ValueError("Unexpected field definitions")
    for key in ("FIELDS.json","BOOK.parquet","FIELDS.npy"):pin(p/key,files[key])
    defs=load_json(p/"FIELDS.json");names=defs["names"]
    minutes=pq.read_table(p/"BOOK.parquet",columns=["decision_minute"]).column(0).to_numpy().astype("int64",copy=False)
    values=np.load(p/"FIELDS.npy",mmap_mode="r",allow_pickle=False)
    if len(names)!=n or values.shape!=(len(minutes),2,n) or len(minutes)!=meta["observed_decisions"]:raise ValueError("Tape shape mismatch")
    if minutes[0]<LOW or minutes[-1]>=HIGH or not (np.diff(minutes)>0).all():raise ValueError("Unsafe or ambiguous minute index")
    return minutes,values,names,seal,defs["definition"]

def lookup(market,frame,utc_minutes,side,fields=MOMENTUM):
    """Return NaNs on unmatched clocks. Supply UTC bar-close minutes and side +1 or -1."""
    minutes=np.asarray(utc_minutes)
    if minutes.ndim!=1 or not np.issubdtype(minutes.dtype,np.integer):raise ValueError("Integer UTC-minute vector required")
    if ((minutes<LOW)|(minutes>=HIGH)).any():raise ValueError("Requested minute outside pre-2022 window")
    signs=np.broadcast_to(np.asarray(side),minutes.shape)
    if not np.isin(signs,[-1,1]).all():raise ValueError("Side must equal +1 or -1")
    clocks,values,names,_,_=tape(market,int(frame))
    cols=np.array([names.index(name) for name in fields],dtype=int)
    idx=np.searchsorted(clocks,minutes);keep=idx<len(clocks);keep &= clocks[np.minimum(idx,len(clocks)-1)]==minutes
    result=np.full((len(minutes),len(cols)),np.nan,dtype="float32")
    result[keep]=values[idx[keep,None],(signs[keep,None]==-1).astype(int),cols]
    return pd.DataFrame(result,columns=list(fields)),keep
