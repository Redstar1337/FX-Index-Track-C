"""Frozen earlier side scores, calendar probes, and safe local quote inputs."""
from functools import lru_cache
from pathlib import Path
import os
import sys

sys.dont_write_bytecode=True
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
ROOT=Path(__file__).resolve().parent
DEEP=ROOT.parent
WAVE=DEEP.parent/"market_math_wave1_20261129"
ENTRY=DEEP/"01_setup_free"
sys.path.insert(0,str(WAVE))
import common as c
import numpy as np
import pandas as pd

DEPTH=c.EV/"fxi-track-a-limit-depth-20261128"/"track-a"
TICKS=c.EV/"fxi-next-both-tracks-20261127"/"track-a"
CONTEXT=DEEP/"shared_context"
ID=["date_id","t"]
MKT="EURUSD"
ROSTERS=("broad","positive","tick_audit")
FILL_FEATURES=["side","utc_sin","utc_cos","slot","time_left","spread_bps","spread_risk","width_bps",
               "side_score","score_margin","elapsed_ret5","elapsed_ret15","elapsed_ret30","elapsed_ret60",
               "rv15","rv30","rv60"]
EXTRA=["span_bps","sf_location","used14","time_left","relative_eff15","relative_eff60",
       "body_fraction","wick_imbalance","range12_tr20","return_3_bps","return_12_bps","tr20_bps","tr5_tr20",
       "macd","macd_change","rads_level","rads_gap","ema174_distance","macd_slope","rads_slope",
       "adx14","path_efficiency_20","effective_bars_20"]
FULL=list(dict.fromkeys(FILL_FEATURES+EXTRA))
SHARED=["adx14","path_efficiency_20","effective_bars_20"]
BASE=["candidate","watch_id","date_id","t","year","phase","utc","flat_utc","open_utc","side",
      "bid_micro","ask_micro","ref_micro","entry_ref_signed","limit_signed","protect_up","protect_down","expiry"]


def pin(path,sha):
    assert c.digest(path)==sha,path
    return path


def save(name,data):
    (c.save_csv if name.endswith(".csv") else c.save_frame)(ROOT/name,data)


def obj(name,data):
    c.save(ROOT/name,data)


def read(name,cols=None):
    return pd.read_parquet(ROOT/name,columns=cols)


def seal(name,keys,**extra):
    item={"files":{key:c.digest(ROOT/key) for key in keys},**extra}
    path=ROOT/name
    if path.exists():
        current=c.load(path)
        current.pop("utc")
        assert current==item,name
    else:
        obj(name,{**item,"utc":c.utc()})


def verify(name):
    item=c.load(ROOT/name)
    for key,sha in item["files"].items():
        pin(ROOT/key,sha)
    return item


@lru_cache(maxsize=1)
def source_bindings():
    w=c.load(pin(WAVE/"DELIVERY.json","586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"))["files"]
    e=c.load(pin(ENTRY/"DELIVERY.json","d89032eeed2d339243fdd1386fa285d762c41872dfb7561558f071abe7b2ccc7"))["files"]
    old=c.load(pin(c.OLD/"DELIVERY.json",c.BASE_SHA))["files"]
    ctx=c.load(pin(CONTEXT/"DELIVERY.json","b7b13ae2b2b3107bafd20747fe34581cea30d4c2c41451600e997f9ae24e89aa"))
    safe=c.LANE/"multi_market_ew"
    sv=c.load(pin(safe/"DELIVERY.json","84b41a18f46e287835114b9ebeead56ded0c321f136cf8c8bd224625f6bbac3b"))["files_sha256"]
    bind=[WAVE/"DELIVERY.json",ENTRY/"DELIVERY.json",c.OLD/"DELIVERY.json",safe/"DELIVERY.json",
          CONTEXT/"DELIVERY.json",pin(CONTEXT/"EURUSD_5.parquet",ctx["files"]["EURUSD_5.parquet"]),
          pin(DEEP/"FINAL_BATCH_INPUTS.md","1f383234c3645c7e602314e01d09484f4fed2e8c0715b80dfbedac93512941cf"),
          pin(DEPTH/"depth_quotes.py","fab56854074d1657ead4b4ac08d113efd59510aa8484d32a83ab062f87780f40"),
          pin(DEPTH/"depth_common.py","5a8caf7abf235ee36409ced502a348b89053c192e95df17a0dcb9cbb7fb7c04b"),
          pin(DEPTH/"TICK_HOURS_EURUSD.json","084b70d9a0357cab31dbb7484bce648d56263ad0e097b01a2c6a9f018b6572ef"),
          pin(TICKS/"tick_source.py","4e1858413c1e05df155d762281eabee6af74a38a55cc41d96c417ae544af580f")]
    bind += [pin(WAVE/key,w[key]) for key in ("routes.py","verify_routing.py","PROTOCOL.md","REVIEWED_20.csv",
               "common.py","score.py","ROUTE_gate_HOURS.json","ROUTE_forward_HOURS.json")]
    bind += [pin(ENTRY/key,e[key]) for key in ("ENTRY_CALLS_EURUSD_5.parquet","PREFIX_EURUSD_5.parquet",
               "ENTRY_ISSUED_EURUSD_5.json","ENTRY_LOCK.json","PROTOCOL.md","FEATURE_SOURCE.md")]
    bind += [pin(c.OLD/k,old[k]) for k in ("SESSIONS_EURUSD.parquet","leg_models.py","leg_sources.py")]
    bind += [pin(safe/k,sv[k]) for k in ("panel_market.py","bind_inputs.py","SOURCES.json")]
    bind += [TICKS/"bound.py",TICKS/"source_calendar.py"]
    return {"files":{str(path):c.digest(path) for path in bind},"feature_axis":{"price":FILL_FEATURES,"augmented":FULL},
            "reserve_from":"2022-01-01"}


@lru_cache(maxsize=1)
def ordered_hours():
    out={}
    for path in (DEPTH/"TICK_HOURS_EURUSD.json",WAVE/"ROUTE_gate_HOURS.json",WAVE/"ROUTE_forward_HOURS.json"):
        hours=c.load(path)["hours"]
        for key,row in hours.items():
            if row.get("sha256") and row.get("rows",0)>0:
                h=int(key)
                assert h%60==0
                if h in out:
                    assert out[h]==row["sha256"]
                else:
                    out[h]=row["sha256"]
    return out


def quotes():
    from routes import SafeQuotes
    tape=SafeQuotes()
    assert tape.safe["latest_decoded_normalized_minute"]<"2022-01-01"
    return tape


def mk_phase(days):
    return np.where(days.year<=2016,"fit",np.where(days.year==2017,"gate","forward"))


def session_list():
    days=c.days(MKT)
    days=days[days.admitted&days.year.ge(2015)].copy()
    reserve=((days.year==2016)&days.date_id.ge(c.cutoff(2016)))|((days.year==2017)&days.date_id.ge(c.cutoff(2017)))
    days=days[~reserve].copy().reset_index(drop=True)
    days["phase"]=mk_phase(days)
    days["n"]=(days.close_minute-days.open_minute-3)//5
    assert days.n.min()>=6
    return days


def hashed_slot(d,b):
    x=(int(d)*0x9E3779B1+(int(b)+1)*0x85EBCA77)&0xffffffff
    x=((x^(x>>16))*0x7FEB352D)&0xffffffff
    x=((x^(x>>15))*0x846CA68B)&0xffffffff
    return ((x^(x>>16))%7)-3


def make_roster():
    source_bindings()
    tape=quotes()
    days=session_list()
    columns=["date_id","t","year","utc","open_minute","flat","side","price_ready","augmented","entry_fit_end_year"]
    entire=pd.read_parquet(ENTRY/"ENTRY_CALLS_EURUSD_5.parquet",columns=columns)
    whole=entire[entire.date_id.isin(days.date_id)].reset_index(drop=True)
    assert len(whole)==int(days.n.sum())*2
    odds=whole.iloc[::2].reset_index(drop=True);evens=whole.iloc[1::2].reset_index(drop=True)
    assert (odds.side==1).all() and (evens.side==-1).all() and np.array_equal(odds.utc,evens.utc)
    assert (odds.entry_fit_end_year<odds.year).all()
    axis=odds[ID+["year","utc","open_minute","flat","price_ready","entry_fit_end_year"]].copy()
    axis["long_score"],axis["short_score"]=odds.augmented,evens.augmented
    a,b=axis.long_score.to_numpy(),axis.short_score.to_numpy()
    axis["side"]=np.where(a>b,1,np.where(b>a,-1,0)).astype("int8")
    axis["side_score"]=np.maximum(a,b)
    axis["score_margin"]=np.abs(a-b)
    keep=[]
    for day in days.itertuples(index=False):
        for j in range(6):
            a,b=j*day.n//6+1,(j+1)*day.n//6
            t=5*min(b,max(a,(a+b)//2+hashed_slot(day.date_id,j)))
            keep.append((day.date_id,t))
    grid=pd.DataFrame(keep,columns=ID)
    broad=grid.merge(axis,on=ID,validate="one_to_one").assign(roster="broad")
    assert len(broad)==6*len(days)
    positive=axis[axis.side_score.gt(0)&axis.side.ne(0)].assign(roster="positive")
    hrs=ordered_hours()
    time={h+i for h in hrs for i in (0,15,30,45)}
    forensic=axis[axis.utc.isin(time)].assign(roster="tick_audit")
    sample=pd.concat([broad,positive,forensic],ignore_index=True)
    item=sample.drop(columns="roster").drop_duplicates(ID).sort_values(ID).reset_index(drop=True)
    sample=sample[["roster",*ID]]
    item["watch_id"]=item.date_id.to_numpy("int64")*1600+item.t.to_numpy("int64")
    assert item.watch_id.is_unique
    item["flat_utc"]=item.open_minute+item.flat.astype("int32")
    item["open_utc"]=item.open_minute
    item["expiry"]=np.minimum(item.utc+60,item.flat_utc)
    item["phase"]=mk_phase(item)
    item["slot"]=np.minimum(5,(6*item.t.astype("int32")//(item.flat+1))).astype("int8")
    assert (item.expiry>item.utc+1).all()
    prepare=[k for k in FULL if k not in set(BASE+SHARED+["slot","side_score","score_margin","spread_bps","spread_risk","width_bps"])]
    px=pd.read_parquet(ENTRY/"PREFIX_EURUSD_5.parquet",columns=[*ID,"side","decision_mid",*prepare])
    wanted=item.loc[item.side.ne(0),ID+["side"]]
    px=wanted.merge(px,on=ID+["side"],validate="one_to_one")
    item=item.merge(px,on=ID+["side"],how="left",validate="one_to_one")
    ctx=pd.read_parquet(CONTEXT/"EURUSD_5.parquet",columns=["date_id","utc_minute",*SHARED]).rename(columns={"utc_minute":"utc"})
    item=item.merge(ctx,on=["date_id","utc"],how="left",validate="one_to_one")
    minute=item.utc.to_numpy()-1
    ids=np.searchsorted(tape.clock,minute)
    real=(ids<len(tape.clock))&(tape.clock[np.minimum(ids,len(tape.clock)-1)]==minute)
    known=(item.side.ne(0)&item.price_ready).to_numpy()
    assert np.all(real[known])
    item["bid_micro"],item["ask_micro"]=np.nan,np.nan
    item.loc[real,["bid_micro","ask_micro"]]=tape.candles[ids[real]][:,[3,7]]
    item["ref_micro"]=(item.ask_micro+item.bid_micro)/2.
    np.testing.assert_allclose(item.ref_micro[known]/1e6,item.decision_mid[known],rtol=0,atol=1e-12)
    item=item.merge(days[["date_id","adr"]],on="date_id",validate="many_to_one")
    width=np.log1p(.20*item.adr*1e6/item.ref_micro)
    long=item.side.eq(1)
    item["entry_ref_signed"]=item.side*np.where(long,item.ask_micro,item.bid_micro)
    item["limit_signed"]=item.side*np.where(long,item.bid_micro,item.ask_micro)
    item["protect_up"]=item.entry_ref_signed*np.exp(item.side*width)
    item["protect_down"]=item.entry_ref_signed*np.exp(-item.side*width)
    item["spread_bps"]=1e4*(item.ask_micro-item.bid_micro)/item.ref_micro
    item["spread_risk"]=(item.ask_micro-item.bid_micro)/(item.protect_up-item.entry_ref_signed)
    item["width_bps"]=1e4*width
    item["candidate"]=(known & np.isfinite(width)&(width>0))
    item.loc[~item.candidate,["entry_ref_signed","limit_signed","protect_up","protect_down","spread_risk"]]=np.nan
    v=item[item.candidate]
    assert (v.protect_down<v.entry_ref_signed).all() and (v.entry_ref_signed<v.protect_up).all()
    base=list(dict.fromkeys(BASE+["entry_fit_end_year","price_ready","long_score","short_score","side_score","score_margin",*FULL]))
    sample=sample.merge(item[ID+["watch_id","phase","year"]],on=ID,validate="many_to_one")
    return item[base],sample,days,tape.safe
