"""Construct live two-visit episodes and separate paid label releases."""
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit
from threadpoolctl import threadpool_limits

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
LIMIT = threadpool_limits(limits=1)
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LANE = PARENT.parent
WAVE = LANE/"market_math_wave1_20261129"
WEEKLY = PARENT/"05_weekly"
LEVELS = PARENT/"09_levels"
CONTEXT = PARENT/"shared_context"
REGISTRY = LANE/"market_math_research_agenda_shopster_20261129"/"EXPeriments_01_20.csv"
sys.path.insert(0,str(WAVE))
sys.path.insert(0,str(PARENT))
import common as wave
import project_features as project
from paths import settle_day

DESIGN = "4e4a12d9ff50ebc6ab7e28bd96be8b57b65124fc38987563686fc9c02cb6ee31"
WAVE_SHA = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
WEEKLY_SHA = "bee41d761cec6c99ecd8e101ba60d2f48c71439fb409ff33568ef14cff044ec7"
LEVEL_SHA = "f1eb00e7e55c4b158b90505c72ae3ffdacf452f1dc32471da13d0a02c3d8cb6e"
CONTEXT_SHA = "b7b13ae2b2b3107bafd20747fe34581cea30d4c2c41451600e997f9ae24e89aa"
REGISTRY_SHA = "15fc6d2cf2008058ecce6e450f20ed865b99eb88ab86f7e19dbb0a3e9945adad"
MARKETS = ("EURUSD","GBPUSD","USA500","USTech")
FRAMES = (5,15)
MODES = ("interior","strict","overshoot")
FAMILIES = ("day_high","day_low","week_high","week_low")
ROW = ("k1","k2","release_k","last_zone_k","segment_k","pre1","pre2","post1","post2",
       "p1","p2","m1","m2","rv1","rv2","span1","span2","body1","body2","wick1","wick2",
       "warm_run","second_run","macd_now","vol_activity1","vol_activity2","vol_balance1","vol_balance2")
COUNTS = ("incoming","cold_window_contacts","reset_gap","reset_through","nonoverlap_blocks","unrearmed",
          "short_reset_wait","second_completed")
OSC = ("macd","macd_change","rads_level","rads_gap","rads_slope")
SHARED = ("adx14","adx14_change","path_efficiency_20","path_location_20_20","effective_bars_20",
          "log_volatility_10_63","volatility_20")
PRICE = [
    "direction","week_level","time1","time2","minutes_left","pre1","pre2","post1","post2",
    "p1","p2","price_delta","rv1","rv2","span1","span2","body1","body2","wick1","wick2",
    "minute_gap","rearm_minutes","last_zone_minutes","level_known_age","spread_bps","adr_bps",
    "warm","warm_run","post_gap","vol_activity1","vol_activity2","vol_balance1","vol_balance2","vol_log_change",
    *SHARED,
]
LATEST = ["m2","macd_now"]+[f"project_{n}" for n in OSC]
ADDS = {
    "price": [],
    "latest": LATEST,
    "paired": LATEST+["m1","mom_delta"],
    "directflag": LATEST+["flag"],
    "flag": LATEST+["m1","mom_delta","flag"],
    "swap": LATEST+["donor_m1","donor_delta","donor_flag"],
}
KEY = ["market","eid"]
ENDPOINTS = ["eqmask","entry_status","entry","exit","net","stress","reason"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def pin(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Source changed: {path}")
    return path


def seal(name, paths, **extra):
    data = {"files":{str(k):digest(ROOT/k) for k in paths},**extra,"utc":utc()}
    with (ROOT/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def verify(name):
    obj = read(ROOT/name)
    for path, sha in obj["files"].items():
        pin(ROOT/path,sha)
    return obj


def load(path, **kwargs):
    return pd.read_parquet(path,use_threads=False,**kwargs)


def write(name, rows):
    path = ROOT/name
    if path.exists():
        raise FileExistsError(path)
    tmp = ROOT/(name+".partial")
    if name.endswith(".csv"):
        rows.to_csv(tmp,index=False)
    else:
        rows.to_parquet(tmp,compression="zstd",index=False)
    tmp.rename(path)


def register():
    a = [pin(ROOT/"PROTOCOL.md",DESIGN), ROOT/"repeat_data.py", pin(WAVE/"DELIVERY.json",WAVE_SHA),
         pin(WEEKLY/"DELIVERY.json",WEEKLY_SHA), pin(LEVELS/"DELIVERY.json",LEVEL_SHA),
         pin(CONTEXT/"DELIVERY.json",CONTEXT_SHA),pin(REGISTRY,REGISTRY_SHA),
         PARENT/"project_features.py",PARENT/"FINAL_BATCH_INPUTS.md",PARENT/"BRIEF.md"]
    a.append(pin(WEEKLY/"DAYS.parquet",read(WEEKLY/"DELIVERY.json")["files"]["DAYS.parquet"]))
    for leaf in ("common.py","paths.py","rulers.py","REVIEWED_20.csv"):
        a.append(wave.bound(WAVE,leaf))
    project.manifest()
    seal("REGISTRATION.json",[p.name if p.parent == ROOT else p for p in a], reserve="2022-01-01",
         forward_labels_constructed=0, price=PRICE, momentum_additions=ADDS)


@lru_cache(maxsize=1)
def days_source():
    return load(pin(WEEKLY/"DAYS.parquet",read(WEEKLY/"DELIVERY.json")["files"]["DAYS.parquet"]))


def level_calendar(view):
    f = days_source()
    z = f[f.series.eq(view)].copy().reset_index(drop=True)
    assert not z.empty
    z["date_id"] = pd.to_datetime(z.session).to_numpy("datetime64[D]").astype("int64")
    z["year"] = z.session.str[:4].astype(int)
    z["week_id"] = pd.to_datetime(z.week).to_numpy("datetime64[D]").astype("int64")
    z["prev_hi"],z["prev_lo"] = z.grade_hi.shift(),z.grade_lo.shift()
    z["prev_known"] = z.close_minute.shift().where(z.prev_hi.notna() & z.prev_lo.notna())
    w = z.groupby("week_id").agg(
        hi=("grade_hi","max"),lo=("grade_lo","min"),valid=("gradeable_day","all"),known=("close_minute","max"))
    w.loc[w.index < int(np.datetime64("2013-01-01").astype(int)),"valid"] = False
    for col in ("hi","lo","known"):
        z["week_"+col] = (z.week_id-7).map(w[col].where(w.valid))
    z = z[z.admitted & z.inside].copy()
    assert ((z.prev_known<=z.open_minute)|z.prev_known.isna()).all()
    assert ((z.week_known<=z.open_minute)|z.week_known.isna()).all()
    return z


@njit
def seeded(bars):
    z = np.full(len(bars),np.nan)
    age = np.zeros(len(bars),np.int64)
    n = 0
    a = b = c = e = 0.
    for k in range(len(bars)):
        q = bars[k,3]
        if not np.isfinite(q):
            n = 0
            continue
        if n == 0:
            a = b = c = e = q
        else:
            a += 2/13*(q-a)
            b += 2/13*(a-b)
            c += 2/25*(q-c)
            e += 2/25*(c-e)
        n += 1
        z[k] = (2*a-b)-(2*c-e)
        age[k] = n
    return z, age


@njit
def one_visit(bars, z, age, volume, f, adr, level, direction, mode, pre, n):
    out = np.full(len(ROW),np.nan)
    flags = np.zeros(len(COUNTS),np.int64)
    first = release = last_zone = -1
    segment = 0
    upper = .10 if mode == 2 else 0.
    break_at = .10 if mode == 2 else .04
    rearm_depth = -.04 if mode == 0 else -.08
    for k in range(n):
        q = k+pre
        close = bars[q,3]
        if not np.isfinite(close):
            flags[2] += first >= 0
            first = release = last_zone = -1
            segment = k+1
            continue
        where = direction*(close-level)/adr
        if where > break_at:
            flags[3] += first >= 0
            first = release = last_zone = -1
            continue
        prev = direction*(bars[q-1,3]-level)/adr
        enter = (k>segment and prev<-.04 and -.04<=where<=upper)
        if enter:
            flags[0] += 1
            if k-segment<3:
                flags[1] += 1
            elif first<0:
                first = k
                release = -1
            elif k-first<=3:
                flags[4] += 1
            elif release<0 or (mode>0 and release>=k-3):
                flags[5] += 1
            elif (k-last_zone)*f<30:
                flags[6] += 1
            else:
                flags[7] = 1
                i = first+pre
                out[:5] = (float(first),float(k),float(release),float(last_zone),float(segment))
                b = bars[:,3]
                out[5:13] = (
                    direction*(level-b[i-1])/adr, direction*(level-b[q-1])/adr,
                    direction*(b[i]-level)/adr, direction*(b[q]-level)/adr,
                    direction*(b[i]-b[i-3])/adr, direction*(b[q]-b[q-3])/adr,
                    direction*(z[i]-z[i-3])/adr, direction*(z[q]-z[q-3])/adr,
                )
                out[13:23] = (
                    np.sqrt(np.sum((b[i-2:i+1]-b[i-3:i])**2))/adr,
                    np.sqrt(np.sum((b[q-2:q+1]-b[q-3:q])**2))/adr,
                    (np.max(bars[i-2:i+1,1])-np.min(bars[i-2:i+1,2]))/adr,
                    (np.max(bars[q-2:q+1,1])-np.min(bars[q-2:q+1,2]))/adr,
                    direction*(b[i]-bars[i,0])/adr,direction*(b[q]-bars[q,0])/adr,
                    direction*(bars[i,1 if direction==1 else 2]-level)/adr,
                    direction*(bars[q,1 if direction==1 else 2]-level)/adr,
                    float(age[i-3]),float(age[q-3]),
                )
                out[23] = direction*z[q]/adr
                for j, pos in enumerate((i,q)):
                    vb = np.sum(volume[pos-2:pos+1,0])
                    va = np.sum(volume[pos-2:pos+1,1])
                    if vb+va > 0:
                        out[24+j] = np.log(vb+va)
                        out[26+j] = direction*(vb-va)/(vb+va)
                return out,flags
        if first>=0:
            if where >= -.04:
                last_zone = k
            released = where<rearm_depth if mode==0 else where<=rearm_depth
            if release<0 and k>first and released:
                release = k
    return out,flags


def raw_data(tape, opening, ending, with_volume=False):
    t = np.arange(opening,ending,dtype="int64")*60_000
    pos = tape.index.get_indexer(t)
    j = pos.clip(min=0)
    valid = (pos>=0) & tape.valid[j]
    if tape.market not in wave.source.FX:
        valid &= tape.x["ask_open"][j]>tape.x["bid_open"][j]
    keys = [f"{side}_{k}" for side in ("bid","ask") for k in ("open","high","low","close")]
    rows = np.column_stack([tape.x[key][j] for key in keys])
    rows[~valid] = np.nan
    vols = np.full((len(rows),2),np.nan)
    if with_volume and "bid_volume" in tape.x:
        vols[valid,0] = tape.x["bid_volume"][j[valid]]
        vols[valid,1] = tape.x["ask_volume"][j[valid]]
    return rows,vols


def batch_day(tape, day, m, view, f):
    npre = 96
    a,v = raw_data(tape,day.open_minute-npre*f,day.close_minute,True)
    bars = wave.source.native(a,f)
    n = (day.close_minute-day.open_minute-3)//f
    volume = v[:len(bars)*f].reshape(len(bars),f,2).sum(axis=1)
    z,age = seeded(bars)
    adr = day.adr14
    laws = (day.prev_hi,day.prev_lo,day.week_hi,day.week_lo)
    times = (day.prev_known,day.prev_known,day.week_known,day.week_known)
    evidence = []
    metadata = []
    for family in range(4):
        price, avail = laws[family], times[family]
        sd = 1 if family%2==0 else -1
        for mode, definition in enumerate(MODES):
            for shift in (0,-1,1):
                has_scale = np.isfinite(adr) and adr>0
                eligible = has_scale and np.isfinite(price) and np.isfinite(avail) and avail<=day.open_minute
                coords = dict(market=m,view=view,frame=f,date_id=day.date_id,year=day.year,week_id=day.week_id,
                              family=family,mode=definition,shift=shift,direction=sd)
                row = dict(**coords,scale=has_scale,known_level=np.isfinite(price),eligible=eligible,
                           **{k:0 for k in COUNTS})
                if eligible:
                    level = price+shift*.025*adr
                    r,count = one_visit(bars,z,age,volume,f,adr,level,sd,mode,npre,n)
                    row.update(zip(COUNTS,count,strict=True))
                    if np.isfinite(r[0]):
                        u = dict(zip(ROW,r,strict=True))
                        t1,t2 = int((u["k1"]+1)*f),int((u["k2"]+1)*f)
                        mid = (a[npre*f+t2-1,3]+a[npre*f+t2-1,7])/2
                        through = u["post1"]>0 or u["post2"]>0
                        wick = u["wick1"]>.04 or u["wick2"]>.04
                        keep = mode != 2 or through or wick
                        row["scoped_pair"] = bool(keep)
                        if keep:
                            evidence.append(dict(**coords,**u,adr14=adr,level=level,base_level=price,known_at=int(avail),
                                open_minute=day.open_minute,close_minute=day.close_minute,
                                t1=t1,t2=t2,first_minute=day.open_minute+t1,decision_minute=day.open_minute+t2,
                                mature_minute=min(day.open_minute+t2+60,day.close_minute-1)+1,
                                through_close=through,penetration_wick=wick,warm=u["warm_run"]>=72,
                                warm_session=u["k1"]-3-u["segment_k"]+1>=72,post_gap=u["segment_k"]>0,
                                spread_bps=1e4*(a[npre*f+t2-1,7]-a[npre*f+t2-1,3])/mid,adr_bps=1e4*adr/mid,
                                week_level=int(family>=2),time1=t1/(day.close_minute-day.open_minute),
                                time2=t2/(day.close_minute-day.open_minute),minutes_left=day.close_minute-day.open_minute-t2,
                                minute_gap=t2-t1,rearm_minutes=(u["k2"]-u["release_k"])*f,
                                last_zone_minutes=(u["k2"]-u["last_zone_k"])*f,level_known_age=day.open_minute+t2-avail,
                                price_delta=u["p2"]-u["p1"],mom_delta=u["m2"]-u["m1"],
                                flag=u["m2"]>0 and u["m2"]>u["m1"] and u["p2"]<u["p1"],
                                vol_log_change=u["vol_activity2"]-u["vol_activity1"]))
                metadata.append(dict(row,scoped_pair=row.get("scoped_pair",False)))
    return evidence,metadata


def add_context(f,m):
    parts = []
    for fr,g in f.groupby("frame",sort=False):
        x = g.reset_index(drop=True).copy()
        a, clock = project.lookup(m,fr,x.decision_minute.to_numpy("int64"),x.direction.to_numpy(),fields=OSC)
        a.columns = [f"project_{k}" for k in OSC]
        x = pd.concat((x,a),axis=1)
        x["project_match"] = clock
        name = f"{m}_{fr}.parquet"
        path = pin(CONTEXT/name,read(CONTEXT/"DELIVERY.json")["files"][name])
        additional = load(path,columns=["utc_minute","date_id",*SHARED])
        x = x.merge(additional,left_on=["decision_minute","date_id"],right_on=["utc_minute","date_id"],
                    how="left",validate="many_to_one")
        x["context_match"] = x.utc_minute.notna()
        parts.append(x.drop(columns="utc_minute"))
    return pd.concat(parts,ignore_index=True)


def make(m):
    verify("REGISTRATION.json")
    tape = wave.source.Tape(m)
    assert tape.receipt["latest_decoded_normalized_minute"] < "2022-01-01"
    views = (m,"GBPUSD_bid") if m=="GBPUSD" else (m,)
    out,counts = [],[]
    for view in views:
        for day in level_calendar(view).itertuples(index=False):
            for fr in FRAMES:
                x,r = batch_day(tape,day,m,view,fr)
                out.extend(x)
                counts.extend(r)
    f = add_context(pd.DataFrame(out),m).sort_values(
        ["view","frame","mode","date_id","t2","family","shift"]).reset_index(drop=True)
    f["eid"] = np.arange(len(f))
    c = pd.DataFrame(counts)
    summary = c.groupby(["market","view","frame","mode","year","family","shift"],as_index=False).agg(
        sessions=("date_id","nunique"), **{k:(k,"sum") for k in ("scale","known_level","eligible","scoped_pair",*COUNTS)})
    assert (f.t2-f.t1>3*f.frame).all() and (f.last_zone_minutes>=30).all()
    for name, obj in ((f"EPISODES_{m}.parquet",f),(f"SEARCH_{m}.csv",summary)):
        write(name,obj)
    seal(f"FEATURES_{m}.json",[f"EPISODES_{m}.parquet",f"SEARCH_{m}.csv"],tape=tape.receipt,
         real_pairs=int(f["shift"].eq(0).sum()),all_pairs=len(f),forward_outcomes=0)
    print(m, len(f), "real",int(f["shift"].eq(0).sum()),flush=True)


def marked(m, phase):
    verify(f"FEATURES_{m}.json")
    if phase=="forward":
        verify("FORECAST_LOCK.json")
    f = load(ROOT/f"EPISODES_{m}.parquet")
    f = f[f["shift"].eq(0) & (f.year.ge(2018) if phase=="forward" else f.year.le(2017))]
    tape = wave.source.Tape(m)
    inc,_,rate,fee = wave.source.numbers(m)
    stress = inc if m in wave.source.FX else .125
    out = []
    dcols = [0,4,6,7,8,9,12]
    for (view,fr,date_id),g in f.groupby(["view","frame","date_id"],sort=False):
        d = g.iloc[0]
        q,ex = wave.source.market_day(tape,int(d.open_minute),int(d.close_minute))
        ars = settle_day(q,ex,wave.source.native(q,fr),fr,d.adr14,inc,rate,fee,stress)
        index = 2*(g.t2.to_numpy()//fr-1)+(g.direction.to_numpy()==1)
        y = pd.DataFrame(ars[index[:,None],dcols],columns=ENDPOINTS)
        y["eid"] = g.eid.to_numpy()
        y["market"] = m
        out.append(y)
    if out:
        obj = pd.concat(out,ignore_index=True)
    else:
        obj = pd.DataFrame(columns=KEY+ENDPOINTS)
    assert not obj.duplicated(KEY).any() and len(obj)==len(f)
    name = f"MARKS_{phase}_{m}.parquet"
    write(name,obj)
    seal(f"MARKS_{phase}_{m}.json",[name],tape=tape.receipt,rows=len(obj),window=phase)
    print(m,phase,"marks",len(obj),flush=True)


if __name__=="__main__":
    match sys.argv[1:]:
        case ["register"]:
            register()
        case ["features",m] if m in MARKETS:
            make(m)
        case ["mark",m,phase] if m in MARKETS and phase in ("prior","forward"):
            marked(m,phase)
        case _:
            raise ValueError("Use register, features MARKET or mark MARKET prior|forward")
