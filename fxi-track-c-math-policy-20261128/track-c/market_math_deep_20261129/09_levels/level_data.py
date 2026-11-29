"""Causal level releases, pre-contact watches, and the inherited sided bracket."""
from pathlib import Path
from functools import lru_cache
import os
import sys

sys.dont_write_bytecode = True
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
ROOT = Path(__file__).resolve().parent
DEEP = ROOT.parent
WAVE = DEEP.parent / "market_math_wave1_20261129"
sys.path.insert(0,str(WAVE))
sys.path.insert(0,str(DEEP))
import common as c
import paths as quote_path
import rulers as rulers
import project_features as project
import numpy as np
import pandas as pd
from numba import njit

WAVE_SHA="586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
CONTEXT_SHA="b7b13ae2b2b3107bafd20747fe34581cea30d4c2c41451600e997f9ae24e89aa"
CONTEXT=DEEP/"shared_context"
KEY=["date_id","t"]
FAMILIES=["day_high","day_low","week_high","week_low","open","round"]
STAGES=["first","rearmed","not_rearmed","prior_path_unknown"]
TOUCHES=["no_touch","zone_only","level_reached","range_overshoot","opening_gap_overshoot","order_unknown"]
PRICE_RAW=["ret15","ret30","ret60","rv15","rv30","rv60","span60","body","wick_asymmetry","spread","session_return","native_range"]
PRICE=["side","session_fraction","minutes_remaining","weekday","clock_sin","clock_cos","adr_bps",*PRICE_RAW]
ARCHIVE=["return_1_bps","return_3_bps","return_12_bps","tr20_bps","range12_tr20",
         "range12_adverse_edge","range12_favorable_edge",*project.MOMENTUM,"macd_slope","rads_slope"]
SHARED=["adx14","adx14_change","path_location_20_20","path_efficiency_20","effective_bars_20","log_volatility_10_63"]
GEOMETRY=["pre_dist","post_dist","zone_width","speed_toward","prior_age","known_age","stage","contact",
          "when_known_in_bar","contact_distance","visit_intensity"]
DUMMIES=["is_"+name for name in FAMILIES]
WC=["t","family","variant","side","line","known_at","pre_dist","post_dist","zone_width","speed_toward",
    "prior_age","stage","contact","contact_delay","actual_level_delay","contact_distance","visit_intensity"]
YC=["eqmask","entry_status","exit_i","entry","exit","net","stress","reason"]


def pin(path,sha):
    assert c.digest(path)==sha,path
    return path


@lru_cache(maxsize=1)
def context_receipt():
    return c.load(pin(CONTEXT/"DELIVERY.json",CONTEXT_SHA))


@lru_cache(maxsize=1)
def sources():
    old=c.load(pin(c.OLD/"DELIVERY.json",c.BASE_SHA))["files"]
    wave=c.load(pin(WAVE/"DELIVERY.json",WAVE_SHA))["files"]
    tape=c.LANE/"multi_market_ew"
    tmeta=c.load(pin(tape/"DELIVERY.json","84b41a18f46e287835114b9ebeead56ded0c321f136cf8c8bd224625f6bbac3b"))["files_sha256"]
    receipt=context_receipt()
    files=[DEEP/"BRIEF.md", DEEP/"project_features.py",DEEP/"SOURCE_MAP.md",WAVE/"DELIVERY.json",
           c.OLD/"DELIVERY.json",tape/"DELIVERY.json",CONTEXT/"DELIVERY.json",
           c.LANE/"market_math_research_agenda_shopster_20261129"/"EXPERIMENTS_01_20.csv",
           pin(project.ARCHIVE/"DELIVERY.json",project.ARCHIVE_PIN)]
    files += [pin(WAVE/name,wave[name]) for name in ("common.py","paths.py","rulers.py","PROTOCOL.md","REVIEWED_20.csv")]
    files += [pin(c.OLD/name,old[name]) for name in ("SOURCES.json","leg_sources.py","leg_models.py",
                  *[f"SESSIONS_{m}.parquet" for m in c.source.MARKETS])]
    files += [pin(tape/name,tmeta[name]) for name in ("SOURCES.json","bind_inputs.py","panel_market.py")]
    files += [pin(CONTEXT/key,h) for key,h in receipt["files"].items() if "_1.parquet" not in key]
    return {"sources":{str(p):c.digest(p) for p in files},"reserve_begins":"2022-01-01","common_price":PRICE,
            "project_exact_close":ARCHIVE,"context_exact_close":SHARED,"continuous_level":GEOMETRY}


def put(name,obj):
    c.save(ROOT/name,obj)


def save(name,obj):
    (c.save_csv if name.endswith(".csv") else c.save_frame)(ROOT/name,obj)


def load(name,columns=None):
    return pd.read_parquet(ROOT/name,columns=columns)


def seal(name,keys,**extra):
    obj={"files":{key:c.digest(ROOT/key) for key in keys},**extra}
    path=ROOT/name
    if path.exists():
        old=c.load(path)
        old.pop("utc")
        assert old==obj,name
    else:
        put(name,{**obj,"utc":c.utc()})


def verify(name):
    obj=c.load(ROOT/name)
    for key,sha in obj["files"].items(): pin(ROOT/key,sha)
    return obj


@lru_cache(maxsize=4)
def level_calendar(market):
    original=c.days(market)
    d=original[~original.calendar_status.isin(["documented_closed","exchange_cash_closed"])].copy()
    r=rulers.build(market)[["date_id","high","low"]]
    d=d.merge(r,on="date_id",how="left",validate="one_to_one").sort_values("date_id").reset_index(drop=True)
    d[["high","low"]]=d[["high","low"]].where(d.admitted)
    date=pd.to_datetime(d.date_id,unit="D")
    d["week"]=d.date_id-date.dt.weekday
    d["prev_hi"],d["prev_lo"]=d.high.shift(),d.low.shift()
    d["prev_available"],d["prev_session"]=d.close_minute.shift(),d.session.shift()
    d["known"]=d.admitted&d.high.notna()&d.low.notna()
    byweek=d.groupby("week").agg(high=("high","max"),low=("low","min"),known=("known","all"),mature=("close_minute","max"))
    byweek.loc[byweek.index<int(np.datetime64(c.FLOOR_DATE,"D").astype(int)),"known"]=False
    for col in ("high","low","mature"):
        d[f"week_{col}"]=(d.week-7).map(byweek[col].where(byweek.known))
    assert (d.prev_available.dropna().to_numpy()<=d.open_minute.iloc[1:].to_numpy()).all()
    valid=d[d.week_mature.notna()]
    assert (valid.week_mature<=valid.open_minute).all()
    return d


@njit
def path_before(q,first,end,line,side,z):
    """Most recent observed exposure followed by independent clear distance."""
    moved_away=False
    for j in range(end-1,first-1,-1):
        if not np.isfinite(q[j,0]):
            return 3,np.nan
        extreme=q[j,1] if side==1 else q[j,2]
        if side*(extreme-line) >= -z:
            age=end-j-1
            return (1 if moved_away and age>=30 else 2),float(age)
        if side*(line-q[j,3])>=2*z:
            moved_away=True
    return 0,np.nan


@njit
def watch_bar(q,start,end,line,side,z):
    first, reach, possible, gap = -1,-1,False,False
    toward=-np.inf
    for j in range(start,end):
        if not np.isfinite(q[j,0]):
            possible=True
            continue
        extreme=q[j,1] if side==1 else q[j,2]
        dev=side*(extreme-line)
        toward=max(toward,dev)
        if first<0 and dev>=-z:
            first=j
            if j>0 and np.isfinite(q[j-1,3]):
                gap=side*(q[j,0]-line)>z and side*(q[j-1,3]-line)<-z
        if reach<0 and dev>=0:
            reach=j
    if possible:
        return 5,first,reach,toward
    if first<0:
        return 0,first,reach,toward
    category=4 if gap else (3 if toward>z else (2 if reach>=0 else 1))
    return category,first,reach,toward


@njit
def generate_watches(q,bars,frame,open_utc,adr,known_values,known_times,grid):
    n=(len(q)-3)//frame
    out=np.full((n*24,17),np.nan)
    k=0
    if not np.isfinite(adr) or adr<=0:
        return out[:0]
    z=.04*adr
    for i in range(1,n):
        end=(i+1)*frame
        start=end-frame
        if not np.isfinite(bars[i-1,0]):
            continue
        precursor=q[start-1,3]
        for family in range(6):
            for side in (-1,1):
                if (family==0 or family==2) and side==-1:
                    continue
                if (family==1 or family==3) and side==1:
                    continue
                for variant in (0,-1,1):
                    if family==5:
                        shift=.25*variant*grid
                        step_pos=(precursor-shift)/grid
                        count=np.floor(step_pos)+1 if side==1 else np.ceil(step_pos)-1
                        line,known=count*grid+shift, open_utc
                    else:
                        line=known_values[family]+variant*.06*adr
                        known=known_times[family]
                    if not np.isfinite(line) or not np.isfinite(known) or known>open_utc+start:
                        continue
                    dist=side*(line-precursor)
                    if dist<=z or dist>.30*adr:
                        continue
                    first=1 if family==4 else 0
                    stage,age=path_before(q,first,start,line,side,z)
                    contact,minute,reached,toward=watch_bar(q,start,end,line,side,z)
                    speed=np.nan
                    if start>=16 and np.isfinite(q[start-16:start,:]).all():
                        speed=side*(precursor-q[start-16,3])/adr
                    current=side*(line-q[end-1,3])/adr if np.isfinite(bars[i,0]) else np.nan
                    out[k,0:13]=np.array([end,family,variant,side,line,known,dist/adr,current,.04,speed,age,stage,contact])
                    out[k,13]=minute-start if minute>=0 else np.nan
                    out[k,14]=reached-start if reached>=0 else np.nan
                    out[k,15]=toward/adr if np.isfinite(toward) else np.nan
                    out[k,16]=(dist+max(0.,toward))/adr if np.isfinite(toward) else np.nan
                    k+=1
    return out[:k]


@njit
def plain(q,bars,frame):
    n=(len(q)-3)//frame
    out=np.full((n,15),np.nan)
    mid=(q[:,3]+q[:,7])/2.
    for i in range(n):
        t=(i+1)*frame
        if not np.isfinite(bars[i,0]):
            continue
        now=mid[t-1]
        out[i,12]=now
        out[i,13]=q[t-1,3]
        out[i,14]=q[t-1,7]
        out[i,9]=1e4*(q[t-1,7]-q[t-1,3])/now
        out[i,10]=1e4*np.log(now/((q[0,0]+q[0,4])/2.))
        o,h,l,close=bars[i,0],bars[i,1],bars[i,2],bars[i,3]
        span=h-l
        out[i,11]=1e4*span/now
        if span>0:
            out[i,7]=(close-o)/span
            out[i,8]=((min(o,close)-l)-(h-max(o,close)))/span
        for k,length in enumerate((15,30,60)):
            if t<=length:
                continue
            x=mid[t-length-1:t]
            if not np.isfinite(x).all():
                continue
            steps=1e4*np.diff(np.log(x))
            out[i,k]=1e4*np.log(x[-1]/x[0])
            out[i,3+k]=np.sqrt(np.dot(steps,steps))
            if length==60:
                out[i,6]=1e4*np.log(q[t-length:t,1].max()/q[t-length:t,2].min())
    return out


def line_bank(day,quotes):
    values=np.array([day.prev_hi,day.prev_lo,day.week_high,day.week_low,quotes[0,0]])
    times=np.array([day.prev_available,day.prev_available,day.week_mature,day.week_mature,day.open_minute+1])
    return values,times


def earlier_labels(day,q,ex,frame,market):
    inc,_,rate,fee=c.source.numbers(market)
    stress=inc if market in c.source.FX else .125
    bars=c.source.native(q,frame)
    raw=quote_path.settle_day(q,ex,bars,frame,day.adr,inc,rate,fee,stress)
    a=pd.DataFrame(raw,columns=quote_path.YCOL)[YC].copy()
    a["t"]=np.repeat(np.arange(1,len(a)//2+1,dtype=np.int16)*frame,2)
    a["date_id"]=np.int32(day.date_id)
    a["side"]=np.tile(np.array([1,-1],dtype=np.int8),len(a)//2)
    return a


def run_inputs(market,mark=False):
    dates=level_calendar(market).query("admitted")
    tape=c.source.Tape(market)
    assert tape.receipt["latest_decoded_normalized_minute"]<"2022-01-01"
    clocks={f:[] for f in c.FRAMES}; watches={f:[] for f in c.FRAMES}; labels={f:[] for f in c.FRAMES}
    audit={}
    grid=.005 if market in c.source.FX else 25.
    for day in dates.itertuples(index=False):
        if mark and day.year<2017:
            continue
        q,ex=c.source.market_day(tape,day.open_minute,day.close_minute)
        levels,known_times=line_bank(day,q)
        for frame in c.FRAMES:
            if mark or (day.date_id<c.cutoff(2016)):
                labels[frame].append(earlier_labels(day,q,ex,frame,market))
            if mark:
                continue
            n=(len(q)-3)//frame
            bars=c.source.native(q,frame)
            local=plain(q,bars,frame)
            tab=pd.DataFrame(local,columns=[*PRICE_RAW,"mid","bid_close","ask_close"])
            tab["date_id"],tab["year"]=np.int32(day.date_id),np.int16(day.year)
            tab["t"]=np.arange(1,n+1,dtype=np.int16)*frame
            tab["open_minute"],tab["utc"] = np.int32(day.open_minute),day.open_minute+tab.t.astype("int32")
            tab["flat"]=np.int16(len(q)-1)
            tab["session_fraction"]=tab.t/len(q)
            tab["minutes_remaining"]=tab.flat-tab.t
            tab["weekday"]=(day.date_id+3)%7
            angle=2*np.pi*(tab.utc%1440)/1440
            tab["clock_sin"],tab["clock_cos"]=np.sin(angle),np.cos(angle)
            tab["adr_bps"]=1e4*day.adr/tab.mid
            tab["priced_prefix"]=tab.mid.notna()&np.isfinite(day.adr)&(day.adr>0)
            clocks[frame].append(tab)
            raw=generate_watches(q,bars,frame,day.open_minute,day.adr,levels,known_times,grid)
            w=pd.DataFrame(raw,columns=WC)
            w["date_id"],w["year"]=np.int32(day.date_id),np.int16(day.year)
            w=w.astype({"t":"int16","family":"int8","variant":"int8","side":"int8","stage":"int8","contact":"int8","known_at":"int32"})
            watches[frame].append(w)
            if day.year==2018 and frame not in audit and len(w):
                real=w[(w.variant==0)&(w.stage<2)&w.contact.between(1,4)&w.post_dist.notna()]
                if len(real):
                    example=real.iloc[0]
                    cutoff=int(example.t)
                    masked=q.copy();masked[cutoff:]=np.nan
                    prep=generate_watches(masked,c.source.native(masked,frame),frame,day.open_minute,
                                         day.adr,levels,known_times,grid)
                    np.testing.assert_allclose(raw[raw[:,0]<=cutoff],prep[prep[:,0]<=cutoff],
                                               rtol=0,atol=0,equal_nan=True)
                    from_utc=day.open_minute+cutoff-frame
                    assert example.known_at<=from_utc
                    source_week=np.isfinite(day.week_mature) and day.week_mature<=from_utc
                    audit[frame]={"session":day.session,"t":cutoff,"watch_utc_minute":int(from_utc),
                                  "decision_utc_minute":int(day.open_minute+cutoff),"line":float(example.line),
                                  "actual_family":FAMILIES[int(example.family)],"known_at":int(example.known_at),
                                  "contact_utc_minute":int(from_utc+example.contact_delay),
                                  "past_session":str(day.prev_session),"prior_week_available":bool(source_week),
                                  "prefix_rebuild_equal":True}
    out=[]
    for frame in c.FRAMES:
        name=f"{market}_{frame}"
        which="OUTCOMES" if mark else "EARLIER"
        output=f"{which}_{name}.parquet"
        values=pd.concat(labels[frame],ignore_index=True)
        assert not values.duplicated(KEY+["side"]).any()
        save(output,values);out.append(output)
        if not mark:
            x=pd.concat(clocks[frame],ignore_index=True)
            watch=pd.concat(watches[frame],ignore_index=True)
            assert not x.duplicated(KEY).any() and not watch.duplicated(KEY+["family","variant","side"]).any()
            assert len(x[x.year.ge(2018)])>0
            x[PRICE[1:]]=x[PRICE[1:]].astype("float32")
            for kind,field in (("CLOCKS",x),("WATCHES",watch)):
                file=f"{kind}_{name}.parquet";save(file,field);out.append(file)
            print("watches",market,frame,len(watch),flush=True)
    info={"tape":tape.receipt,"prefix_traces":audit,"analysis_last":c.LAST}
    seal(f"{'MARKED' if mark else 'PREFIX'}_{market}.json",out,**info)


def exact_context(rows, market, frame):
    level=rows.copy()
    pkeys=level[["utc","side"]].drop_duplicates()
    use=pkeys.utc.ge(project.LOW)&pkeys.utc.lt(project.HIGH)
    new,mask=project.lookup(market,frame,pkeys.loc[use,"utc"].to_numpy(),pkeys.loc[use,"side"].to_numpy(),ARCHIVE)
    pkeys[ARCHIVE]=np.nan
    pkeys.loc[use,ARCHIVE]=new.to_numpy().astype(float)
    pkeys["archive_available"]=False
    pkeys.loc[use,"archive_available"]=mask
    level=level.merge(pkeys,on=["utc","side"],validate="many_to_one")
    f=f"{market}_{frame}.parquet"
    ctx=pd.read_parquet(pin(CONTEXT/f,context_receipt()["files"][f]),columns=["date_id","utc_minute",*SHARED])
    ctx=ctx.rename(columns={"utc_minute":"utc"})
    assert not ctx.duplicated(["date_id","utc"]).any()
    level=level.merge(ctx,on=["date_id","utc"],how="left",validate="many_to_one")
    return level
