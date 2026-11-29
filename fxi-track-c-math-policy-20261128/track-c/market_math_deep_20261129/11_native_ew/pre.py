"""Construct settled-clock input prefixes without opening path labels."""

import json
import os
import sys
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
WAVE=ROOT.parents[1]/"market_math_wave1_20261129"
ENGINE=PARENT/"shared_ew_source"
PROTO="ebf7c0fb30ac3067b96f85ad083b285bf892512d539f30d2ff3a035005a06680"
sys.dont_write_bytecode=True
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"
sys.path.insert(0,str(WAVE))
sys.path.insert(0,str(PARENT))

import common as wave
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import project_features
import rulers
from threadpoolctl import threadpool_limits

LIMITS=threadpool_limits(limits=1)
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
MARKETS=("EURUSD","USTech")
FRAMES=(5,15)
FIT_CUT=int(np.datetime64("2016-12-19","D").astype(int))
GATE_CUT=int(np.datetime64("2017-12-18","D").astype(int))
STUDY_CUT=int(np.datetime64("2021-12-20","D").astype(int))


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")


def read_json(name):
    return json.loads((ROOT/name).read_bytes())


def write_json(name,obj):
    with (ROOT/name).open("xb") as f:
        f.write((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())


def seal(name,files,**metadata):
    write_json(name,{"files":{str(p):digest(ROOT/p) for p in files},**metadata,
                     "utc":datetime.now(timezone.utc).isoformat()})


def verify(name):
    obj=read_json(name)
    for f,expected in obj["files"].items():
        assert digest(ROOT/f)==expected,(name,f)
    return obj


def write_frame(name,f):
    if name.endswith(".csv"):
        f.to_csv(ROOT/name,mode="x",index=False)
    else:
        with (ROOT/name).open("xb") as handle:
            pq.write_table(pa.Table.from_pandas(f,preserve_index=False),handle,compression="zstd")


def read_frame(name,**kwargs):
    return pd.read_parquet(ROOT/name,use_threads=False,**kwargs)


def rank(*parts):
    value="|".join(map(str,("EW-11-291129",*parts)))
    return int.from_bytes(sha256(value.encode()).digest()[:8],"big")


def periods(df):
    return np.select([df.date_id.lt(FIT_CUT),(df.year==2017)&df.date_id.lt(GATE_CUT),df.year.ge(2018)],
                     ["fit","gate","forward"],default="purged")


def schedule(market):
    s=rulers.build(market).query("admitted").copy()
    s["phase"]=periods(s)
    s=s[s.phase.ne("purged")]
    s["month"]=s.session.str[:7]
    assert s.date_id.max()<=STUDY_CUT
    return s


def pick(s,f,market):
    for month,days in s.groupby("month",sort=True):
        before=[d for d in days.itertuples(index=False) if d.flatten_minute-d.open_minute-30>=f]
        sorted_days=sorted(before,key=lambda d:rank("date",market,f,month,d.session))
        if not sorted_days:
            continue
        for j,day in enumerate(sorted_days[:3]):
            ns=np.arange(f,day.flatten_minute-day.open_minute-30+1,f,dtype=np.int64)
            if f==5:
                ns=ns[(day.open_minute+ns)%15!=0]
            if not len(ns):
                continue
            bucket=np.array_split(ns,3)[j]
            bucket=bucket if len(bucket) else ns
            t=int(bucket[rank("clock",market,f,day.session)%len(bucket)])
            extended=j==0 and int(month[-2:]) in (1,5,9)
            yield day,t,extended


def raw_prefix(tape,utc,width,bars):
    before=np.arange(utc-width*bars,utc,dtype=np.int64)*60000
    ind=tape.index.get_indexer(before)
    if (ind<0).any() or not tape.valid[ind].all():
        return None
    if tape.market=="USTech" and not (tape.x["ask_open"][ind]>tape.x["bid_open"][ind]).all():
        return None
    return before,ind


def read_bar(tape,utc,width,bars):
    source=raw_prefix(tape,utc,width,bars)
    if source is None:
        return None,None
    before,ind=source
    fields=[f"bid_{n}" for n in ("open","high","low","close")]
    o,h,l,c=[tape.x[key][ind].reshape(bars,width) for key in fields]
    values=np.column_stack((o[:,0],h.max(axis=1),l.min(axis=1),c[:,-1]))
    closes=before[width-1::width]//60000+1
    assert closes[-1]==utc and (np.diff(closes)==width).all()
    precision=5 if tape.market=="EURUSD" else 3
    rows=[[pd.Timestamp(int(end)*60,unit="s",tz="UTC").isoformat(),
           *(f"{val:.{precision}f}" for val in price)] for end,price in zip(closes,values,strict=True)]
    np.testing.assert_allclose(values,np.array([row[1:] for row in rows],float),rtol=0,atol=2e-10)
    return rows,ind


def features(rows,tape,ind,day,t,frame):
    bars=np.asarray([p[1:] for p in rows],dtype=float)
    o,h,l,c=bars.T
    _,pad,rate,fee=wave.source.numbers(tape.market)
    bid=tape.x["bid_close"][ind[-1]]
    ask=tape.x["ask_close"][ind[-1]]
    mid=.5*(bid+ask)
    spread=ask-bid if tape.market=="EURUSD" else 2*pad
    total_bp=1e4*(spread/mid+2*rate+2*fee/mid)
    width_src=day.adr if np.isfinite(day.adr) and day.adr>0 else np.nan
    band=h.max()-l.min()
    half=.20*width_src if np.isfinite(width_src) else .5*band
    ret=1e4*np.diff(np.log(c))
    v={f"return_{k}": float(1e4*np.log(c[-1]/c[-1-k])) for k in (1,3,12)}
    assert np.isfinite(mid) and mid>0 and half>=0
    return {**v,"mid":float(mid),"bid_close":float(bid),"adr_supported":bool(np.isfinite(width_src)),
            "width_bps":float(1e4*np.log1p(half/mid)), "cost_bps":float(total_bp),
            "spread_bps":float(1e4*spread/mid),"sigma":float(np.sqrt(np.mean(ret**2))),
            "range_bps":float(1e4*band/mid),
            "location":float(2*(c[-1]-l.min())/band-1) if band else 0.,
            "body":float(1e4*np.log(c[-1]/o[-1])),
            "efficiency":float((np.sum(ret))/np.abs(ret).sum()) if np.abs(ret).sum() else 0.,
            "clock_fraction":t/(day.close_minute-day.open_minute),"left":day.flatten_minute-day.open_minute-t}


def get_indicators(market,frame,t,side):
    raw,match=project_features.lookup(market,frame,np.asarray(t,dtype=np.int64),side,project_features.MOMENTUM)
    return raw,match


def build():
    assert digest(ROOT/"PROTOCOL.md")==PROTO
    src=read_json("../EW_NATIVE_SOURCE.json")
    assert src["git_rev"]=="f8013913a5e61c3895dd79706a03f0c01aa1365d" and len(src["files"])==53
    for name,expected in src["files"].items():
        assert digest(ENGINE/name)==expected,name
    receipt={}
    registered=[]
    n_work=0
    with (ROOT/"PREFIXES.jsonl").open("xb") as dest:
        for market in MARKETS:
            days=schedule(market)
            tape=wave.source.Tape(market)
            for f in FRAMES:
                for day,t,longer in pick(days,f,market):
                    at=day.open_minute+t
                    code=f"{market}_{f}_{day.date_id}_{t}"
                    main,idx=read_bar(tape,at,f,24)
                    longer_rows,_=read_bar(tape,at,f,36) if longer else (None,None)
                    rec={"key":code,"market":market,"frame":f,"phase":day.phase,"session":day.session,
                         "date_id":day.date_id,"year":day.year,"t":t,"decision":at,"open":day.open_minute,
                         "close":day.close_minute,"last_admitted":day.flatten_minute, "prefix_ready":main is not None,
                         "longer_attempted":longer,"longer_ready":bool(longer and longer_rows is not None)}
                    if main is not None:
                        rec.update(features(main,tape,idx,day,t,f))
                    registered.append(rec)
                    for kind,bars in (("primary",main),("left36",longer_rows)):
                        if bars is None:
                            continue
                        data={"key":code,"kind":kind,"phase":day.phase,"bars":bars,
                              "input_sha256":sha256(canonical(bars)).hexdigest()}
                        dest.write(canonical(data)+b"\n")
                        n_work+=1
            receipt[market]=tape.receipt
    roster=pd.DataFrame(registered)
    assert not roster.duplicated(["market","frame","decision"]).any()
    assert not roster.duplicated(["market","decision"]).any()
    write_frame("ROSTER.parquet",roster)
    write_json("TAPE_SOURCE.json",receipt)
    seal("INPUT_LOCK.json",["PROTOCOL.md","pre.py","worker.py","native.py","ROSTER.parquet","PREFIXES.jsonl",
                             "TAPE_SOURCE.json","../EW_NATIVE_SOURCE.json","../EW_SOURCE_USE.md","../EW_ENGINE_COST.json",
                             "../project_features.py","../../market_math_wave1_20261129/DELIVERY.json"],
         primary_clock_requests=len(roster),prefix_jobs=n_work, targets_joined=0,reserve="2022-01-01")
    print(f"Locked {len(roster)} eligible clocks and {n_work} executable engine jobs",flush=True)


if __name__=="__main__":
    build()
