"""Verified pre-reserve continuous futures trade bars for forecast transfer and gap diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import project_features as project

EV=project.ROOT.parents[2]
NQ=EV/"fast-trend-sweep-20261126"/"milestones"/"native-nq-zero-lag-replay-20261126"
ES=EV/"fxi-preorder-cost-and-native-signals-20261129"/"track-b"
ES_SEAL="2e27a2e4530610b174947c8f9e3a9cdc90594c125dbd98ad68eefcd9f219667c"
NQ_META="e2b492ebade83d884677c5c09d7c881fdeb001cda590ab59ab45488a99786fe8"
STOP=pd.Timestamp("2021-12-21",tz="UTC")
RESERVE=pd.Timestamp("2022-01-01",tz="UTC")

def bars(symbol):
    if symbol=="NQ":
        meta=project.load_json(project.pin(NQ/"SOURCE_NQ.json",NQ_META))
        data=project.pin(NQ/meta["filename"],meta["sha256"]);q=pq.ParquetFile(data);i=q.schema.names.index("ts")
        rr=[q.metadata.row_group(g).column(i).statistics for g in range(q.num_row_groups)]
        keep=[g for g,s in enumerate(rr) if s.min<STOP and s.max<RESERVE]
        f=q.read_row_groups(keep,columns=["ts","symbol","open","high","low","close","volume"]).to_pandas()
        assert f.symbol.eq("NQ").all() and f.ts.max()<RESERVE
        clock=pd.DatetimeIndex(f.pop("ts")).tz_convert("UTC");f=f.drop(columns="symbol")
        how=dict(source=meta["sha256"],clock="UTC minute opening",included_groups=keep,latest_group=str(max(rr[g].max for g in keep)))
    elif symbol in ("ES","MES"):
        delivery=project.load_json(project.pin(ES/"DELIVERY.json",ES_SEAL))
        receipt=ES/"01_ES_MES_INPUTS.json"
        manifest=delivery["artifact_sha256"]
        wanted=next(v for k,v in manifest.items() if Path(k).name==receipt.name)
        obj=project.load_json(project.pin(receipt,wanted))["files"]["es_second" if symbol=="ES" else "mes"]
        assert obj["status"]=="verified_pre2022_interval" and obj["last_raw_label"][:10]<"2022-01-01"
        f=pd.read_csv(project.pin(ES/obj["path"],obj["sha256"]));f.columns=f.columns.str.lower()
        local=pd.to_datetime(f.pop("date")+" "+f.pop("time"),format="%Y-%m-%d %H:%M:%S")
        clock=pd.DatetimeIndex(local).tz_localize("America/Chicago",ambiguous="raise",nonexistent="raise").tz_convert("UTC")-pd.Timedelta(minutes=1)
        assert clock.max()<RESERVE
        how=dict(source=obj["sha256"],clock="witnessed Chicago minute end, converted to UTC opening",last_published_label=obj["last_raw_label"])
    else:raise ValueError(symbol)
    if not clock.is_unique or not clock.is_monotonic_increasing:raise ValueError("Ambiguous native chart time")
    f=f.set_index(clock);f=f.loc[f.index<STOP].copy();cols=["open","high","low","close"]
    x=f[cols].to_numpy(dtype=float)
    mask=(f.volume>0)&np.isfinite(x).all(axis=1)&np.isclose(x*4,np.rint(x*4),rtol=0,atol=1e-6).all(axis=1)
    mask &= (f.low>0)&(f.high>=f[["open","close"]].max(axis=1))&(f.low<=f[["open","close"]].min(axis=1))
    f=f.loc[mask];f.index=pd.Index(f.index.as_unit("ns").asi8//60_000_000_000,name="utc_minute")
    how.update(rows=len(f),symbol=symbol,first_utc_minute=int(f.index[0]),last_utc_minute=int(f.index[-1]),basis="continuous root trade OHLCV; delivery contract and executable two-sided quote unavailable")
    return f,how

if __name__=="__main__":
    proof={}
    for s in ("NQ","ES","MES"):
        f,proof[s]=bars(s)
        del f
    proof["implementation_sha256"]=project.digest(Path(__file__))
    dest=project.ROOT/"NATIVE_SOURCE_AUDIT.json";b=(json.dumps(proof,indent=2,sort_keys=True)+"\n").encode()
    if dest.exists():assert dest.read_bytes()==b
    else:
        with dest.open("xb") as o:o.write(b)
    print([(s,proof[s]["rows"]) for s in ("NQ","ES","MES")])
