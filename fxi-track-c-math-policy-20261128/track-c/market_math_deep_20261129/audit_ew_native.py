"""Recreate raw OHLC and verify independently selected native engine output hashes."""
from pathlib import Path
from hashlib import sha256
import sys,json,subprocess,datetime
ROOT=Path(__file__).resolve().parent;PACK=ROOT/"11_native_ew"
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False,default=str).encode()
def native():
    sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/"shared_ew_source"/"candle_wave_engine_v2_20261118"))
    import linked_engine
    z=linked_engine.evaluate(json.load(sys.stdin))
    print(json.dumps(dict(sha256=sha256(canon(z)).hexdigest(),last=z["cutoff_time"],scenarios=sorted(z["scenario_catalog_counts"]))))
def check():
    sys.path.insert(0,str(ROOT.parent/"market_math_wave1_20261129"))
    import common as c
    import numpy as np
    import pandas as pd
    files=json.loads((ROOT/"EW_NATIVE_SOURCE.json").read_bytes())["files"]
    for k,h in files.items():assert c.digest(ROOT/"shared_ew_source"/k)==h
    inputs={r["key"]+"|"+r["kind"]:r for r in map(json.loads,(PACK/"PREFIXES.jsonl").read_text("utf-8").splitlines())}
    res={r["key"]+"|"+r["kind"]:r for r in map(json.loads,(PACK/"NATIVE_RESULTS.jsonl").read_text("utf-8").splitlines())}
    assert set(inputs)==set(res)
    jobs=[]
    for m in ("EURUSD","USTech"):
        for width in (5,15):
            keys=sorted(k for k in inputs if k.startswith(f"{m}_{width}_") and inputs[k]["phase"]=="forward" and inputs[k]["kind"]=="primary")
            for active in (False,True):
                part=[k for k in keys if bool(res[k]["state"]["active_c"])==active]
                if part:jobs.append((m,width,part[0]))
    out=[]
    for m in ("EURUSD","USTech"):
        tape=c.source.Tape(m)
        for market,width,key in jobs:
            if market!=m:continue
            r=inputs[key];y=res[key]
            assert sha256(canon(r["bars"])).hexdigest()==r["input_sha256"]==y["input_sha256"]
            for bar in r["bars"]:
                end=int(pd.Timestamp(bar[0]).timestamp()//60)
                ids=tape.index.get_indexer(np.arange(end-width,end)*60000);assert (ids>=0).all() and tape.valid[ids].all()
                prices=[tape.x["bid_open"][ids[0]],tape.x["bid_high"][ids].max(),tape.x["bid_low"][ids].min(),tape.x["bid_close"][ids[-1]]]
                np.testing.assert_allclose(prices,[float(v) for v in bar[1:]],rtol=0,atol=2e-10)
            launch=subprocess.run([sys.executable,"-B",str(Path(__file__)),"engine"],input=json.dumps(r["bars"]),capture_output=True,text=True,check=True,timeout=45)
            check=json.loads(launch.stdout.strip().splitlines()[-1])
            assert check["sha256"]==y["full_result_sha256"] and check["last"]==r["bars"][-1][0] and len(check["scenarios"])==4
            out.append(dict(key=key,native_bars=len(r["bars"]),active_guide=bool(y["state"]["active_c"]),result_sha256=check["sha256"]))
    summary=dict(registered_prefix_jobs=len(inputs),raw_price_and_full_engine_replays=out,sha256_verified_source_files=len(files))
    target=ROOT/"reviews"/"11_NATIVE_RAW_REPLAY.json";b=(json.dumps(summary,sort_keys=True,indent=2)+"\n").encode()
    if target.exists():assert target.read_bytes()==b
    else:
        with target.open("xb") as f:f.write(b)
    print(len(out),sum(i["native_bars"] for i in out))
if __name__=="__main__":native() if len(sys.argv)>1 else check()
