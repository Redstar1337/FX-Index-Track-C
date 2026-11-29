"""Measure the cost of the archived count engine on constructed prefixes, before market testing."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import json,random,sys,time,subprocess
HERE=Path(__file__).resolve().parent
if len(sys.argv)>1:
    n,seed=map(int,sys.argv[1:]);rng=random.Random(seed)
    sys.dont_write_bytecode=True;sys.path.insert(0,str(HERE/"shared_ew_source"/"candle_wave_engine_v2_20261118"))
    from linked_engine import evaluate
    bars=[];price=1200;ts=datetime(2013,4,8,14,0,tzinfo=timezone.utc)
    for i in range(n):
        close=price+rng.choice([-3,-2,-1,1,2,3]);high=max(close,price)+rng.randrange(3);low=min(close,price)-rng.randrange(3)
        bars.append([(ts+timedelta(minutes=5*i)).isoformat(),str(price),str(high),str(low),str(close)]);price=close
    start=time.perf_counter();out=evaluate(bars);elapsed=time.perf_counter()-start
    print(json.dumps(dict(bars=n,seed=seed,elapsed=round(elapsed,4),source_nodes=out["source_node_count"],frame_kind=out["frame_kind"],decision=out["decision"])))
else:
    trials=[]
    for n in (32,48,64,96):
        for seed in (147,652):
            try:
                proc=subprocess.run([sys.executable,"-B",str(Path(__file__)),str(n),str(seed)],capture_output=True,text=True,timeout=8,check=True)
                trials.append(json.loads(proc.stdout))
            except subprocess.TimeoutExpired:
                trials.append(dict(bars=n,seed=seed,status="exceeded 8s synthetic cap"))
    data=(json.dumps(dict(method="synthetic cost fixtures only",trials=trials),indent=2)+"\n").encode();fn=HERE/"EW_ENGINE_COST.json"
    if not fn.exists():
        with fn.open("xb") as f:f.write(data)
    print(trials)
