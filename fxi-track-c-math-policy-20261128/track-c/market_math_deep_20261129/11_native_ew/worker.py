"""Single-thread native engine worker. This process imports no study modules."""

import contextlib
from decimal import Decimal
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode=True
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
SOURCE=Path(__file__).resolve().parents[1]/"shared_ew_source"
sys.path.insert(0,str(SOURCE/"candle_wave_engine_v2_20261118"))

from linked_engine import SCENARIOS, evaluate


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False,
                      default=str).encode("utf-8")


def wire(x):
    return [x[k] for k in ("index","time","price","polarity")] if isinstance(x,dict) else x


def visible(x,bars):
    i,t,price,kind=wire(x)
    assert 0<=i<len(bars) and kind in ("H","L")
    assert t==bars[i][0] and Decimal(price)==Decimal(bars[i][2 if kind=="H" else 3])


def summarize(out,bars):
    assert out["cutoff_index"]==len(bars)-1 and out["cutoff_time"]==bars[-1][0]
    assert out["actual_intrabar_order"]=="UNKNOWN"
    assert set(out["scenario_inventory_sha256"])==set(SCENARIOS)==set(out["scenario_catalog_counts"])
    assert out["engine"]=="EWAVES_LINKED_CANDLE_ENGINE_V2"
    frames=[]
    active=[]
    held=[]
    for k,frame in enumerate(out["frames"]):
        assert set(frame["scenario_support"])==set(SCENARIOS)
        for anchor in frame["boundary"]:
            visible(anchor,bars)
        c=frame["developing_c"]
        assert set(c["leading_by_scenario"])==set(SCENARIOS)
        chosen=c["selected_basis_id"]
        basis=c["candidates"][chosen] if chosen else None
        right=False
        if basis:
            assert set(basis["scenarios"])==set(SCENARIOS)
            assert all(c["leading_by_scenario"][scenario]==[chosen] for scenario in SCENARIOS)
            for anchor in basis["anchors"]:
                visible(anchor,bars)
            right=all(any(x["b_right_supported"] for x in basis["scenarios"][scenario]) for scenario in SCENARIOS)
        if c["decision"]=="SHARED_DEVELOPING_C_BASIS":
            assert basis and right
        if c["guides"]:
            assert basis and right
            for guide in [*c["guides"],*c["held_guides"]]:
                assert [wire(x) for x in guide["basis_anchors"]]==[wire(x) for x in basis["anchors"]]
        if k==0 and out["selected_interval"] is not None and right:
            active=c["guides"]
            held=c["held_guides"]
        following=frame["following_correction"]
        four=[{"id":x["id"],"anchors":x["anchors"]}
              for x in following["candidates"] if set(x["scenarios"])==set(SCENARIOS)]
        frames.append({"boundary":frame["boundary"],"scenario_support":frame["scenario_support"],
                       "candidate_count":len(frame["candidates"]), "n_abc":sum(
                           x["family"]=="ABC" for x in frame["candidates"]),
                       "n_five":sum(x["family"]=="FIVE_WAVE_OUTLINE" for x in frame["candidates"]),
                       "nominees":{name:x["nomination_id"] for name,x in frame["fib_by_family"].items()},
                       "developing_state":c["decision"],"n_developing_basis":len(c["candidates"]),
                       "developing_leaders":c["leading_by_scenario"],"selected_basis_id":chosen,
                       "basis":basis,"b_right_supported":right,
                       "guides":c["guides"],"held_c":c["held_guides"],
                       "following_state":following["decision"],"following_four":four,
                       "following_nominee":following["nomination_id"]})
    primary=out["primary"]
    if primary:
        for x in primary["anchors"]:
            visible(x,bars)
        primary={k:primary[k] for k in ("id","family","anchors","scenarios")}
    selected=set(g["id"] for g in active)
    assert selected<=set(g["id"] for g in out["projections"])
    return {**{k:out[k] for k in ("engine","decision","frame_kind","eligible_interval_count","selected_interval",
                                 "cutoff_index","cutoff_time","prefix_sha256","profile_sha256","source_node_count",
                                 "scenario_inventory_sha256","scenario_catalog_counts","source_route_counts",
                                 "completion","full_family_validated","actual_intrabar_order")},
            "primary":primary,"frames":frames,"active_c":active,"held_c":held,
            "other_guides":[g for g in out["projections"] if g["id"] not in selected],
            "other_held":out["projection_holds"]}


def run(job):
    started=perf_counter()
    bars=job["bars"]
    assert sha256(canonical(bars)).hexdigest()==job["input_sha256"]
    assert bars[-1][0]<"2022-01-01"
    buffer=io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result=evaluate(bars)
    summary=summarize(result,bars)
    payload={"status":"ok","elapsed":perf_counter()-started,"full_result_sha256":sha256(canonical(result)).hexdigest(),
             "state":summary,"suppressed_engine_stdout_bytes":len(buffer.getvalue().encode())}
    if job.get("record_full"):
        payload["full_probe"]=result
    return payload


def main():
    for line in sys.stdin:
        job=json.loads(line)
        identity={k:job[k] for k in ("key","kind","phase","input_sha256")}
        try:
            payload=run(job)
        except Exception as exc:
            payload={"status":"error","error":type(exc).__name__+": "+str(exc)}
        print(canonical({**identity,**payload}).decode("utf-8"),flush=True)


if __name__=="__main__":
    main()
