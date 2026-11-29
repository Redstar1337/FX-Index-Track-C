"""Reconstruct experiment 06 and extend the two frozen geometry fits."""

from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/"06_physical_probability"
ORIGINAL_PIN="9df4bb2a44ae0b9184dfcc4aa8b006df2063fd3cbdf9da53377685d81ac527b9"
PROTOCOL_PIN="ae9d8787ac8527c7b5b9387e982cab0e0e3e1a116e3545f5deefbc7c38f084a4"
sys.dont_write_bytecode=True
sys.path.insert(0,str(ORIGINAL))

import experiment as e
import staged
import staged_v2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

BUDGETS=(40,160,320)
ARMS=("direct","residual")
KEY=e.m.KEY
GEOM=e.GEOM


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def put_json(name,item):
    with (ROOT/name).open("x",encoding="utf-8",newline="\n") as dest:
        json.dump(item,dest,indent=2,allow_nan=False)
        dest.write("\n")


def put_frame(name,value):
    if name.endswith(".csv"):
        value.to_csv(ROOT/name,index=False,mode="x")
    else:
        with (ROOT/name).open("xb") as f:
            e.pq.write_table(e.pa.Table.from_pandas(value,preserve_index=False),f,compression="zstd")


def read_frame(name,**options):
    return pd.read_parquet(ROOT/name,use_threads=False,**options)


def seal(name,files,**meta):
    put_json(name,{"files":{n:digest(ROOT/n) for n in files},**meta,
                   "utc":datetime.now(timezone.utc).isoformat()})


def verify(path):
    receipt=read_json(ROOT/path)
    for name,h in receipt["files"].items():
        assert digest(ROOT/name)==h,(path,name)
    return receipt


def original_file(name):
    path=ORIGINAL/name
    receipt=read_json(ORIGINAL/"DELIVERY.json")
    assert digest(ORIGINAL/"DELIVERY.json")==ORIGINAL_PIN
    assert digest(path)==receipt["files"][name], path
    return path


def reserve_guard():
    assert e.m.last_day==int(np.datetime64("2021-12-20","D").astype(int))
    assert e.TREE_PARAMS["nthread"]==1
    assert all(x["num_threads"]==1 for x in threadpool_info())


def registration():
    assert digest(ROOT/"PROTOCOL.md")==PROTOCOL_PIN
    reserve_guard()
    names=("DELIVERY.json","TRAINING.json","experiment.py","market.py",
           "physics.py","staged.py","staged_v2.py","FORECAST_LOCK.json")
    for name in names:
        if name!="DELIVERY.json":
            original_file(name)
    seal("DESIGN_LOCK.json",["PROTOCOL.md","capacity.py","score.py",*(
        "../06_physical_probability/"+n for n in names
    )],source_pin=ORIGINAL_PIN,post_inspection=True,budgets=BUDGETS,threads=1,forward_labels_joined=0)


def original_model(market):
    return e.joblib.load(original_file(f"FIT_{market}.joblib"))


def booster(bundle,arm):
    return e.xgb.Booster(model_file=bytearray(bundle["trees"][arm+"_geometry"]))


def columns(arm,budget):
    return [f"{arm}_{budget}_{code}" for code in range(3)]


def parity(market,bundle):
    before=perf_counter()
    base,_,safe_source,traces=e.m.build(market,market,("gate","forward"))
    candidate=e.m.expand(base,market)
    fields=KEY+["year","decision","seen","issued","scenario"]
    old=pd.read_parquet(original_file(f"CALLS_{market}.parquet"),use_threads=False,
                        columns=fields+[f"{arm}_geometry_{j}" for arm in ARMS for j in range(3)])
    np.testing.assert_array_equal(old[fields].to_numpy(),candidate[fields].to_numpy())
    included=candidate.scenario
    full=e.derived(candidate[included],bundle["clock"])
    physical=e.physical(full,bundle["regime"])
    anchor=e.offset(physical["diff_mixture"])
    data=e.dmatrix(full,GEOM,base_margin=np.zeros_like(anchor))
    results=[]
    for arm in ARMS:
        if arm=="residual":
            data.set_base_margin(anchor)
        model=booster(bundle,arm)
        actual=model.predict(data)
        expected=old.loc[included,[f"{arm}_geometry_{j}" for j in range(3)]].to_numpy()
        np.testing.assert_array_equal(actual,expected)
        for year,group in full.groupby("year"):
            results.append({"market":market,"year":int(year),"arm":arm,"probability_rows":len(group),
                            "max_abs_difference":0.,"capacity":model.num_boosted_rounds()})
    tight=old.geometry.eq(3)&old.deadline.eq(60)
    target=old.loc[tight,fields].copy()
    for arm in ARMS:
        target[columns(arm,40)]=old.loc[tight,[f"{arm}_geometry_{j}" for j in range(3)]].to_numpy()
    assessed=full.geometry.eq(3)&full.deadline.eq(60)
    proof={"safe_source":safe_source,"feature_prefix_trace":traces,"original_roster":len(old),
           "issued_probability_rows_per_arm":int(included.sum()),"rebuild_prediction_seconds":perf_counter()-before}
    return results,proof,target,full.loc[assessed,GEOM].copy(),anchor[assessed.to_numpy()]


def training_state(market,bundle):
    started=perf_counter()
    base,y,source,_=e.m.build(market,market,["fit"],fit=True)
    reconstructed_clock=e.clock_profile(base)
    assert reconstructed_clock==bundle["clock"]
    recreated=e.variance_regimes(base,reconstructed_clock)
    assert recreated==bundle["regime"]
    common=e.m.expand(base,"reference",possible_only=True).merge(y,on=KEY,validate="one_to_one")
    encoded=e.classes(common["mask"].to_numpy())
    known=encoded>=0
    x=e.derived(common.loc[known],bundle["clock"])
    y=encoded[known]
    prior=read_json(original_file("TRAINING.json"))[market]
    assert len(x)==prior["train_resolved"]
    assert x.date_id.nunique()==prior["train_resolved_days"]
    np.testing.assert_array_equal(np.bincount(y,minlength=3),prior["class_counts"])
    weights=e.m.upstream.weights(x.date_id)
    anchor=e.offset(e.physical(x,bundle["regime"])["diff_mixture"])
    proof={"full_fit_resolved":len(x),"source_archive":source["archive_sha256"],"fit_days":int(x.date_id.nunique()),
           "class_support":np.bincount(y,minlength=3).tolist(),
           "row_key_sha256":sha256(x[KEY].to_numpy("int64").tobytes()).hexdigest(),
           "feature_matrix_sha256":sha256(x[GEOM].to_numpy("float32").tobytes()).hexdigest(),
           "actual_fit_weights_sha256":sha256(weights.astype("float64").tobytes()).hexdigest(),
           "first_last_fit_day":[str(pd.to_datetime(x.date_id.min(),unit="D").date()),
                                 str(pd.to_datetime(x.date_id.max(),unit="D").date())],
           "training_mixture":[{"geometry":e.m.GEOMETRY[g],"deadline":int(h),"rows":int(n)}
                               for (g,h),n in x.groupby(["geometry","deadline"]).size().items()]}
    assert len(proof["training_mixture"])==12
    data=e.dmatrix(x,GEOM,label=y,weight=weights,base_margin=np.zeros_like(anchor))
    proof["reconstruct_and_matrix_seconds"]=perf_counter()-started
    return data,anchor,proof


class CheckpointClock(e.xgb.callback.TrainingCallback):
    def __init__(self):
        self.started=perf_counter()
        self.reached={}

    def after_iteration(self,model,epoch,evals_log):
        rounds=40+epoch+1
        if rounds in (160,320):
            self.reached[rounds]=perf_counter()-self.started
        return False


def continue_head(market,bundle,arm,data,evaluation):
    old=booster(bundle,arm)
    assert old.num_boosted_rounds()==40
    structure=old.get_dump(dump_format="json")
    clock=CheckpointClock()
    grown=e.xgb.train(e.TREE_PARAMS,data,num_boost_round=280,xgb_model=old,callbacks=[clock],verbose_eval=False)
    assert grown.num_boosted_rounds()==320 and set(clock.reached)=={160,320}
    assert grown[:40].get_dump(dump_format="json")==structure
    pred={n:grown.predict(evaluation,iteration_range=(0,n)) for n in BUDGETS}
    print("continued",market,arm,{n:round(x,2) for n,x in clock.reached.items()},flush=True)
    return grown,pred,clock.reached


def run():
    verify("DESIGN_LOCK.json")
    reserve_guard()
    staged.use_safe_clock()
    staged_v2.use_safe_expansion()
    state,pins={},{}
    core=[]
    for market in e.m.MARKETS:
        bundle=original_model(market)
        result,meta,roster,features,anchor=parity(market,bundle)
        state[market]=(bundle,roster,features,anchor)
        core.extend(result)
        pins[market]=meta
        print("bitwise archived 40 parity",market,meta["issued_probability_rows_per_arm"],flush=True)
    put_frame("PARITY.csv",pd.DataFrame(core))
    put_json("PARITY_SOURCE.json",pins)
    seal("PARITY_LOCK.json",["DESIGN_LOCK.json","PARITY.csv","PARITY_SOURCE.json"],
         all_geometry_forecasts_matched=True,forward_labels_joined=0)
    files=[]
    meta={}
    for market in e.m.MARKETS:
        bundle,roster,features,test_anchor=state.pop(market)
        data,anchor,source=training_state(market,bundle)
        picked=roster.scenario
        assert roster.index[picked].equals(features.index)
        other=e.dmatrix(features,GEOM,base_margin=np.zeros_like(test_anchor))
        source["heads"]={}
        for arm in ARMS:
            if arm=="residual":
                data.set_base_margin(anchor)
                other.set_base_margin(test_anchor)
            m,p,timing=continue_head(market,bundle,arm,data,other)
            np.testing.assert_array_equal(roster.loc[picked,columns(arm,40)].to_numpy(),p[40])
            for budget in (160,320):
                roster.loc[picked,columns(arm,budget)]=p[budget]
            filename=f"MODEL_{market}_{arm}.ubj"
            with (ROOT/filename).open("xb") as dest:
                dest.write(m.save_raw(raw_format="ubj"))
            files.append(filename)
            source["heads"][arm]={"iterations_at_start":40,"added_iterations":280,
                                   "prefix_trees_identical":True,"unchanged_40_round_snapshot":True,
                                   "added_fit_seconds":timing}
        name=f"CALLS_{market}.parquet"
        put_frame(name,roster)
        files.append(name)
        meta[market]=source
    put_json("FITS.json",meta)
    seal("FORECAST_LOCK.json",["PARITY_LOCK.json","FITS.json",*files],
         forward_labels_joined=0,gate_labels_joined=0,assessment="tight_asymmetric_H60",
         source_end="2021-12-20")


if __name__=="__main__":
    {"register":registration,"run":run}[sys.argv[1]]()
