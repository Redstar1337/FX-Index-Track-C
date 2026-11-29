"""Fit the finite market study in time-separated stages."""

import importlib.util
import os
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
REF=ROOT.parent/"07_hazard"
PROTOCOL="8274194461d91d106498c15f57d7dafb39142251099ebd3430e5846d98a47832"
REF_SHA="45d3c13f1a5c320dc56a9d863fc8c1cec3305a216017bebbf87240a0551268f9"
sys.dont_write_bytecode=True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="1"

import json
from hashlib import file_digest,sha256


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_bytes())


assert digest(REF/"DELIVERY.json")==REF_SHA
assert digest(REF/"run.py")==load_json(REF/"DELIVERY.json")["files"]["run.py"]
spec=importlib.util.spec_from_file_location("wave_one_reference",REF/"run.py")
reference=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

import finite as f
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

MARKETS=("EURUSD","USTech")
FRAMES=(5,15)
BIT_NAMES=("return15_aligned","return60_aligned","high_relative_variance","cheap_relative_cost",
           "range_consumed","compressed_path","aligned_range_location","aligned_macd","aligned_rads_level",
           "aligned_rads_gap")
RAW=["return15","return60","rel_var","cost_risk","covered_range","compression","location60",
     "native_macd","native_rads_level","native_rads_gap"]
ESTIMATE=("rel_var","cost_risk","compression")
KEY=["date_id","t","side","frame"]
META=KEY+["year","phase","market","decision","width_bps","cost_risk","bar_visible","scale_known","issued",
          "indicator_match"]
BASE_METHODS=("prior","unpenalized","sparse","soft","regional","logit_bits","hgb_bits","logit_clauses","logit_full")
TAILS=("relation_null","bank_null")
METHODS=BASE_METHODS+tuple(f"{name}_{i}" for name in TAILS for i in range(4))
HGB=dict(max_iter=28,max_leaf_nodes=7,min_samples_leaf=100,learning_rate=.08,l2_regularization=5.,
         early_stopping=False,random_state=291129)


def put_json(name,val):
    with (ROOT/name).open("x",encoding="utf-8",newline="\n") as out:
        json.dump(val,out,allow_nan=False,indent=2)
        out.write("\n")


def put_frame(name,x):
    if name.endswith(".csv"):
        x.to_csv(ROOT/name,index=False,mode="x")
    else:
        with (ROOT/name).open("xb") as out:
            reference.pq.write_table(reference.pa.Table.from_pandas(x,preserve_index=False),out,compression="zstd")


def read_frame(name,**kwargs):
    return pd.read_parquet(ROOT/name,use_threads=False,**kwargs)


def seal(name, artifacts, **meta):
    put_json(name,{"files":{n:digest(ROOT/n) for n in artifacts},**meta,"utc":reference.datetime.now(
        reference.timezone.utc).isoformat()})


def verify(name):
    doc=load_json(ROOT/name)
    for n,h in doc["files"].items():
        assert digest(ROOT/n)==h,(name,n)
    return doc


def registration():
    assert digest(ROOT/"PROTOCOL.md")==PROTOCOL
    sources=load_json(ROOT/"../../SOURCE_VERIFICATION.json")
    identity=load_json(ROOT/"../../PICKUP.json")["owner_files"]
    for record in identity:
        p=Path(record["path"])
        assert digest(p)==record["sha256"] and p.stat().st_size==record["verified_bytes"]
    with ZipFile(identity[1]["path"]) as source:
        selected=["RESEARCH_REPORT.md","ORIGINAL_READMES/15_01_README.md","ORIGINAL_READMES/16_01_README.md",
                  "ORIGINAL_READMES/18_01_README.md"]
        verified={}
        for item in selected:
            data=source.read(item)
            h=sha256(data).hexdigest()
            assert h==sources["members_read"][item]
            verified[item]={"sha256":h,"bytes":len(data)}
    put_json("OWNER_SOURCES.json",{"report_file":identity[0],"complete_archive":identity[1],
                                  "verified_selected_members":verified,"prior_verified_zips":sources["experiment_zips_verified"]})
    names=["PROTOCOL.md","finite.py","study.py","score.py","OWNER_SOURCES.json","../FINAL_BATCH_INPUTS.md",
           "../../FEATURE_CONTROL_MAP.md","../../SOURCE_VERIFICATION.json","../../PICKUP.json",
           "../07_hazard/DELIVERY.json","../07_hazard/run.py",
           "../../market_math_wave1_20261129/DELIVERY.json","../project_features.py"]
    seal("REGISTRATION.json",names,predicates=BIT_NAMES,raw_fields=RAW,first_stage_inputs_no_forward_labels=True,
         baseline_threads=1,grammar=len(f.grammar()),grid=len(f.GRID),reserve="2022-01-01")


def stage_phases(data):
    dates=data.date_id
    y=data.year
    return np.select([y.le(2014),y.eq(2015)&dates.lt(reference.wave.cutoff(2015)),
                      y.eq(2016)&dates.lt(reference.FIT_END),y.eq(2017)&dates.lt(reference.GATE_END),
                      y.ge(2018)],["anchor","discovery","selection","gate","forward"],default="purged")


def features(m,scope):
    out=[]
    for dur,off in ((5,5),(15,0)):
        raw,_=reference.read_features(m,dur,scope)
        x=raw[raw.offset.eq(off)].copy()
        x["frame"]=np.int8(dur)
        x["market"]=m
        x["bar_visible"]=x.seen
        x["scale_known"]=x.adr.gt(0)
        x["width_bps"]=x.sep_bps
        x["cost_risk"]=x.cost_bps/x.sep_bps
        x["rel_var"]=59*x.vol60**2/x.sep_bps**2
        x["covered_range"]=x.range_adr.where(x.since_open_complete.eq(1))
        x["indicator_match"]=x.native_match
        x["phase"]=stage_phases(x)
        out.append(x.loc[x.phase.ne("purged"),META+list(dict.fromkeys(k for k in RAW if k not in META))])
    result=pd.concat(out,ignore_index=True)
    assert not result.duplicated(KEY).any()
    assert not result.duplicated(["decision","side"]).any()
    assert (result.decision.mod(15)==np.where(result.frame.eq(5),5,0)).all()
    return result


def labels(data,role):
    if role=="forward":
        verify("FORECAST_LOCK.json")
        assert data.phase.eq("forward").all()
    else:
        assert data.phase.isin(("anchor","discovery","selection","gate")).all()
    market=data.market.iloc[0]
    dated=[]
    for frame,block in data.groupby("frame"):
        src=f"{role.upper()}_{market}_{frame}.parquet"
        pr=reference.read_parquet(reference.pinned(src),
                                   columns=["date_id","t","side","eqmask","entry","net","stress"])
        keys=KEY[:3]
        x=block.merge(pr,on=keys,how="left",validate="one_to_one")
        assert len(x)==len(block)
        assert x.loc[x.issued,"eqmask"].notna().all()
        support=x.issued & x.entry.notna()
        x["mask"]=x.eqmask.where(support,0).fillna(0).astype(np.uint8)
        x["net"]=x.net.where(support)
        x["stress"]=x.stress.where(support)
        assert np.isin(x["mask"],np.arange(8)).all()
        dated.append(x[KEY+["mask","net","stress","entry"]])
    return pd.concat(dated,ignore_index=True)


def classes(mask):
    return np.select([mask==1,mask==2,mask==4],[0,1,2],default=-1).astype(np.int8)


def thresholds(a):
    q=a[a.issued].groupby("frame")[list(ESTIMATE)].median()
    assert q.notna().all(axis=None)
    return {str(fr):{name:float(x[name]) for name in ESTIMATE} for fr,x in q.iterrows()}


def encoded(raw,limits):
    target=np.full((len(raw),len(RAW)),2,dtype=np.int8)
    for dur,idx in raw.groupby("frame").groups.items():
        x=raw.loc[idx,RAW].to_numpy(float)
        estimates=limits[str(dur)]
        fence=np.array([0.,0.,estimates["rel_var"],estimates["cost_risk"],.8,estimates["compression"],0.,0.,0.,0.])
        above=x>fence
        for col in (3,5):
            above[:,col]=x[:,col]<fence[col]
        above[:,4]=x[:,4]>=fence[4]
        target[raw.index.get_indexer(idx),:]=np.where(np.isfinite(x),above,2)
    return target


def frame_side(frame):
    return 2*frame.frame.eq(15).to_numpy(int)+frame.side.eq(-1).to_numpy(int)


def predictors(bits,active,g):
    regime=np.column_stack((g>=2,g%2==1))
    raw=np.column_stack((regime,bits==1,bits==2)).astype("float32")
    activation=np.column_stack((regime,active)).astype("float32")
    full=np.column_stack((raw,active)).astype("float32")
    return {"logit_bits":raw,"hgb_bits":raw,"logit_clauses":activation,"logit_full":full}


def train_standard(bits,activate,g,y,w):
    models={}
    info={}
    for method,x in predictors(bits,activate,g).items():
        start=perf_counter()
        model=HistGradientBoostingClassifier(**HGB) if method=="hgb_bits" else LogisticRegression(C=.25,max_iter=250)
        models[method]=model.fit(x,y,sample_weight=w)
        n=int(model.n_iter_) if method=="hgb_bits" else int(model.n_iter_[0])
        info[method]={"parameters":int(x.shape[1]),"fit_seconds":perf_counter()-start,"iterations":n}
    return models,info


def get_fold(all_data,all_bits,which):
    active=all_data.phase.eq(which).to_numpy()
    target=classes(all_data["mask"].to_numpy())
    active &= target>=0
    q=all_data.loc[active]
    return all_bits[active],frame_side(q),target[active],reference.wave.weights(q.date_id),q


def names_and_terms(row):
    term=row["clause"]
    return {"id":row["id"],"kind":term.kind,"arity":len(term.axes),"operands":[BIT_NAMES[x] for x in term.axes],
            "operands_index":list(term.axes),"rhs":list(term.rhs),"promoted_class":row["promote"],
            "discovery_gain":row["discovery_gain"],"profile":row["profile"].tolist(),
            "old_frequency":row["old_frequency"]}


def fits(m,data):
    joined=data.merge(labels(data,"prior"),on=KEY,validate="one_to_one").reset_index(drop=True)
    limits=thresholds(joined[joined.phase.eq("anchor")])
    bits=encoded(joined,limits)
    old,g0,y0,w0,a0=get_fold(joined,bits,"anchor")
    discovered,g1,y1,w1,a1=get_fold(joined,bits,"discovery")
    B,gB,yB,wB,aB=get_fold(joined,bits,"selection")
    initial=f.prior_class(g0,y0,w0)
    q=joined.issued&joined.phase.isin(("anchor","discovery"))
    pool,bank,sigs,screen_sec=f.screen(old,y0,w0,discovered,y1,w1,bits[q],
                                      joined.loc[q,"frame"].eq(15).to_numpy(int))
    null_banks,bank_match,match_sec=f.alternate_banks(pool,bank,sigs,922001 if m=="EURUSD" else 922043)
    promoted=[row["promote"] for row in bank]
    early=f.grouped_inputs(f.activations(discovered,bank),g1,y1,w1)
    target_hist=f.grouped_inputs(f.activations(B,bank),gB,yB,wB)
    loss_early,time_early=f.exact(early,initial,promoted)
    selected,low,rel_sec=f.discover(loss_early)
    null_graphs,matches,graph_sec=f.graph_controls(selected,f.USED[low],bank)
    loss_2016,time_2016=f.exact(target_hist,initial,promoted)
    penalty=f.violation(f.USED,selected)
    objective=loss_2016+.001*f.N_ACTIVE+.002*penalty
    chosen={
        "unpenalized":int(loss_2016.argmin()),
        "sparse":int((loss_2016+.001*f.N_ACTIVE).argmin()),
        "soft":int(objective.argmin()),
    }
    weights,best,n_eval,region_sec=f.regional(target_hist,initial,promoted,selected,f.GRID[low[0]])
    region_id=int(np.flatnonzero((f.GRID==weights).all(axis=1))[0])
    assert n_eval<=180
    np.testing.assert_allclose(best,objective[region_id],atol=2e-13,rtol=0)
    chosen["regional"]=region_id
    assignments={name:(bank,f.GRID[i]) for name,i in chosen.items()}
    details=[]
    for name,i in chosen.items():
        details.append({"arm":name,"grid_index":i,"digits":f.GRID[i].tolist(),"coefficient_grid_calls":n_eval
                        if name=="regional" else len(f.GRID),"earlier_loss_2016":float(loss_2016[i]),
                        "sparse_objective":float(loss_2016[i]+.001*f.N_ACTIVE[i]),
                        "soft_objective":float(objective[i]),"violated_discovered_rows":int(penalty[i]),
                        "nonzero":int(f.N_ACTIVE[i]),"literals_used":int(sum(len(x["clause"].axes)
                            for x,on in zip(bank,f.USED[i],strict=True) if on)),
                        "unique_predicates_used":len({k for x,on in zip(bank,f.USED[i],strict=True) if on
                                                      for k in x["clause"].axes})})
    for i,graph in enumerate(null_graphs):
        alt=f.violation(f.USED,graph)
        j=int(np.argmin(loss_2016+.001*f.N_ACTIVE+.002*alt))
        arm=f"relation_null_{i}"
        assignments[arm]=(bank,f.GRID[j])
        details.append({"arm":arm,"grid_index":j,"digits":f.GRID[j].tolist(),
                        "earlier_loss_2016":float(loss_2016[j]),"nonzero":int(f.N_ACTIVE[j]),
                        "coefficient_grid_calls":len(f.GRID)})
    null_elapsed=[]
    for i,untouched in enumerate(null_banks):
        used=f.grouped_inputs(f.activations(B,untouched),gB,yB,wB)
        error,elapsed=f.exact(used,initial,[x["promote"] for x in untouched])
        j=int(np.argmin(error+.001*f.N_ACTIVE))
        arm=f"bank_null_{i}"
        assignments[arm]=(untouched,f.GRID[j])
        details.append({"arm":arm,"grid_index":j,"digits":f.GRID[j].tolist(),
                        "earlier_loss_2016":float(error[j]),"nonzero":int(f.N_ACTIVE[j]),
                        "coefficient_grid_calls":len(f.GRID)})
        null_elapsed.append(elapsed)
    sensitivity=[]
    june=int(np.datetime64("2016-07-01","D").astype(int))
    for part,selector in (("first_half",aB.date_id.lt(june).to_numpy()),("second_half",aB.date_id.ge(june).to_numpy())):
        selected_half=f.grouped_inputs(f.activations(B[selector],bank),gB[selector],yB[selector],wB[selector])
        half,_=f.exact(selected_half,initial,promoted)
        z=int(np.argmin(half+.001*f.N_ACTIVE+.002*penalty))
        sensitivity.append({"scope":part,"choice":z,"digits":f.GRID[z].tolist(),"earlier_loss":float(half[z]),
                            "same_choice_as_full":bool(z==chosen["soft"]),"violations":int(penalty[z])})
    high=int(np.argmin(loss_2016+.001*f.N_ACTIVE+.004*penalty))
    sensitivity.append({"scope":"doubled_relation_cost","choice":high,"digits":f.GRID[high].tolist(),
                        "earlier_loss":float(loss_2016[high]),"same_choice_as_full":bool(high==chosen["soft"]),
                        "violations":int(penalty[high])})
    keep=joined.phase.isin(("anchor","discovery","selection"))&joined["mask"].isin((1,2,4))
    q=joined.loc[keep]
    bit_train=bits[keep]
    y=classes(q["mask"].to_numpy())
    g=frame_side(q)
    w=reference.wave.weights(q.date_id)
    initial_full=f.prior_class(g,y,w)
    standard,timing=train_standard(bit_train,f.activations(bit_train,bank),g,y,w)
    bundle={"thresholds":limits,"baseline":initial_full,"bank":bank,"logic":assignments,"models":standard}
    iq={"predicates":limits,"bank":[names_and_terms(q) for q in bank],"bank_controls":[
        [names_and_terms(q) for q in xyz] for xyz in null_banks],"bank_match":bank_match,
        "source_fold_counts":{"anchor":len(old),"discovery":len(discovered),"selection":len(B),"full_fit":len(q)},
        "classes":np.bincount(y,minlength=3).tolist(),"cost_seconds":{"screening":screen_sec,"clause_controls_match":match_sec,
        "discovery_exact":time_early,"relation_discovery":rel_sec,"graph_control_match":graph_sec,
        "selection_exact_shared_loss_table":time_2016,"regional_unique_calls":region_sec,
        "scrambled_banks_exact":null_elapsed},"scanned":len(f.grammar()),"sufficient_candidate_support":len(pool),
        "early_assignment_grid_size":len(f.GRID),"shared_selection_grid_size":len(f.GRID),
        "unpenalized_and_soft_share_original_loss_table":True,"fold_loss_profile":loss_2016.tolist(),
        "fold_initial":initial.tolist(),"final_refit_prior":initial_full.tolist(),
        "learned_relations":[{"support_axes":list(ids),"xor":target,
             "discovery_agreement":float(1-f.violation(f.USED[low],[(ids,target)]).mean())} for ids,target in selected],
        "scrambled_relations":[{"rules":graph,"matching":data} for graph,data in zip(null_graphs,matches,strict=True)],
        "optimizers":details,"regional_gap_vs_exact":float(best-objective[chosen["soft"]]),"sensitivity":sensitivity,
        "ordinary":timing}
    return bundle,iq,joined,[names_and_terms(x) for x in pool]


def calls(frame,bundle):
    considered=frame[frame.issued]
    x=encoded(considered,bundle["thresholds"])
    g=frame_side(considered)
    state=f.activations(x,bundle["bank"])
    prob={"prior":bundle["baseline"][g]}
    for name,(bank,assignment) in bundle["logic"].items():
        act=state if bank is bundle["bank"] else f.activations(x,bank)
        prob[name]=f.probabilities(act,g,bundle["baseline"],[rule["promote"] for rule in bank],assignment)
    for name,features in predictors(x,state,g).items():
        prob[name]=bundle["models"][name].predict_proba(features)
    out=frame[META].copy()
    flat={}
    for name,a in prob.items():
        assert np.isfinite(a).all() and np.allclose(a.sum(axis=1),1)
        for i in range(3):
            flat[f"{name}_{i}"]=a[:,i].astype("float32")
    for j,key in enumerate(BIT_NAMES):
        flat[key]=x[:,j]
    for j in range(6):
        flat[f"exact_clause_{j}"]=state[:,j]
    return out.join(pd.DataFrame(flat,index=considered.index))


def margin(frame,model):
    return frame[f"{model}_0"]-frame[f"{model}_1"]-frame.cost_risk


def cutoffs(rehearsal):
    stats={}
    for name in METHODS:
        if f"{name}_0" not in rehearsal:
            continue
        edge=margin(rehearsal,name).groupby([rehearsal.frame,rehearsal.decision]).max().dropna()
        assert len(edge)
        stats[name]={"quantile":.75,"threshold":float(edge.quantile(.75)),"gate_views":int(len(edge))}
    return stats


def fit():
    verify("REGISTRATION.json")
    artifacts=[]
    for m in MARKETS:
        start=perf_counter()
        x=features(m,"prior")
        bundle,info,history,screen=fits(m,x)
        info["whole_market_fit_sec"]=perf_counter()-start
        gate=x[x.phase.eq("gate")]
        rehearsal=calls(gate,bundle)
        info["cutoffs"]=cutoffs(rehearsal)
        model=f"MODEL_{m}.joblib"
        with (ROOT/model).open("xb") as out:
            joblib.dump(bundle,out,compress=2)
        details=f"TRAINING_{m}.json"
        put_json(details,info)
        screen_name=f"SCREEN_{m}.json"
        put_json(screen_name,screen)
        artifacts.extend([model,details,screen_name])
        for stem,data in (("GATE_CALLS",rehearsal),("GATE_LABELS",history[history.phase.eq("gate")][
            KEY+["mask","net","stress","entry"]])):
            name=f"{stem}_{m}.parquet"
            put_frame(name,data)
            artifacts.append(name)
        print("fitted",m,info["source_fold_counts"],"relations",len(info["learned_relations"]),
              "regional gap",info["regional_gap_vs_exact"],flush=True)
    seal("FIT_LOCK.json",["REGISTRATION.json",*artifacts],hold_cutoff=2017,forward_target_rows=0)


def issue():
    verify("FIT_LOCK.json")
    files=[]
    for m in MARKETS:
        model=joblib.load(ROOT/f"MODEL_{m}.joblib")
        features_=features(m,"forward")
        p=calls(features_,model)
        name=f"CALLS_{m}.parquet"
        put_frame(name,p)
        files.append(name)
        print("issued",m,len(p),int(p.issued.sum()),flush=True)
    seal("FORECAST_LOCK.json",["FIT_LOCK.json",*files],forward_target_rows=0,latest_date="2021-12-20")


def grade():
    verify("FORECAST_LOCK.json")
    files=[]
    for m in MARKETS:
        base=read_frame(f"CALLS_{m}.parquet",columns=META)
        y=labels(base,"forward")
        name=f"LABELS_{m}.parquet"
        put_frame(name,y)
        files.append(name)
    seal("LABEL_LOCK.json",["FORECAST_LOCK.json",*files],reserve_decoded=False)


if __name__=="__main__":
    {"register":registration,"fit":fit,"issue":issue,"grade":grade}[sys.argv[1]]()
