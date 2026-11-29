"""Fit and freeze markets' supervised forecasts with the native state blocks."""

from dataclasses import dataclass
import sys
import warnings

import pre as p
from native import read_lines
from paths import cash, first_mask, monitored
import joblib
from numba import njit
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

SCENARIOS=("FIRST:HL","FIRST:LH","LAST:HL","LAST:LH")
OSCS=[f"obs_{name}" for name in p.project_features.MOMENTUM]
PRICE=["market_index","frame15","side","clock_fraction","left","width_bps","cost_bps","spread_bps",
       "adr_supported","return_1","return_3","return_12","sigma","range_bps","location","body","efficiency"]+OSCS
ANCHORS=["n_anchor","anchor_first_distance","anchor_last_distance","anchor_previous_distance",
         "anchor_span","first_anchor_age","last_anchor_age","anchor_orientation"]
STATE=["n_intervals","n_frames","log_nodes","smallest_scenario_catalog","mean_scenario_catalog",
       "selected_interval","primary_abc","primary_five","has_nominee","nomination_competes",
       "n_candidates","n_developing","shared_basis","right_b","conditional_c","waiting_right_b",
       "n_following_four","following_shared","native_guides","root_guides","held_guides"]
SLOTS={"0.618":(.618,.50),"1":(1.,1.),"1.236":(1.236,1.50)}
LEVELS=("ordinary","shifted","native")
FEATURES={
    "price":PRICE,
    "anchor":PRICE+ANCHORS,
    "all_state":PRICE+ANCHORS+STATE,
    **{kind:PRICE+ANCHORS+STATE+[kind+"_distance_"+str(k) for k in range(3)] for kind in LEVELS},
}
METHODS=("logistic","hgb")
HGB=dict(max_iter=28,max_leaf_nodes=7,learning_rate=.08,min_samples_leaf=28,l2_regularization=5.,
         early_stopping=False,random_state=291129)
KEY=["key","side"]
CORE=["key","market","frame","phase","session","date_id","year","t","decision",
      "open","close","last_admitted","width_bps","cost_bps","adr_supported"]
BOUND_META=["key","market","frame","phase","session","date_id","year","t","decision",
            "open","close","last_admitted","prefix_ready","longer_attempted","longer_ready"]


def params(row):
    """Locate the exact observed native geometry, with candidate type kept separately."""
    selected=row["selected_interval"] is not None
    frames=row["frames"]
    f=frames[0] if frames else None
    basis=f["basis"] if selected and f else None
    primary=row["primary"]
    if basis:
        return basis["anchors"],"developing_basis"
    if primary:
        return primary["anchors"],"native_primary"
    if f:
        return f["boundary"],"leading_interval"
    return [],"unavailable"


def wire(x):
    return [x[k] for k in ("index","time","price","polarity")] if isinstance(x,dict) else x


def guide_prices(guide):
    b=[wire(x) for x in guide["basis_anchors"]]
    a,o,origin=float(b[1][2]),float(b[0][2]),float(b[2][2])
    sign=1 if a>o else -1
    ratio=str(guide["ratio"])
    r, ordinary=SLOTS[ratio]
    native=float(guide["price"])
    span=abs(a-o)
    assert abs(native-(origin+sign*r*span))<3e-9
    assert span>0
    return {"ordinary":origin+sign*ordinary*span,"shifted":native+sign*.125*span,"native":native},sign,span,origin


def typed_state(s):
    f=s["frames"][0] if s["frames"] else {}
    n=s["scenario_catalog_counts"].values()
    primary=s["primary"]
    underlying=f.get("developing_state")
    anchors,path=params(s)
    return {
        "n_intervals":s["eligible_interval_count"],"n_frames":len(s["frames"]),
        "log_nodes":np.log1p(s["source_node_count"]),"smallest_scenario_catalog":min(n),
        "mean_scenario_catalog":np.mean(list(n)),"selected_interval":s["selected_interval"] is not None,
        "primary_abc":bool(primary and primary["family"]=="ABC"),
        "primary_five":bool(primary and primary["family"]=="FIVE_WAVE_OUTLINE"),
        "has_nominee":primary is not None,
        "nomination_competes":s["decision"]=="COMPETING_FAMILY_NOMINATIONS",
        "n_candidates":f.get("candidate_count",0),"n_developing":f.get("n_developing_basis",0),
        "shared_basis":bool(f.get("selected_basis_id")),"right_b":bool(f.get("b_right_supported")),
        "conditional_c":underlying=="CONDITIONAL_ABC_PREFIXES","waiting_right_b":underlying=="WAITING_FOR_B_RIGHT_SUPPORT",
        "n_following_four":len(f.get("following_four",[])),
        "following_shared":f.get("following_state")=="SAME_CORRECTION_IN_ALL_SCENARIOS",
        "native_guides":len(s["active_c"]),"root_guides":len(s["other_guides"]),
        "held_guides":len(s["held_c"]), "geometry_origin":path,
        "decision_status":s["decision"],"developing_status":underlying,
    },[wire(x) for x in anchors]


def anchor_fields(basis,row,side):
    if not basis:
        return {k:0. if k=="n_anchor" else np.nan for k in ANCHORS}
    coords=np.array([float(x[2]) for x in basis])
    stamps=[int(pd.Timestamp(x[1]).timestamp()//60) for x in basis]
    assert row.decision>=max(stamps)
    bp=1e4*(coords-row.mid)/row.mid
    return dict(n_anchor=len(basis),anchor_first_distance=side*bp[0],anchor_last_distance=side*bp[-1],
                anchor_previous_distance=side*bp[-2] if len(bp)>1 else np.nan,
                anchor_span=float(np.ptp(bp)),first_anchor_age=row.decision-stamps[0],
                last_anchor_age=row.decision-stamps[-1],anchor_orientation=side*np.sign(coords[-1]-coords[0]))


def engine_inventory():
    roster=p.read_frame("ROSTER.parquet")
    r=read_lines("NATIVE_RESULTS.jsonl")
    parts={name:{} for name in ("primary","left36")}
    for row in r:
        assert row["key"] not in parts[row["kind"]]
        parts[row["kind"]][row["key"]]=row
    assert set(parts["primary"])==set(roster.loc[roster.prefix_ready,"key"])
    assert set(parts["left36"])==set(roster.loc[roster.longer_ready,"key"])
    return roster,parts


def causal_features(roster,engine):
    blocks=[]
    for row in roster.itertuples(index=False):
        state_r=engine.get(row.key)
        state=state_r["state"] if state_r and state_r["status"]=="ok" else None
        if state is None:
            continue
        assert state["cutoff_index"] in (23,35)
        assert int(pd.Timestamp(state["cutoff_time"]).timestamp()//60)==row.decision
        known,basis=typed_state(state)
        for sd in (1,-1):
            extra={f"{name}_distance_{i}":np.nan for name in LEVELS for i in range(3)}
            for guide in state["active_c"]:
                prices,_,span,_=guide_prices(guide)
                j=list(SLOTS).index(str(guide["ratio"]))
                for m,price in prices.items():
                    extra[f"{m}_distance_{j}"]=sd*(price-row.bid_close)/span
            sided=("return_1","return_3","return_12","location","body","efficiency")
            blocks.append({**{k:getattr(row,k) for k in CORE},**known,**anchor_fields(basis,row,sd),**extra,
                           **{k:sd*getattr(row,k) for k in sided},
                           "adr_supported":bool(row.adr_supported),"sigma":row.sigma,"range_bps":row.range_bps,
                           "side":sd,"market_index":row.market=="USTech","frame15":row.frame==15,
                           "clock_fraction":row.clock_fraction,"left":row.left,"spread_bps":row.spread_bps,
                           "bid_close":row.bid_close,"supported_target":np.isfinite(row.width_bps) and row.width_bps>0})
    if not blocks:
        return pd.DataFrame(columns=CORE+KEY[1:]+STATE)
    result=pd.DataFrame(blocks).reset_index(drop=True)
    result[OSCS]=np.nan
    result["indicator_known"]=False
    for tag,v in result.groupby(["market","frame"]):
        archive,hit=p.get_indicators(*tag,v.decision.to_numpy(),v.side.to_numpy())
        result.loc[v.index,OSCS]=archive.to_numpy()
        result.loc[v.index,"indicator_known"]=hit
    return result


@njit
def bracket(x, t, sign, width, rate, fee, stress):
    start=t+1
    px=x[start,6]
    if not np.isfinite(px):
        return 0,np.nan,np.nan,np.nan,np.nan,0
    high=px*np.exp(sign*width/1e4)
    low=px*np.exp(-sign*width/1e4)
    end=t+30
    label=first_mask(x,start,end,high,low)
    exit_at,ix,reason=monitored(x,start,end,high,low)
    return label,cash(px,exit_at,sign,rate,fee),cash(px+stress,exit_at-stress,sign,rate,fee),sign*px,sign*exit_at,reason


def labels(features, earlier):
    assert features.phase.eq("fit").all() if earlier else features.phase.isin(("gate","forward")).all()
    if not earlier:
        p.verify("FORECAST_LOCK.json")
    frames=[]
    witnesses=[]
    axes=["key","market","date_id","session","t","side","decision","open","close","width_bps","supported_target"]
    for market,g in features[axes].groupby("market"):
        tape=p.wave.source.Tape(market)
        inc,_,rate,fee=p.wave.source.numbers(market)
        stress=inc if market=="EURUSD" else .125
        for date_id,day in g.groupby("date_id"):
            a,ex=p.wave.source.market_day(tape,int(day.open.iloc[0]),int(day.close.iloc[0]))
            for r in day.itertuples(index=False):
                chosen=ex[0 if r.side==1 else 1]
                mask,net,stress_net,paid,exit_at,status=bracket(chosen,int(r.t),int(r.side),
                                                                float(r.width_bps),rate,fee,stress) if r.supported_target else (
                    0,np.nan,np.nan,np.nan,np.nan,0
                )
                frames.append({"key":r.key,"side":r.side,"mask":int(mask),"net":net,"stress":stress_net,
                               "paid":paid,"exit":exit_at,"reason":int(status)})
                if np.isfinite(paid) and len(witnesses)<4 and not earlier:
                    b=a[r.t-1,[3,7]]
                    inp=a[r.t+1,[0,4]]
                    report={"market":market,"session":r.session,"side":r.side,"utc":r.decision,
                            "last_completed_minute":r.decision-1,"raw_prior_close":b.tolist(),
                            "scheduled_fill_utc":r.decision+1,"raw_fill_open":inp.tolist(),
                            "paid":paid,"band_width_bps":r.width_bps,"label":mask,
                            "exit":float(exit_at) if np.isfinite(exit_at) else None}
                    witnesses.append(report)
    return pd.DataFrame(frames),witnesses


def encode(y):
    return np.select([y==1,y==2,y==4],[0,1,2],default=-1).astype("int8")


def logit_fit(frame,y,cols,w):
    a=frame[cols].to_numpy(float)
    seen=np.isfinite(a).any(axis=0)
    med=np.zeros(a.shape[1])
    med[seen]=np.nanmedian(a[:,seen],axis=0)
    a=np.where(np.isfinite(a),a,med)
    mean,sd=a.mean(axis=0),a.std(axis=0)
    sd=np.where(sd>1e-8,sd,1.)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always",ConvergenceWarning)
        reg=LogisticRegression(C=.15,max_iter=350,solver="lbfgs").fit((a-mean)/sd,y,sample_weight=w)
    return (reg,med,mean,sd),any(issubclass(x.category,ConvergenceWarning) for x in messages)


def model_predict(fitted,frame,method,cols):
    if method=="hgb":
        return fitted.predict_proba(frame[cols])
    reg,med,mean,sd=fitted
    a=frame[cols].to_numpy(float)
    return reg.predict_proba((np.where(np.isfinite(a),a,med)-mean)/sd)


def call(f, models):
    out=f[CORE+["side","native_guides","supported_target","indicator_known","decision_status","geometry_origin",
                "developing_status","right_b","root_guides","held_guides","bid_close"]].copy()
    issued=f[f.supported_target]
    columns={}
    for method,fit in models.items():
        for name,cols in FEATURES.items():
            probs=model_predict(fit[name],issued,method,cols) if len(issued) else np.empty((0,3))
            assert np.allclose(probs.sum(axis=1),1.,atol=1e-10,rtol=1e-10)
            for k in range(3):
                columns[f"{method}_{name}_{k}"]=probs[:,k].astype("float32")
    return out.join(pd.DataFrame(columns,index=issued.index))


def margins(f,name):
    return f[f"logistic_{name}_0"]-f[f"logistic_{name}_1"]-f.cost_bps/f.width_bps


def policy_cutoffs(calls):
    choices={}
    for name in FEATURES:
        s=calls.assign(margin=margins(calls,name)).groupby("key").margin.max()
        available=s[np.isfinite(s)]
        if len(available):
            choices[name]={"threshold":float(available.quantile(.75)), "rehearsal_clocks":len(available)}
        else:
            choices[name]={"threshold":None,"rehearsal_clocks":0}
    return choices


def fit():
    p.verify("NATIVE_LOCK.json")
    p.seal("MODEL_DESIGN.json",["PROTOCOL.md","study.py","score.py","watch.py","NATIVE_LOCK.json"],
           before_fits=True,forward_targets_joined=0,sets=FEATURES,methods=list(METHODS),hgb=HGB)
    roster,engines=engine_inventory()
    f=causal_features(roster,engines["primary"])
    earlier=f[f.phase.eq("fit")]
    lab,_=labels(earlier,earlier=True)
    data=earlier.merge(lab,on=KEY,validate="one_to_one")
    label=encode(data["mask"].to_numpy())
    keep=label>=0
    data=data[keep]
    label=label[keep]
    w=p.wave.weights(data.date_id)
    assert len(np.unique(label))==3
    models={m:{} for m in METHODS}
    fits={}
    for name,cols in FEATURES.items():
        log,warning=logit_fit(data,label,cols,w)
        tree=HistGradientBoostingClassifier(**HGB).fit(data[cols],label,sample_weight=w)
        models["logistic"][name]=log
        models["hgb"][name]=tree
        fits[name]={"trained":len(data),"columns":cols,"logistic_iterations":int(log[0].n_iter_[0]),
                    "convergence_warning":warning,"hgb_iterations":int(tree.n_iter_)}
    with (p.ROOT/"MODELS.joblib").open("xb") as fd:
        joblib.dump(models,fd,compress=2)
    gate=call(f[f.phase.eq("gate")],models)
    spec={"fit_rows":len(data),"fit_sessions":int(data.date_id.nunique()),"fit_clocks":int(data.key.nunique()),
          "fit_active_clocks":int(data.loc[data.native_guides.gt(0),"key"].nunique()),
          "class_counts":np.bincount(label,minlength=3).tolist(),"fit_heads":fits,"cutoffs":policy_cutoffs(gate)}
    p.write_json("TRAINING.json",spec)
    p.write_frame("FIT_LABELS.parquet",lab)
    p.seal("FIT_LOCK.json",["MODEL_DESIGN.json","MODELS.joblib","TRAINING.json","FIT_LABELS.parquet"],
           new_forward_target_rows=0)
    print("trained",spec["fit_clocks"],spec["fit_rows"],"graded sides",spec["fit_active_clocks"],"with native C",flush=True)


def issue():
    p.verify("FIT_LOCK.json")
    roster,engines=engine_inventory()
    model=joblib.load(p.ROOT/"MODELS.joblib")
    parts=[]
    out=[]
    for name in ("primary","left36"):
        features=causal_features(roster,engines[name])
        f=features[features.phase.ne("fit")]
        issued=call(f,model)
        issued["window"]=name
        out.append(issued)
        usable=features[["key","phase","market","frame","side","indicator_known","supported_target","native_guides",
                        "root_guides","held_guides","developing_status","right_b","geometry_origin","decision_status"]].copy()
        usable["window"]=name
        parts.append(usable)
    p.write_frame("CALLS.parquet",pd.concat(out,ignore_index=True))
    p.write_frame("STATES.parquet",pd.concat(parts,ignore_index=True))
    p.seal("FORECAST_LOCK.json",["FIT_LOCK.json","CALLS.parquet","STATES.parquet"],new_forward_target_rows=0,
           max_date="2021-12-20")


def grade():
    p.verify("FORECAST_LOCK.json")
    x=p.read_frame("CALLS.parquet").query("window == 'primary'").reset_index(drop=True)
    lab,trace=labels(x,earlier=False)
    p.write_frame("LABELS.parquet",lab)
    p.write_json("QUOTE_TRACE.json",trace)
    p.seal("LABEL_LOCK.json",["FORECAST_LOCK.json","LABELS.parquet","QUOTE_TRACE.json"],reserve_decoded=False)


if __name__=="__main__":
    {"fit":fit,"issue":issue,"grade":grade}[sys.argv[1]]()
