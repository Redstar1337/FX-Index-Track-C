"""Earlier-only route value and fill-probability fits with frozen controls."""
from io import BytesIO
import joblib
import numpy as np
import pandas as pd
import route_input as d
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OPTS=dict(max_iter=56,max_leaf_nodes=7,learning_rate=.06,min_samples_leaf=40,l2_regularization=7.,
          early_stopping=False,random_state=291129)
RA=("cross","post","cash")
POLICIES=("cash","cross","post","best_fixed","best_physical","direct","same_mix","ridge",
          "hurdle","forced","forced_mix")


def fit_value(q,columns,target,algo):
    x=q[q[target].notna()]
    assert len(x)>=60
    values=x[columns].to_numpy(np.float32)
    r=x[target].to_numpy(float)
    weight=d.c.weights(x.date_id)
    if algo=="ridge":
        est=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                          StandardScaler(),Ridge(alpha=80.))
        est.fit(values,r,ridge__sample_weight=weight)
    else:
        est=HistGradientBoostingRegressor(**OPTS).fit(values,r,sample_weight=weight)
    note={"rows":len(x),"sessions":int(x.date_id.nunique()),"target":target,"fields":columns,
          "earliest_session":int(x.date_id.min()),"latest_maturity_minute":int(x.expiry.max()),
          "observed_feature_rows":{k:int(x[k].notna().sum()) for k in columns}}
    return est,note


def fit_fill(q):
    known=q[q.post_fill_min.eq(q.post_fill_max)]
    assert len(known)>60
    y=known.post_fill_min.to_numpy()
    note={"rows":len(known),"sessions":int(known.date_id.nunique()),"known_fills":int(y.sum()),
          "latest_maturity_minute":int(known.expiry.max()),"fields":d.FULL}
    if len(np.unique(y))==1:
        return float(y[0]),note
    x=known[d.FULL].to_numpy(np.float32)
    return HistGradientBoostingClassifier(**OPTS).fit(x,y,sample_weight=d.c.weights(known.date_id)),note


def choices(cross,post,force=False,tie="cash"):
    decision=np.full(len(cross),"cash",dtype="<U5")
    if force:
        allowed=np.isfinite(cross)&np.isfinite(post)
        decision[allowed&(cross==post)]=tie
        decision[allowed&(cross>post)]="cross"
        decision[allowed&(post>cross)]="post"
    else:
        decision[cross>np.maximum(0.,post)]="cross"
        decision[post>np.maximum(0.,cross)]="post"
    return decision


def cut_by_old(value,threshold):
    return np.where(value.isna(),-1,np.where(value>threshold,1,0))


def same_mix(rows,out,which,seed):
    rng=np.random.default_rng(seed)
    value=rows[which].to_numpy().copy()
    for _,x in rows.groupby(["phase","roster","side","slot","wide","fast","candidate"],sort=True):
        y=x.index.to_numpy(int)
        value[y]=rng.permutation(value[y])
        assert sorted(value[y])==sorted(rows.loc[y,which].tolist())
    rows[out]=value


def fit_and_issue():
    d.verify("WATCH_LOCK.json");d.verify("EARLIER_MARKED.json")
    roster=d.read("ROSTERS.parquet")
    watch=d.read("WATCHES.parquet")
    broad=roster[roster.phase.eq("fit")&roster.roster.eq("broad")].watch_id
    train=watch[watch.watch_id.isin(broad)].merge(d.read("EARLIER_OUTCOMES.parquet"),on="watch_id",validate="one_to_one")
    assert len(train)==len(broad)
    assert (train.entry_fit_end_year<train.year).all() and train.expiry.max()<d.c.cutoff(2016)*1440
    common=train.dropna(subset=["cross_lo","post_lo"])
    averages={k:float(common[k+"_lo"].groupby(common.date_id).mean().mean()) for k in ("cross","post")}
    averages["cash"]=0.
    best=max(("cash","cross","post"),key=averages.get)
    physical=max(("cross","post"),key=averages.get)
    earlier=train[train.candidate]
    models,notes={},{}
    for route in ("cross","post"):
        for model,features in (("hgb",d.FULL),("ridge",d.FILL_FEATURES)):
            alias=f"{model}_{route}"
            models[alias],notes[alias]=fit_value(earlier,features,route+"_lo",model)
    models["post_fill"],notes["post_fill"]=fit_fill(earlier)
    models["post_given_fill"],notes["post_given_fill"]=fit_value(earlier[earlier.post_fill_min.eq(1)],d.FULL,"post_lo","hgb")
    test=watch[watch.phase.ne("fit")].reset_index(drop=True)
    on=test.candidate.to_numpy()
    p=np.full(len(test),np.nan)
    val=np.full(len(test),np.nan)
    real=test.loc[on,d.FULL].to_numpy(np.float32)
    model=models["post_fill"]
    p[on]=model if np.isscalar(model) else model.predict_proba(real)[:,1]
    val[on]=models["post_given_fill"].predict(real)
    call=test[["watch_id","candidate","side","slot","year","phase","date_id","t","utc","flat_utc"]].copy()
    call["wide"]=cut_by_old(test.spread_risk,earlier.spread_risk.median())
    call["fast"]=cut_by_old(test.rv60,earlier.rv60.median())
    call["post_fill_probability"]=p
    call["post_conditional_net_value"]=val
    call["hurdle_post"]=p*val
    for route in ("cross","post"):
        for model,features in (("hgb",d.FULL),("ridge",d.FILL_FEATURES)):
            alias=f"{model}_{route}"
            v=np.full(len(test),np.nan)
            v[on]=models[alias].predict(test.loc[on,features].to_numpy(np.float32))
            call[alias]=v
    call["direct"]=choices(call.hgb_cross,call.hgb_post)
    call["ridge"]=choices(call.ridge_cross,call.ridge_post)
    call["hurdle"]=choices(call.hgb_cross,call.hurdle_post)
    call["forced"]=choices(call.hgb_cross,call.hgb_post,True,physical)
    for alias,name in (("cross","cross"),("post","post"),("cash","cash"),("best_fixed",best),("best_physical",physical)):
        call[alias]=np.where(on,name,"cash")
    issue=roster[roster.phase.ne("fit")][["roster","watch_id"]].merge(call,on="watch_id",validate="many_to_one")
    issue=issue.sort_values(["phase","roster","date_id","t"]).reset_index(drop=True)
    same_mix(issue,"same_mix","direct",291129)
    same_mix(issue,"forced_mix","forced",291130)
    assert all(issue.loc[~issue.candidate,key].eq("cash").all() for key in POLICIES)
    d.save("ISSUED_CALLS.parquet",issue)
    stream=BytesIO()
    joblib.dump(models,stream,compress=3)
    d.c.put(d.ROOT/"ROUTE_MODELS.joblib",stream.getvalue())
    d.obj("MODEL_FITS.json",{"label":"pessimistic quote-supported lower net", "fit_cutoff":d.c.cutoff(2016),
                             "training_candidate_probes":len(earlier),"training_original_probes":len(train),
                             "training_common_bounded":len(common),"earlier_known_bps":averages,
                             "earlier_best_fixed":best,"earlier_best_physical":physical,"estimates":notes,
                             "earlier_median_spread_over_risk":float(earlier.spread_risk.median()),
                             "earlier_median_rv60":float(earlier.rv60.median()),"hgb_parameters":OPTS})
    d.seal("FORECAST_LOCK.json",["WATCH_LOCK.json","EARLIER_MARKED.json","ISSUED_CALLS.parquet",
                                "MODEL_FITS.json","ROUTE_MODELS.joblib","route_learning.py"],
           forward_outcome_opens=0, original_issued_calls=len(issue))
    print("route fits",len(earlier),"candidates earlier,",len(issue),"issued watch calls",best,physical,flush=True)
