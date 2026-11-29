"""Matched probability and two-action net-value heads with frozen earlier fits."""
from io import BytesIO

import level_data as d
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OPT=dict(max_iter=40,max_leaf_nodes=7,learning_rate=.07,min_samples_leaf=35,
         l2_regularization=6.,early_stopping=False,random_state=291129)
KEY=d.KEY+["side"]
ID=d.KEY+["family","side"]
CONTEXT=d.PRICE+d.ARCHIVE+d.SHARED
FIELDS={
    "price":d.PRICE,"context":CONTEXT,"continuous":CONTEXT+d.GEOMETRY,
    "named":CONTEXT+d.GEOMETRY+d.DUMMIES,
    "logistic":CONTEXT+d.GEOMETRY+d.DUMMIES,
    "matched":CONTEXT+d.GEOMETRY+d.DUMMIES,
    "shifted":CONTEXT+["shift_"+name for name in d.GEOMETRY]+d.DUMMIES,
}
NET=("price","context","continuous","named","matched","shifted")
OUT_COLS=["entry","eqmask","net","exit_i","stress","entry_status","reason"]


def attach_geometry(x,frame):
    a=x.copy()
    a["known_age"]=np.log1p(np.maximum(a.utc-frame-a.known_at,0.))
    a["when_known_in_bar"]=a.contact_delay/frame
    return a


def form_rows(market,frame,clock,watch):
    real=watch[(watch.variant==0)&(watch.stage<2)&watch.contact.between(1,4)&watch.post_dist.notna()].copy()
    real["focal"]=~real.sort_values(["pre_dist","family","side"],kind="stable").duplicated(d.KEY)
    here=real.merge(clock,on=d.KEY+["year"],validate="many_to_one")
    assert here.priced_prefix.all()
    here=attach_geometry(here,frame)
    here=d.exact_context(here,market,frame)
    for index,name in enumerate(d.DUMMIES):
        here[name]=here.family.eq(index).astype("int8")
    shift=watch[(watch.variant!=0)&(watch.stage<2)].merge(clock[d.KEY+["utc"]],on=d.KEY,validate="many_to_one")
    shift=attach_geometry(shift,frame)
    assert (shift.known_at<=shift.utc-frame).all() and (here.known_at<=here.utc-frame).all()
    shift=shift[ID+["variant","line","contact_delay"]+d.GEOMETRY]
    shift=shift.rename(columns={k:"shift_"+k for k in ["variant","line","contact_delay",*d.GEOMETRY]})
    match=here.loc[:,ID+["pre_dist"]].merge(shift,on=ID,validate="one_to_many")
    match["distance_delta"]=(match.pre_dist-match.shift_pre_dist).abs()
    match=match[match.distance_delta<=.08+1e-12].sort_values(["distance_delta","shift_variant"],kind="stable")
    match=match.drop_duplicates(ID).drop(columns="pre_dist")
    out=here.merge(match,on=ID,how="left",validate="one_to_one")
    out["has_match"]=out.shift_variant.notna()
    out["strict_match"]=out.has_match&out.shift_contact.between(1,4)&out.shift_stage.eq(out.stage)
    out["touch_minute_utc"]=out.utc-frame+out.contact_delay
    out["exact_line_minute_utc"]=out.utc-frame+out.actual_level_delay
    assert out.touch_minute_utc.lt(out.utc).all() and out.touch_minute_utc.ge(out.utc-frame).all()
    assert (out.groupby(d.KEY).focal.sum()==1).all()
    return out.sort_values(ID).reset_index(drop=True)


def join_labels(x,labels):
    a=labels[KEY+OUT_COLS]
    y=x.merge(a,on=KEY,how="left",validate="many_to_one")
    alternate=a.copy()
    alternate["side"] *= -1
    alternate=alternate.rename(columns={k:f"fade_{k}" for k in OUT_COLS})
    return y.merge(alternate,on=KEY,how="left",validate="many_to_one")


def probability(train,fields,algo):
    q=train[train.eqmask.isin([1,2,4]) & train.entry.notna()]
    y=q.eqmask.map({1:0,2:1,4:2}).to_numpy()
    info={"rows":len(q),"fields":fields,"family":algo,"n_dates":int(q.date_id.nunique()),
          "counts":[int((y==j).sum()) for j in range(3)],
          "feature_nonmissing":{f:int(q[f].notna().sum()) for f in fields}}
    if len(q)<60 or len(np.unique(y))<2:
        return None,info
    data=q[fields].to_numpy(dtype=np.float32)
    w=d.c.weights(q.date_id)
    if algo=="logistic":
        model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                            StandardScaler(),LogisticRegression(C=.25,max_iter=500))
        model.fit(data,y,logisticregression__sample_weight=w)
    else:
        model=HistGradientBoostingClassifier(**OPT).fit(data,y,sample_weight=w)
    return model,info


def payoff(q,fields,target):
    g=q[q[target].notna()]
    count={"rows":len(g),"fields":fields,"n_dates":int(g.date_id.nunique()),
           "target":target,"feature_nonmissing":{f:int(g[f].notna().sum()) for f in fields}}
    if len(g)<60:
        return None,count
    model=HistGradientBoostingRegressor(**OPT).fit(g[fields].to_numpy(np.float32),g[target].to_numpy(float),
                                                 sample_weight=d.c.weights(g.date_id))
    return model,count


def issue_p(test,fields,model,mask):
    out=np.full((len(test),3),np.nan)
    if model is not None and mask.any():
        pred=model.predict_proba(test.loc[mask,fields].to_numpy(np.float32))
        cast=np.zeros((len(pred),3))
        cast[:,model.classes_]=pred
        out[mask]=cast
    return out


def issue_v(test,fields,model,mask):
    out=np.full(len(test),np.nan)
    if model is not None and mask.any():
        out[mask]=model.predict(test.loc[mask,fields].to_numpy(np.float32))
    return out


def eval_dates(x):
    return (x.year>=2018)|((x.year==2017)&(x.date_id<d.c.cutoff(2017)))


def all_close(clock,early):
    ix=clock.index.repeat(2)
    a=clock.loc[ix].reset_index(drop=True)
    a["side"]=np.tile([1,-1],len(clock))
    train=a[a.date_id.lt(d.c.cutoff(2016))&a.priced_prefix].merge(early,on=KEY,validate="one_to_one")
    test=a.loc[eval_dates(a)].copy().reset_index(drop=True)
    eligible=test.priced_prefix.to_numpy()
    hgb,n1=probability(train,d.PRICE,"hgb")
    alt,n2=payoff(train,d.PRICE,"net")
    p=issue_p(test,d.PRICE,hgb,eligible)
    cover=test[KEY+["year","utc","flat","priced_prefix"]].copy()
    cover[["all_p0","all_p1","all_p2"]]=p
    cover["all_v"]=issue_v(test,d.PRICE,alt,eligible)
    return cover,{"all":hgb,"all_net":alt},{"all":n1,"all_net":n2}


def forecast_cell(market,frame):
    d.verify(f"PREFIX_{market}.json")
    name=f"{market}_{frame}"
    clock=d.load(f"CLOCKS_{name}.parquet")
    watch=d.load(f"WATCHES_{name}.parquet")
    early=d.load(f"EARLIER_{name}.parquet")
    t=form_rows(market,frame,clock,watch)
    q=join_labels(t[t.date_id.lt(d.c.cutoff(2016))],early)
    assert (q.date_id<d.c.cutoff(2016)).all()
    test=t[eval_dates(t)].reset_index(drop=True)
    keep=ID+["year","utc","flat","focal","stage","contact","pre_dist","post_dist","line","known_at",
             "has_match","strict_match","distance_delta","shift_pre_dist","shift_contact","shift_stage",
             "shift_line","touch_minute_utc","exact_line_minute_utc","archive_available"]
    out=test[keep].copy()
    notes,models={},{}
    for arm,fields in FIELDS.items():
        match_only=arm in ("matched","shifted")
        fit=q[q.has_match] if match_only else q
        use=test.has_match if match_only else np.ones(len(test),bool)
        models[arm],notes[arm]=probability(fit,fields,"logistic" if arm=="logistic" else "hgb")
        out[[f"{arm}_p{i}" for i in range(3)]]=issue_p(test,fields,models[arm],use)
        if arm in NET:
            for code,target in (("toward","net"),("fade","fade_net")):
                alias=f"{arm}_{code}"
                models[alias],notes[alias]=payoff(fit[fit.focal],fields,target)
                out[f"{alias}_v"]=issue_v(test,fields,models[alias],use&test.focal)
    written=[]
    if frame==15:
        all_,fits,counts=all_close(clock,early)
        models.update(fits);notes.update(counts)
        out=out.merge(all_[KEY+["all_p0","all_p1","all_p2","all_v"]],on=KEY,validate="many_to_one")
        flip=all_[KEY+["all_v"]].copy()
        flip.side *= -1
        out=out.merge(flip.rename(columns={"all_v":"all_fade_v"}),on=KEY,validate="many_to_one")
        out=out.rename(columns={"all_v":"all_toward_v"})
        file=f"ALL_{name}.parquet";d.save(file,all_);written.append(file)
    file=f"CALLS_{name}.parquet";d.save(file,out);written.append(file)
    file=f"MODELS_{name}.joblib";stream=BytesIO();joblib.dump(models,stream,compress=3)
    d.c.put(d.ROOT/file,stream.getvalue());written.append(file)
    d.seal(f"ISSUED_{name}.json",written,fits=notes,maturity_before=d.c.cutoff(2016),
           forecast_outcome_reads=0,real_calls=len(out),same_clock_match_calls=int(out.has_match.sum()),
           exact_both_visit_and_rearmed_class=int(out.strict_match.sum()))
    print("issued",market,frame,len(out),int(out.has_match.sum()),flush=True)
