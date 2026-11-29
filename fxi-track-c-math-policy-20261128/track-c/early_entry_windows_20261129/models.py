"""Frozen 5-minute training and literal transfer of the learned heads to 15 minutes."""
from io import BytesIO
import sys
import common as c
from bar_data import FEATURES, PRICE
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

OPT=dict(max_iter=40,max_leaf_nodes=7,min_samples_leaf=80,learning_rate=.055,l2_regularization=5.,
         early_stopping=False,random_state=291129)


def fit_rows(features,labels):
    table=features.merge(labels,on=c.KEY,validate="one_to_one")
    return table[table.seen & table.adr.notna() & (table.date_id<c.cutoff(2016))].reset_index(drop=True)


def weights(frame):
    weight=1/frame.groupby("date_id",sort=False).date_id.transform("size").to_numpy()
    return weight/weight.mean()


def train(m):
    f=pd.read_parquet(c.ROOT/f"FEATURES_{m}_5.parquet")
    y=pd.read_parquet(c.ROOT/f"PRIOR_{m}_5.parquet",columns=c.KEY+["net","lo25","hi25"])
    tr=fit_rows(f[f.year<=2016],y)
    gain=tr[tr.net.notna()]; valid=tr[tr.lo25.eq(tr.hi25)&tr.lo25.notna()]
    w_ev=weights(gain);w_p=weights(valid)
    rate=float(np.average(valid.lo25,weights=w_p))
    risk=(tr.risk_bps/tr.adr_bps).to_numpy()
    edges=np.quantile(risk,[0,.01,.1,.2,.3,.4,.5,.6,.7,.8,.9,.99,1]).tolist()
    info=dict(market=m,rate=rate,training_last_session=str(pd.to_datetime(tr.date_id.max(),unit="D").date()),
              sessions=int(tr.date_id.nunique()),qualified_rows=len(tr),priced_or_nonfill=len(gain),
              decided_clean=len(valid),positives=int(valid.lo25.sum()),risk_quantiles=edges)
    heads={}
    for name,cols in (("price",PRICE),("full",FEATURES)):
        regr=HistGradientBoostingRegressor(**OPT).fit(gain[cols],gain.net,sample_weight=w_ev)
        prob=HistGradientBoostingClassifier(**OPT).fit(valid[cols],valid.lo25.astype(int),sample_weight=w_p)
        heads[name]=(regr,prob)
    buffer=BytesIO()
    joblib.dump(heads,buffer,compress=3)
    c.put(c.ROOT/f"FIT_{m}.joblib",buffer.getvalue())
    c.save(c.ROOT/f"FIT_{m}.json",info)
    return heads,info


def actions(v,p,eligible,threshold):
    a=(v>0)&(p>threshold)&eligible[:,None]
    long=a[:,0]&(~a[:,1]|(v[:,0]>v[:,1]))
    short=a[:,1]&(~a[:,0]|(v[:,1]>v[:,0]))
    return long.astype("int8")-short.astype("int8"),a.all(axis=1)


def coin_side(minute,market):
    v=minute.astype("uint64")+np.uint64(291129 if market=="EURUSD" else 291131)
    v=(v^(v>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    v=(v^(v>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return np.where(((v^(v>>np.uint64(31)))&np.uint64(1))==0,1,-1)


def issue(m,fr,heads,info):
    f=pd.read_parquet(c.ROOT/f"FEATURES_{m}_{fr}.parquet")
    long=f.iloc[::2].reset_index(drop=True);short=f.iloc[1::2].reset_index(drop=True)
    np.testing.assert_array_equal(long[["date_id","t"]],short[["date_id","t"]])
    assert long.side.eq(1).all() and short.side.eq(-1).all()
    out=long[["date_id","year","t","seen","adr"]].copy()
    outs=long.old_same_break.astype(int)-short.old_same_break.astype(int)
    out["break_side"]=outs.to_numpy()
    out["risk_long"]=long.risk_bps/long.adr_bps;out["risk_short"]=short.risk_bps/short.adr_bps
    active=(out.seen&out.adr.notna()).to_numpy()
    usable=np.repeat(active,2)
    for name,cols in (("price",PRICE),("full",FEATURES)):
        reg,cls=heads[name]
        v=np.full(len(f),np.nan);p=np.full(len(f),np.nan)
        v[usable]=reg.predict(f.loc[usable,cols]);p[usable]=cls.predict_proba(f.loc[usable,cols])[:,1]
        v=v.reshape(-1,2);p=p.reshape(-1,2)
        for j,side in enumerate(("long","short")):
            out[f"{name}_net_{side}"]=v[:,j];out[f"{name}_p_{side}"]=p[:,j]
        act,both=actions(v,p,active,info["rate"])
        out[name]=act;out[name+"_both"]=both
        if name=="full":
            out["value_only"]=actions(v,np.ones_like(p),active,0.)[0]
    days=c.roster(m).set_index("date_id")
    clock=out.date_id.map(days.open_minute).to_numpy("int64")+out.t.to_numpy("int64")
    out["restricted"]=np.where(out.break_side.ne(0),out.full,0).astype("int8")
    out["coin"]=np.where(out.full.ne(0),coin_side(clock,m),0).astype("int8")
    c.save_frame(c.ROOT/f"CALLS_{m}_{fr}.parquet",out)
    rows=[]
    for phase,mask in (("train",out.date_id<c.cutoff(2016)),("gate",(out.year==2017)&(out.date_id<c.cutoff(2017))),
                       ("forward",out.year>=2018)):
        sub=out[mask]
        rs=sub[["risk_long","risk_short"]].to_numpy().ravel();rs=rs[np.isfinite(rs)]
        ed=info["risk_quantiles"]
        rows.append(dict(market=m,frame=fr,phase=phase,clocks=len(sub),scorable=int((sub.seen&sub.adr.notna()).sum()),
                         full_intents=int(sub.full.ne(0).sum()),both_qualified=int(sub.full_both.sum()),
                         risk_sides=len(rs),outside_1_99=float(np.mean((rs<ed[1])|(rs>ed[-2]))),
                         outside_min_max=float(np.mean((rs<ed[0])|(rs>ed[-1])))))
    c.save_csv(c.ROOT/f"PARTICIPATION_{m}_{fr}.csv",pd.DataFrame(rows))


def run(m):
    c.verify("MODEL_DESIGN.json")
    c.verify(f"FEATURES_SEAL_{m}.json");c.verify(f"PRIOR_SEAL_{m}.json")
    heads,info=train(m)
    for fr in c.FRAMES: issue(m,fr,heads,info)
    files=[f"FIT_{m}.json",f"FIT_{m}.joblib"]+[f"{prefix}_{m}_{fr}.{suffix}" for fr in c.FRAMES for prefix,suffix in
          (("CALLS","parquet"),("PARTICIPATION","csv"))]
    c.seal(f"CALL_SEAL_{m}.json",files,models_from_frame=5,forward_outcomes_joined=0)
    print(m,info,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="register":
        c.seal("MODEL_DESIGN.json",["INPUTS.json","DESIGN_DECISIONS.md","REVIEW_DESIGN.json","OPUS_DESIGN.txt","models.py","windows.py"],
               knobs=OPT,forward_outcomes_joined=0)
    else:run(sys.argv[1])
