"""Causal first-visit donor controls and frozen matched probability calls."""
from io import BytesIO
import sys

import repeat_data as d
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

TRAIN = int(pd.Timestamp("2016-12-19").value//60_000_000_000)
GATE = int(pd.Timestamp("2017-12-18").value//60_000_000_000)
ARMS = tuple(d.ADDS)
FAMS = ("linear","hgb")
SHIFT = ("line_real","line_shift")
FKEY = ["view","frame","mode","date_id","family","t2"]
DONOR_DIST = ("pre1","p1","rv1","time1")
DONOR_SCALE = np.array([.10,.10,.10,.20])
OPTS = dict(max_iter=24,max_leaf_nodes=6,min_samples_leaf=15,l2_regularization=5.,
            learning_rate=.075,early_stopping=False,random_state=291120)


def donors(f):
    x = f.copy()
    x["donor_id"] = -1
    x["donor_m1"] = np.nan
    x["donor_distance"] = np.nan
    x["donor_week"] = np.nan
    x["donor_first_minute"] = np.nan
    for _, g in x.groupby(["view","frame","mode","direction","week_level","warm"],sort=False):
        pool = g[g.mature_minute.lt(TRAIN)].sort_values(["week_id","first_minute","eid"])
        if pool.empty:
            continue
        features = pool[list(DONOR_DIST)].to_numpy()/DONOR_SCALE
        dates = pool.week_id.to_numpy()
        coords = g[list(DONOR_DIST)].to_numpy()/DONOR_SCALE
        bounds = np.searchsorted(dates,g.week_id.to_numpy(),side="left")
        bank = pool[["eid","m1","week_id","first_minute"]].to_numpy()
        for i,j in enumerate(bounds):
            if j==0:
                continue
            left = max(0,j-256)
            k = ((features[left:j]-coords[i])**2).sum(axis=1)
            winner = int(np.argmin(k))
            v = bank[left+winner]
            x.loc[g.index[i],["donor_id","donor_m1","donor_distance","donor_week","donor_first_minute"]] = [
                int(v[0]),v[1],float(np.sqrt(k[winner])),v[2],v[3]]
    x["donor_delta"] = x.m2-x.donor_m1
    x["donor_flag"] = (x.m2.gt(0) & x.m2.gt(x.donor_m1) & x.p2.lt(x.p1)).where(x.donor_m1.notna())
    have = x.donor_id.ge(0)
    assert x.loc[have,"donor_week"].lt(x.loc[have,"week_id"]).all()
    assert x.loc[have,"donor_first_minute"].lt(x.loc[have,"first_minute"]).all()
    return x


def shift_map(real, full):
    cols = ["eid","shift","t1","pre1","pre2"]
    match = real[FKEY+cols].merge(full.loc[full["shift"].ne(0),FKEY+cols],on=FKEY,
                                 suffixes=("_real","_placebo"),validate="one_to_many")
    e1 = (match.pre1_real-match.pre1_placebo).abs()
    e2 = (match.pre2_real-match.pre2_placebo).abs()
    dt = (match.t1_real-match.t1_placebo).abs()
    h = match[e1.le(.04+1e-10)&e2.le(.04+1e-10)&dt.le(30)].copy()
    h["distance"] = (e1+e2).loc[h.index]
    h = h.sort_values(["eid_real","distance","shift_placebo"]).drop_duplicates("eid_real")
    return h.set_index("eid_real")[["eid_placebo","distance","shift_placebo"]]


def target(mask):
    return np.where(mask==1,0,np.where(mask==2,1,np.where(mask==4,2,-1)))


def build_x(g,arm):
    columns = d.PRICE+d.ADDS[arm]
    block = g[columns].to_numpy("float64")
    return np.where(np.isfinite(block),block,np.nan)


def train(X,y,w,kind):
    params = None
    if kind=="linear":
        med = pd.DataFrame(X).median().fillna(0).to_numpy()
        b = np.where(np.isnan(X),med,X)
        scale = b.std(axis=0)
        params = med,b.mean(axis=0),np.where(scale>1e-10,scale,1.)
        X = normal(X,params)
        est = LogisticRegression(C=.25,max_iter=350)
    else:
        est = HistGradientBoostingClassifier(**OPTS)
    return est.fit(X,y,sample_weight=w),params


def normal(X,params):
    med,mean,scale = params
    missing = np.isnan(X)
    b = np.where(missing,med,X)
    return np.column_stack(((b-mean)/scale,missing))


def probabilities(z,X):
    obj,params = z
    p = np.zeros((len(X),3))
    if len(X):
        p[:,obj.classes_.astype(int)] = obj.predict_proba(X if params is None else normal(X,params))
    return p


def real_focal(f):
    order = f.sort_values(["date_id","t2","pre2","family","eid"])
    return order.drop_duplicates(["date_id","t2"]).eid.to_numpy()


def fit(m):
    d.verify("REGISTRATION.json")
    d.verify(f"FEATURES_{m}.json")
    d.verify(f"MARKS_prior_{m}.json")
    full = d.load(d.ROOT/f"EPISODES_{m}.parquet")
    real = donors(full[full["shift"].eq(0)].reset_index(drop=True))
    rid = shift_map(real,full)
    real["shift_eid"] = real.eid.map(rid.eid_placebo)
    real["shift_match_err"] = real.eid.map(rid.distance)
    rel = full.set_index("eid")
    label = d.load(d.ROOT/f"MARKS_prior_{m}.parquet",columns=d.KEY+["eqmask"])
    f = real.merge(label,on=d.KEY,how="left",validate="one_to_one")
    assert f.loc[f.year.ge(2018),"eqmask"].isna().all()
    status = ["view","frame","mode","date_id","year","week_id","family","direction","t1","t2","decision_minute",
              "mature_minute","flag","warm","warm_session","post_gap","through_close","penetration_wick","pre2",
              "donor_id","donor_flag","donor_distance","shift_eid","project_match","context_match","vol_activity2"]
    models, notes, call = {},[],[]
    for (view,frame,mode), g in f.groupby(["view","frame","mode"],sort=False):
        test = g[g.year.ge(2017)].copy()
        out = test.loc[test.year.ge(2018),d.KEY+status].copy()
        gate_clocks = test.year.eq(2017) & test.mature_minute.lt(GATE)
        last = test.year.ge(2018).to_numpy()
        paired = g[g.mature_minute.lt(TRAIN)&g.donor_id.ge(0)&g.eqmask.isin([1,2,4])]
        nearby = g[g.mature_minute.lt(TRAIN)&g.shift_eid.notna()&g.eqmask.isin([1,2,4])]
        main_ok = test.donor_id.ge(0).to_numpy()
        shift_ok = test.shift_eid.notna().to_numpy()
        out["focal"] = out.eid.isin(real_focal(out))
        heads = {}
        for family in FAMS:
            minimum = 30 if family=="linear" else 65
            for arm in (*ARMS,*SHIFT):
                alt = arm in SHIFT
                tr = nearby if alt else paired
                okfit = len(tr)>=minimum and tr.eqmask.nunique()>=2
                q = np.full((len(test),3),np.nan)
                threshold = np.nan
                if okfit:
                    tr_pos = rel.loc[tr.shift_eid.to_numpy("int64")] if arm=="line_shift" else tr
                    keep = shift_ok if alt else main_ok
                    te = test[keep]
                    te_pos = rel.loc[te.shift_eid.to_numpy("int64")] if arm=="line_shift" else te
                    y = target(tr.eqmask.to_numpy())
                    model = train(build_x(tr_pos,"flag" if alt else arm),y,d.wave.weights(tr.date_id),family)
                    models[(view,frame,mode,family,arm)] = model
                    q[keep] = probabilities(model,build_x(te_pos,"flag" if alt else arm))
                    valid = gate_clocks.to_numpy() & np.isfinite(q[:,0])
                    if valid.any():
                        threshold = max(0.,float(np.quantile(q[valid,0]-q[valid,1],.90)))
                tag = f"{family}_{arm}"
                for j in range(3):
                    heads[f"{tag}_{j}"] = q[last,j].astype("float32")
                heads[f"{tag}_action"] = ((q[:,0]-q[:,1])>threshold)[last]
                notes.append({
                    "market":m,"view":view,"frame":frame,"mode":mode,"family":family,"arm":arm,"fit":okfit,
                    "train_rows":len(tr),"train_days":tr.date_id.nunique(),"fit_max_maturity":tr.mature_minute.max(),
                    "gate_days":test.loc[gate_clocks&np.isfinite(q[:,0]),"date_id"].nunique(),"threshold":threshold,
                    "forward_calls":int(np.isfinite(q[last,0]).sum()),
                })
        call.append(pd.concat((out,pd.DataFrame(heads,index=out.index)),axis=1))
        print(view,frame,mode,"train",len(paired),"shift",len(nearby),"forward",len(out),flush=True)
    files = [f"MODELS_{m}.joblib",f"CALLS_{m}.parquet",f"FIT_{m}.csv",f"PAIRS_{m}.parquet"]
    buf = BytesIO()
    joblib.dump(models,buf,compress=3)
    with (d.ROOT/files[0]).open("xb") as w:
        w.write(buf.getbuffer())
    d.write(files[1],pd.concat(call,ignore_index=True))
    d.write(files[2],pd.DataFrame(notes))
    d.write(files[3],real)
    d.seal(f"ISSUED_{m}.json",files,new_forward_labels_joined=0,models=len(models))


def lock():
    names = ["REGISTRATION.json","PREFORWARD_TRANSFER.md","repeat_fit.py","repeat_score.py","TRANSFER_USA500.parquet"]
    for m in d.MARKETS:
        for stem in ("MARKS_prior","FEATURES","ISSUED"):
            file = f"{stem}_{m}.json"
            names.extend([file,*d.verify(file)["files"]])
    d.seal("FORECAST_LOCK.json",names,new_forward_labels_joined=0,reserve="2022-01-01")


def transfer():
    for m in ("USTech","USA500"):
        d.verify(f"ISSUED_{m}.json")
    models = joblib.load(d.ROOT/"MODELS_USTech.joblib")
    bank = pd.read_csv(d.ROOT/"FIT_USTech.csv",float_precision="round_trip").set_index(["frame","mode","family","arm"])
    f = d.load(d.ROOT/"PAIRS_USA500.parquet").query("year >= 2018")
    base = d.load(d.ROOT/"CALLS_USA500.parquet")
    base = base[[k for k in base.columns if not k.startswith(("hgb_","linear_"))]]
    output = []
    for (frame,mode), g in f.groupby(["frame","mode"],sort=False):
        x = g[d.KEY].merge(base,on=d.KEY,validate="one_to_one")
        for family in FAMS:
            for arm in ARMS:
                model = models.get(("USTech",frame,mode,family,arm))
                support = g.donor_id.ge(0).to_numpy() if arm=="swap" else np.ones(len(g),dtype=bool)
                q = np.full((len(g),3),np.nan)
                cut = np.nan
                if model is not None:
                    q[support] = probabilities(model,build_x(g.loc[support],arm))
                    cut = bank.loc[(frame,mode,family,arm),"threshold"]
                for j in range(3):
                    x[f"{family}_{arm}_{j}"] = q[:,j].astype("float32")
                x[f"{family}_{arm}_action"] = (q[:,0]-q[:,1])>cut
        output.append(x)
    d.write("TRANSFER_USA500.parquet",pd.concat(output,ignore_index=True))


if __name__=="__main__":
    match sys.argv[1:]:
        case ["fit",m] if m in d.MARKETS:
            fit(m)
        case ["lock"]:
            lock()
        case ["transfer"]:
            transfer()
        case _:
            raise ValueError("Use fit MARKET or lock")
