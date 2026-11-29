"""Train only on earlier resolved paths; issue fixed three-way, cash and range forecasts."""
import sys
from io import BytesIO
import common as c
import numpy as np
import pandas as pd
import joblib
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor

KEY=["date_id","t","side"]
G=["side","time_frac","left_min","spread_bps","cost_bps","sep_bps","sigma","offset_ratio","vol_ratio","horizon"]
P=G+["return15","return60","vol15"]
S=P+["bar_return","bar_location","risk_bps","range_adr","session_displacement","eff15","eff60","compression","location60","old_same_break"]
R=P+["span_bps","sf_location","risk_bps","bar_location","session_displacement","coverage"]
RM={"rb":R,"r14":R+["used14"],"r10":R+["used10"],"r20":R+["used20"],"rslot":R+["used_slot"]}


def inputs(m,fr):
    original=pd.read_parquet(c.bound(c.EARLY,f"FEATURES_{m}_{fr}.parquet"))
    extra=pd.read_parquet(c.ROOT/f"FEATURES_{m}_{fr}.parquet")
    assert np.array_equal(original[KEY].to_numpy(),extra[KEY].to_numpy())
    return pd.concat([original,extra.drop(columns=KEY+["year"])],axis=1)


def slot_maps(f):
    valid=f[c.periods(f,"fit")&f.seen&f.adr.notna()&f.side.eq(1)].copy()
    valid["slot"]=(valid.time_frac*12).astype(int).clip(0,11)
    vs=valid.groupby("slot").vol60.median()
    q=valid[valid.since_open_complete==1].groupby("slot").span_bps.quantile(.8)
    return {"vol":vs.to_dict(),"range":q.to_dict(),"default_v":float(valid.vol60.median()),
            "default_r":float(valid.span_bps.quantile(.8))}


def derived(f,stats):
    x=f.copy()
    x["slot"]=(x.time_frac.fillna(-1)*12).astype(int).clip(0,11)
    x["horizon"]=np.minimum(60,x.left_min)-1
    x["sigma"]=x.vol60.fillna(x.vol15).fillna(x.slot.map(stats["vol"])).fillna(stats["default_v"]).clip(lower=1e-5)
    x["offset_ratio"]=x.origin_offset/x.sep_bps
    x["vol_ratio"]=x.sigma*np.sqrt(x.horizon.clip(lower=0))/x.sep_bps
    x["used_slot"]=x.span_bps/x.slot.map(stats["range"]).fillna(stats["default_r"]).clip(lower=1e-6)
    return x


def diffusion(f,h=None,drift=False):
    sep=f.sep_bps.to_numpy(float)
    length=2*sep
    horizon=f.horizon.to_numpy() if h is None else np.minimum(h,f.left_min.to_numpy())-1
    z=(1+f.offset_ratio.to_numpy(float))/2
    v=(f.sigma.to_numpy(float)/length)**2*np.maximum(0,horizon)
    outside=(z<=0)|(z>=1)
    z=np.clip(z,0.,1.)
    b=np.zeros(len(f))
    if drift:
        raw=.1*f.return60.fillna(0).to_numpy(float)*horizon/60/length
        b=np.clip(np.divide(raw,v,out=np.zeros_like(v),where=v>0),-1.,1.)
    ultimate=z.copy();nz=np.abs(b)>1e-8
    ultimate[nz]=np.expm1(-2*b[nz]*z[nz])/np.expm1(-2*b[nz])
    up=np.zeros(len(f));dn=np.zeros(len(f))
    normal=(v>=.003)&~outside
    u=z[normal];d=b[normal];q=v[normal]
    rem_up=np.zeros(len(q));rem_dn=np.zeros(len(q))
    for k in range(1,49):
        pi=np.pi*k
        base=2*pi*np.sin(pi*u)/(pi*pi+d*d)*np.exp(-.5*(pi*pi+d*d)*q)
        rem_dn+=base;rem_up+=base*(1 if k%2 else -1)
    up[normal]=ultimate[normal]-np.exp(d*(1-u))*rem_up
    dn[normal]=1-ultimate[normal]-np.exp(-d*u)*rem_dn
    small=(~normal)&~outside
    sd=np.sqrt(np.maximum(v[small],1e-30));m=b[small]*v[small]
    a=1-z[small];l=z[small]
    up[small]=ndtr((m-a)/sd)+np.exp(2*b[small]*a)*ndtr((-m-a)/sd)
    dn[small]=ndtr((-m-l)/sd)+np.exp(-2*b[small]*l)*ndtr((m-l)/sd)
    up[z>=1]=1;dn[z<=0]=1
    prob=np.clip(np.column_stack([up,dn,1-up-dn]),0,1)
    return prob/prob.sum(axis=1,keepdims=True)


def encoded(mask):
    a=np.asarray(mask)
    return np.where(a==1,0,np.where(a==2,1,np.where(a==4,2,-1))).astype(int)


def balanced_fit(x,y,columns,kind):
    y=np.asarray(y);ok=np.isfinite(y)
    if kind=="class":ok &= y>=0
    x=x.loc[ok];y=y[ok]
    if not len(y):return None
    w=c.weights(x.date_id)
    if kind=="class":
        levels=np.unique(y)
        if len(levels)==1:return int(levels[0])
        return HistGradientBoostingClassifier(**c.OPT).fit(x[columns],y.astype(int),sample_weight=w)
    return HistGradientBoostingRegressor(**c.OPT).fit(x[columns],y,sample_weight=w)


def predict_cls(model,f,cols,size):
    out=np.zeros((len(f),size))
    if model is None:return np.full_like(out,np.nan)
    if isinstance(model,(int,np.integer)):out[:,model]=1.
    else:out[:,model.classes_.astype(int)]=model.predict_proba(f[cols])
    return out


def bin_ids(x):
    vol=np.digitize(x.vol_ratio.fillna(0),[.25,.50,.75,1.,1.5,2.,3.])
    spread=np.digitize(x.offset_ratio.fillna(0),[-.4,-.15,-.05,-.015])
    return (vol*5+spread)*3+np.digitize(x.time_frac,[1/3,2/3])


def freq_fit(x):
    y=encoded(x.eqmask);ok=y>=0;z=x.loc[ok];yy=y[ok];w=c.weights(z.date_id)
    base=np.bincount(yy,weights=w,minlength=3);base/=base.sum()
    bins=bin_ids(z)
    counts=np.stack([np.bincount(bins,weights=w*(yy==i),minlength=120) for i in range(3)],axis=1)
    return (counts+40*base)/(counts.sum(axis=1,keepdims=True)+40)


def fit_models(x):
    target=encoded(x.eqmask);out={}
    for name,cols in (("geom",G),("price",P),("full",S)):
        out[name]=balanced_fit(x,target,cols,"class")
        if name!="geom":out[name+"_net"]=balanced_fit(x,x.net,cols,"reg")
    out["freq"]=freq_fit(x)
    same=x[x.since_open_complete.eq(1)&x[["used10","used14","used20"]].notna().all(axis=1)]
    binary=np.where(same.range25==1,1,np.where(same.range25==2,0,-1))
    for name,cols in RM.items():out[name]=balanced_fit(same,binary,cols,"class")
    y=np.where(x.terminal_bps.isna(),-1,np.where(x.terminal_bps>0,0,np.where(x.terminal_bps<0,1,2)))
    for n,cols in (("unsigned",G),("signed",P),("sequence",S)):
        out[n]=balanced_fit(x,y,cols,"class")
        out[n+"_mag"]=balanced_fit(x,x.terminal_abs,cols,"reg")
    rows={"train_rows":len(x),"train_days":int(x.date_id.nunique()),"eq_decided":int((target>=0).sum()),
          "net_decided":int(x.net.notna().sum()),"range_common":len(same),"range_decided":int((binary>=0).sum()),
          "range_days":int(same.date_id.nunique()),"last_train_session":str(pd.to_datetime(x.date_id.max(),unit="D").date())}
    return out,rows


def calls(f,models):
    f=f[f.seen&f.adr.notna()].reset_index(drop=True)
    out=f[KEY+["year","horizon","offset_ratio","vol_ratio","age5","since_open_complete","used14","time_frac"]].copy()
    for name,prob in (("brown",diffusion(f)),("drift",diffusion(f,drift=True)),("freq",models["freq"][bin_ids(f)])):
        for i in range(3):out[f"{name}{i}"]=prob[:,i]
    for name,cols in (("geom",G),("price",P),("full",S),("unsigned",G),("signed",P),("sequence",S)):
        prob=predict_cls(models[name],f,cols,3)
        for i in range(3):out[f"{name}{i}"]=prob[:,i]
        if name in ("price","full"):out[name+"_net"]=models[name+"_net"].predict(f[cols])
        if name in ("unsigned","signed","sequence"):out[name+"_mag"]=models[name+"_mag"].predict(f[cols])
    ok=f.since_open_complete.eq(1)&f[["used10","used14","used20"]].notna().all(axis=1)
    for name,cols in RM.items():
        out[name]=np.nan
        if ok.any():out.loc[ok,name]=predict_cls(models[name],f.loc[ok],cols,2)[:,1]
    return out


def run(m):
    c.verify("MODEL_DESIGN.json");c.verify(f"FEATURES_{m}.json");c.verify(f"PRIOR_{m}.json")
    f5=inputs(m,5);stats=slot_maps(f5);x=derived(f5[c.periods(f5,"fit")&f5.seen&f5.adr.notna()],stats)
    y=pd.read_parquet(c.ROOT/f"PRIOR_{m}_5.parquet")
    x=x.merge(y.drop(columns="year"),on=KEY,validate="one_to_one")
    fit,info=fit_models(x)
    buff=BytesIO();joblib.dump({"fit":fit,"stats":stats},buff,compress=3);c.put(c.ROOT/f"MODELS_{m}.joblib",buff.getvalue())
    c.save(c.ROOT/f"TRAIN_{m}.json",info)
    files=[f"TRAIN_{m}.json",f"MODELS_{m}.joblib"]
    for fr in c.FRAMES:
        f=f5 if fr==5 else inputs(m,fr)
        # Prior clocks for #19 selection calibration can be in-sample diagnostics only; gate/forward are issued by earlier-only heads.
        d=derived(f[f.year>=2017],stats)
        issued=calls(d,fit)
        name=f"CALLS_{m}_{fr}.parquet";c.save_table(name,issued);files.append(name)
    c.seal(f"ISSUED_{m}.json",files,forward_labels_joined=0);print(m,info,flush=True)


if __name__=="__main__":run(sys.argv[1])
