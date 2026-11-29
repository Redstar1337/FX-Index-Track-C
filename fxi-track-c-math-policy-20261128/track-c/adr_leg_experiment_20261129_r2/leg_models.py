"""Train earlier action values, properly separated fill/attainment heads and dynamic distance controls."""
from io import BytesIO
import sys
import leg_sources as s
from leg_watch import MENUS,PRICE,STRUCT
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from numba import njit

OPT=dict(max_iter=45,max_leaf_nodes=7,min_samples_leaf=60,learning_rate=.055,l2_regularization=5.,
         early_stopping=False,random_state=291126)
SCALES=("010","020","025","030","050","common","local","state")
DIR_PERIODS=(2015,2016)


def date_number(v):return int(np.datetime64(str(v),"D").astype(int))


def cutoff(year):
    return date_number(pd.bdate_range(f"{year}-01-01",f"{year}-12-31")[-10].date())


def reading(m,fr):
    f=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet").sort_values("pid").reset_index(drop=True)
    lab=pd.read_parquet(s.ROOT/f"PRIOR_{m}_{fr}.parquet")
    pre=f[f.year<2018].reset_index(drop=True)
    yy={}
    for aid in range(3):
        y=lab[lab.route_id.eq(aid)].set_index("pid").loc[pre.pid].reset_index()
        assert np.array_equal(y.decision,pre.decision)
        yy[aid]=y
    return f,pre,yy


def weighted_median(x,day):
    ix=np.argsort(x,kind="stable")
    _,inverse,counts=np.unique(day,return_inverse=True,return_counts=True)
    w=(1/counts[inverse])[ix]
    return float(x[ix][np.searchsorted(np.cumsum(w),w.sum()/2)])


def distance_map(m,fr,domain):
    f,pre,yy=reading(m,fr)
    y=yy[0];adr=pre[domain].to_numpy()
    values=y.mfe_lo.to_numpy()/adr
    eligible=(pre.date_id.to_numpy()<cutoff(2016))&y.status.eq(1).to_numpy()&np.isfinite(y.mfe_hi)&(values>0)&np.isfinite(values)
    target=pre[eligible]
    days=target.date_id.to_numpy()
    groups=len(np.unique(days))
    if groups<20:return {"days":groups,"supported":False}
    local=weighted_median(values[eligible],days)
    low=float(target.vol60.median())
    early=target.time_frac.to_numpy()<.5
    quiet=target.vol60.to_numpy()<=low
    labels=2*early.astype(int)+quiet.astype(int)
    bins=[]
    for label in range(4):
        mask=labels==label
        nd=len(np.unique(days[mask]))
        val=weighted_median(values[eligible][mask],days[mask]) if nd>=10 else local
        bins.append(float((nd*val+30*local)/(nd+30)))
    return dict(days=groups,supported=True,local=local,vol_cut=low,bins=bins)


def scales():
    s.verify("DATA_CODE.json")
    records={}
    for m in s.MARKETS:
        s.verify(f"PRIOR_SEAL_{m}.json")
        for fr in s.FRAMES:
            for dom in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):
                records[f"{m}_{fr}_{dom}"]=distance_map(m,fr,dom)
    common=float(np.median([v["local"] for k,v in records.items() if k.endswith("_adr") and v["supported"]]))
    s.save(s.ROOT/"SCALE_MAP.json",dict(common=common,cells=records,fit_end_exclusive=cutoff(2016)))


def threshold(f,tag,mapping,common):
    if tag=="clean025":return np.full(len(f),.25)
    if tag in SCALES[:5]:return np.full(len(f),int(tag)/100.)
    if tag=="common":return np.full(len(f),common)
    if not mapping["supported"]:return np.full(len(f),np.nan)
    if tag=="local":return np.full(len(f),mapping["local"])
    key=2*(f.time_frac.to_numpy()<.5).astype(int)+(f.vol60.to_numpy()<=mapping["vol_cut"]).astype(int)
    return np.array(mapping["bins"])[key]


def fill_bounds(lab):
    st=lab.status.to_numpy()
    return np.isin(st,[1,2]).astype(float),(st!=0).astype(float)


def labels_for(lab,adr,distance,conditional,clean=False):
    st=lab.status.to_numpy()
    filled=np.isin(st,[1,2]);nofill=st==0
    target=adr*distance
    lo=np.where(filled,(lab.mfe_lo.to_numpy()>=target),False).astype(float)
    hi=np.where(nofill,False,np.where(filled,lab.mfe_hi.to_numpy()>=target,True)).astype(float)
    admissible=np.isfinite(target) & ((filled) if conditional else np.ones(len(st),bool))
    if clean:
        ruler=np.where(np.isfinite(lab.adr),lab.adr,lab.bid_only)
        admissible &= np.isclose(adr,ruler,rtol=1e-10,atol=1e-12)
        lo=np.where(filled,lab.clean_lo_025.to_numpy(),0.)
        hi=np.where(nofill,0.,np.where(filled,lab.clean_hi_025.to_numpy(),1.))
    return lo,hi,admissible


def regression(x,y):
    good=np.isfinite(y)
    if good.sum()<60:
        return float(np.mean(y[good])) if good.any() else 0.
    return HistGradientBoostingRegressor(**OPT).fit(x[good],y[good])


def regr_predict(model,x):
    return np.full(len(x),model) if isinstance(model,float) else model.predict(x)


def action_heads(f,yy,mask):
    trained={}
    for name,cols in MENUS.items():
        x=f.loc[mask,cols].to_numpy(float)
        for aid in range(3):
            trained[name,aid]=regression(x,yy[aid].net.to_numpy()[mask])
    return trained


def action_calls(f,model):
    out=f[["pid","decision","date_id","year","open_minute","close_minute","side","time_frac","adr","strict","bid_only"]].copy()
    for name,cols in MENUS.items():
        x=f[cols].to_numpy(float)
        v=np.column_stack([regr_predict(model[name,a],x) for a in range(3)])
        for a,route in enumerate(s.ROUTES):out[name+"."+route]=v[:,a]
        out[name]=np.where(v.max(axis=1)>0,v.argmax(axis=1),-1).astype("int8")
    return out


def binary_head(x,y,days):
    if not len(y):return (None,None,None,np.nan,0,0,0)
    base=float((y.sum()+.5)/(len(y)+1))
    nd=len(np.unique(days))
    if nd<20 or min(y.sum(),len(y)-y.sum())<5:
        return (None,None,None,base,len(y),nd,int(y.sum()))
    mu=np.nanmean(x,axis=0);mu=np.nan_to_num(mu)
    sd=np.nanstd(x,axis=0);sd=np.where(np.isfinite(sd)&(sd>1e-8),sd,1.)
    z=np.clip(np.nan_to_num((x-mu)/sd),-7,7)
    clf=LogisticRegression(C=1/(.025*len(y)),solver="lbfgs",max_iter=200,tol=1e-7).fit(z,y.astype(int))
    return (clf,mu,sd,base,len(y),nd,int(y.sum()))


def binary_predict(model,x):
    clf,mu,sd,p,n,_,_=model
    if clf is None:return np.full(len(x),p)
    z=np.clip(np.nan_to_num((x-mu)/sd),-7,7)
    return np.clip((n*clf.predict_proba(z)[:,1]+.5)/(n+1),1e-8,1-1e-8)


@njit
def monotone(rows):
    result=rows.copy()
    for i in range(len(rows)):
        if not np.isfinite(rows[i]).all():continue
        means=np.empty(5);weights=np.empty(5,np.int64);n=0
        for value in rows[i]:
            means[n]=value;weights[n]=1;n+=1
            while n>1 and means[n-2]<means[n-1]:
                w=weights[n-2]+weights[n-1]
                means[n-2]=(means[n-2]*weights[n-2]+means[n-1]*weights[n-1])/w
                weights[n-2]=w;n-=1
        j=0
        for k in range(n):
            for _ in range(weights[k]):result[i,j]=means[k];j+=1
    return result


def fit_probabilities(m,fr,pre,f,yy,mask):
    maps=s.load(s.ROOT/"SCALE_MAP.json")
    fitted={};metadata=[]
    for dom in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):
        mapping=maps["cells"][f"{m}_{fr}_{dom}"]
        out={"pid":f.pid.to_numpy()}
        for aid,route in enumerate(s.ROUTES):
            lab=yy[aid]
            for tag in ("fill",*SCALES,"clean025"):
                tr_distance=threshold(pre,tag,mapping,maps["common"]) if tag!="fill" else None
                for cond in (("joint",) if tag=="fill" else ("joint","conditional")):
                    if tag=="fill":
                        lo,hi=fill_bounds(lab);eligible=np.ones(len(pre),bool)
                    else:
                        lo,hi,eligible=labels_for(lab,pre[dom].to_numpy(),tr_distance,cond=="conditional",tag=="clean025")
                    keep=mask&eligible&(lo==hi)
                    for arm,cols in (("price",PRICE),("structure",STRUCT)):
                        key=".".join((route,tag,cond,arm))
                        model=binary_head(pre.loc[keep,cols].to_numpy(float),lo[keep],pre.loc[keep,"date_id"].to_numpy())
                        out[key]=binary_predict(model,f[cols].to_numpy(float))
                        if tag!="fill":out[key][~np.isfinite(f[dom].to_numpy())]=np.nan
                        fitted[(dom,key)]=model
                        metadata.append(dict(domain=dom,route=route,tag=tag,condition=cond,arm=arm,
                            trained=model[0] is not None,n=model[4],days=model[5],positives=model[6],
                            ambiguous_or_unavailable=int((mask&eligible&(lo!=hi)).sum()),climatology=model[3]))
        for route in s.ROUTES:
            for arm in ("price","structure"):
                fill=out[".".join((route,"fill","joint",arm))]
                for cond in ("conditional","joint"):
                    keys=[".".join((route,k,cond,arm)) for k in SCALES[:5]]
                    fixed=monotone(np.column_stack([out[k] for k in keys]))
                    for j,k in enumerate(keys):out[k]=fixed[:,j]
                    if cond=="joint":
                        for tag in (*SCALES,"clean025"):
                            key=".".join((route,tag,cond,arm))
                            out[key]=np.minimum(out[key],fill)
                    clean_key=".".join((route,"clean025",cond,arm))
                    out[clean_key]=np.minimum(out[clean_key],out[".".join((route,"025",cond,arm))])
        s.save_frame(s.ROOT/f"PCALL_{m}_{fr}_{dom}.parquet",pd.DataFrame(out))
    s.save_csv(s.ROOT/f"PROB_FITS_{m}_{fr}.csv",pd.DataFrame(metadata))
    return fitted


def fit(m,fr):
    s.verify("MODEL_CODE.json")
    f,prior,yy=reading(m,fr)
    train=(prior.date_id<cutoff(2016)).to_numpy()
    core=action_heads(prior,yy,train)
    target=f[f.year.ge(2017)].reset_index(drop=True)
    forecasts=action_calls(target,core)
    s.save_frame(s.ROOT/f"CALL_{m}_{fr}.parquet",forecasts)
    earlier=[]
    for yr in DIR_PERIODS:
        tr=prior.date_id.lt(cutoff(yr-1)).to_numpy()
        te=prior.year.eq(yr)&prior.date_id.lt(cutoff(yr))
        heads=action_heads(prior,yy,tr)
        earlier.append(action_calls(prior[te],heads))
    s.save_frame(s.ROOT/f"OOF_{m}_{fr}.parquet",pd.concat(earlier,ignore_index=True))
    probs=fit_probabilities(m,fr,prior,target,yy,train)
    buf=BytesIO()
    joblib.dump({"values":core,"probabilities":probs},buf,compress=3)
    s.put(s.ROOT/f"FIT_{m}_{fr}.joblib",buf.getvalue())
    print("Fit",m,fr,len(prior[train]),len(target[target.year.ge(2018)]),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="scales":scales()
    elif sys.argv[1]=="code":
        s.seal("MODEL_CODE.json",["DATA_CODE.json","SCALE_MAP.json","MODEL_DETAILS.md","leg_models.py","ledger.py","leg_scores.py","leg_attribution.py","leg_probability.py"],{"forward_outcomes_joined":0})
    else:
        for frame in s.FRAMES:fit(sys.argv[1],frame)
