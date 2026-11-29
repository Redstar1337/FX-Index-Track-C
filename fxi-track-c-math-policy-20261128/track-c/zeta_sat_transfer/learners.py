"""Forecast families. All parameters are plain data fitted on the supplied earlier subset."""

from itertools import combinations, permutations, product
import warnings
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, zeta
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from study_data import BASE, BITS, CUES, FREQUENCIES, GATE, SCALE

PATHS=np.array(list(product(range(3),repeat=3)),dtype=int)
PAIRS=list(combinations(range(6),2))
P0=.02


def linear_fit(x,y,kind):
    x,y=np.asarray(x,float),np.asarray(y,float)
    assert len(x) and np.isfinite(x).all() and np.isfinite(y).all()
    mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-10]=1
    xx=np.clip((x-mu)/sd,-8,8)
    if kind=="binary" and len(np.unique(y))==1:
        weights=np.zeros(x.shape[1])
        intercept=np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    elif kind=="binary":
        clf=LogisticRegression(C=1/(P0*len(y)),max_iter=500,solver="lbfgs",tol=1e-9)
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning);clf.fit(xx,y.astype(int))
        weights,intercept=clf.coef_[0],clf.intercept_[0]
    else:
        fit=Ridge(alpha=P0*len(y),solver="svd").fit(xx,y)
        weights,intercept=fit.coef_,fit.intercept_
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=weights.tolist(),a=float(intercept),kind=kind,n=len(y))


def calc(model,x):
    xx=np.clip((np.asarray(x)-model["mu"])/model["sd"],-8,8)
    val=xx@model["w"]+model["a"]
    return expit(val) if model["kind"]=="binary" else val


def extra_cols(spec,kind):
    if spec=="scale": return SCALE
    if spec=="regime": return SCALE+GATE
    if spec in ("base","slot"): return []
    if spec.split("_")[0] not in FREQUENCIES:raise ValueError(f"Unregistered feature specification: {spec}")
    bands=FREQUENCIES[spec.split("_")[0]]
    types=("amp",) if kind=="variance" else ("re","im")
    return [f"{spec.split('_')[0]}_{role}{j}" for j in range(len(bands)) for role in types if spec.split('_')[0]!="decay" or role!="im"]


def design(df,recipe):
    x=df[recipe["base"]].to_numpy(float)
    if not recipe["extra"]: return x
    add=df[recipe["extra"]].to_numpy(float)
    if recipe["project"] is not None:
        add=add-np.column_stack([np.ones(len(x)),x])@recipe["project"]
    return np.column_stack([x,add])


def fit_surface(core,calib,spec,kind):
    assert core.supported.all() and calib.supported.all() and np.isfinite(core.b).all() and np.isfinite(calib.b).all()
    tr=core[core.complete15].copy()
    ca=calib[calib.complete15].copy()
    recipe={"base":["slot1","slot2","slot3"] if spec=="slot" else BASE,"extra":extra_cols(spec,kind),"project":None}
    if spec.endswith("_res"):
        base=tr[recipe["base"]].to_numpy(float)
        extra=tr[recipe["extra"]].to_numpy(float)
        recipe["project"]=np.linalg.lstsq(np.column_stack([np.ones(len(base)),base]),extra,rcond=1e-10)[0].tolist()
    x=design(tr,recipe)
    y=np.log(np.maximum(1e-5,tr.rv15/tr.b**2)) if kind=="variance" else tr.up
    m=linear_fit(x,y,"ridge" if kind=="variance" else "binary")
    out={"recipe":recipe,"model":m}
    if kind=="variance":
        raw=np.exp(np.clip(calc(m,design(ca,recipe)),-9,9))
        bias=float(np.mean(ca.rv15.to_numpy()/(ca.b.to_numpy()**2*raw)))
        vol=np.sqrt(np.clip(raw*bias,1e-5,1e4))
        out["mean_factor"]=bias
        out["band_factors"]=[float(np.quantile(ca[f"max{h}"]/(ca.b*vol*np.sqrt(h/15)),.8)) for h in (5,10,15)]
    return out


def surface(m,f):
    v=calc(m["model"],design(f,m["recipe"]))
    if "mean_factor" not in m: return np.clip(v,1e-9,1-1e-9)
    vv=np.clip(np.exp(np.clip(v,-9,9))*m["mean_factor"],1e-5,1e4)
    widths=np.sqrt(vv[:,None]*np.array([5,10,15])/15)*m["band_factors"]
    return np.column_stack([vv,widths])


def wait_dist(kind,param):
    k=np.arange(1,16)
    if kind=="zeta":
        p=(k+3.)**(-param)/zeta(param,4.)
        return np.r_[p,zeta(param,19.)/zeta(param,4.)]
    surv=np.exp(-param*np.arange(16)**2)
    return np.r_[-np.diff(surv),surv[-1]]


def hazard_x(df,k):
    x=df[["slot1","slot2","slot3","spread_rel","activity","vshort","mom1","location"]].to_numpy()
    return np.column_stack([x,(k[:,None]==np.arange(2,16)).astype(float),df.activity.to_numpy()*np.log1p(k)])


def side_x(df,k):
    x=df[["slot1","slot2","slot3","mom1","mom3","mom12","location","spread_rel","activity"]].to_numpy()
    return np.column_stack([x,k/15,k/15*df.mom1.to_numpy()])


def fit_wait(core):
    assert core.supported.all() and np.isfinite(core.activity).all()
    f=core[(core.prefix>0)&core.event_defined&core.k.ge(0)].reset_index(drop=True)
    first=f.k.to_numpy(int);length=f.prefix.to_numpy(int)
    edges=np.quantile(f.activity,[.25,.5,.75])
    assert np.isfinite(edges).all() and np.all(np.diff(edges)>0)
    group=np.searchsorted(edges,f.activity)
    at_risk=(np.arange(1,16)[None,:]<=np.where(first>0,first,length)[:,None])
    event=first[:,None]==np.arange(1,16)[None,:]
    pooled=(event.sum(axis=0)+.5)/(at_risk.sum(axis=0)+1)
    out={"edges":edges.tolist(),"zeta":[],"weibull":[],"emp":[]}
    for g in range(4):
        mask=group==g
        ne=np.array([np.sum(mask&(first==i)) for i in range(1,16)])
        cens=np.array([np.sum(mask&(first==0)&(length==i)) for i in range(1,16)])
        for kind,bounds in (("zeta",(1.02,10.)),("weibull",(1e-5,.35))):
            def loss(v):
                probs=wait_dist(kind,v)
                survival=np.cumsum(probs[::-1])[::-1][1:]
                return -ne@np.log(np.maximum(probs[:15],1e-200))-cens@np.log(np.maximum(survival,1e-200))
            sol=minimize_scalar(loss,bounds=bounds,method="bounded",options={"xatol":1e-9})
            assert sol.success
            out[kind].append(float(sol.x))
        hz=(event[mask].sum(axis=0)+20*pooled)/(at_risk[mask].sum(axis=0)+20)
        out["emp"].append(hz.tolist())
    row,col=np.nonzero(at_risk)
    out["flex"]=linear_fit(hazard_x(f.iloc[row],col+1),event[row,col],"binary")
    hit=first>0
    out["side"]=linear_fit(side_x(f[hit],first[hit]),f.hit_side[hit]>0,"binary")
    return out


def hazard_to_probs(hz):
    remain=np.cumprod(1-hz,axis=1)
    return np.column_stack([hz*np.column_stack([np.ones(len(hz)),remain[:,:-1]]),remain[:,-1]])


def wait_forecasts(model,f):
    groups=np.searchsorted(model["edges"],f.activity)
    ix=np.repeat(np.arange(len(f)),15);ks=np.tile(np.arange(1,16),len(f))
    expanded=f.iloc[ix]
    side=calc(model["side"],side_x(expanded,ks)).reshape(-1,15)
    vals={kind:np.stack([wait_dist(kind,v) for v in model[kind]])[groups] for kind in ("zeta","weibull")}
    vals["emp"]=hazard_to_probs(np.asarray(model["emp"])[groups])
    vals["flex"]=hazard_to_probs(calc(model["flex"],hazard_x(expanded,ks)).reshape(-1,15))
    out={}
    for name,p in vals.items():
        p=np.maximum(p,1e-13);p/=p.sum(axis=1,keepdims=True)
        joint=[]
        for h in (5,10,15):
            pp=p[:,:h]
            upper=(pp*side[:,:h]).sum(axis=1)
            joint.extend((upper,pp.sum(axis=1)-upper,p[:,h:].sum(axis=1)))
        out[name]=np.column_stack([p,*joint])
    return out


def markov_fit(a,b,y):
    assert len(y)>0 and ((y>=0)&(y<27)).all() and ((a>=0)&(a<3)&(b>=0)&(b<3)).all()
    table=np.full((3,3,3),.5)
    for step in range(3):
        v=PATHS[y,step]
        np.add.at(table,(a,b,v),1.)
        a,b=b,v
    return table/table.sum(axis=2,keepdims=True)


def markov_scores(table,a,b):
    table=np.asarray(table)
    d,e,f=PATHS.T
    return table[a[:,None],b[:,None],d]*table[b[:,None],d,e]*table[d,e,f]


def violations(p):
    u,q,d=2,1,0
    sign=(p-1).sum(axis=1)
    return np.column_stack([(p[:,0]==u)&(p[:,1]==u),(p[:,0]==d)&(p[:,1]==d),
        sign<0,sign>0,(p!=q).sum(axis=1)>=2,(p!=q).sum(axis=1)<=1,p[:,0]==d,p[:,0]==u]).astype(float)


def matched_random(x,y,v):
    rng=np.random.default_rng(20261128)
    out=v.copy()
    for j in range(v.shape[1]):
        active=x[:,j]>0
        if not active.any(): continue
        target=v[y[active],j].mean()
        possible=[]
        for digit_map in permutations(range(3)):
            for positions in permutations(range(3)):
                col=violations(np.array(digit_map)[PATHS[:,positions]])[:,j]
                if not np.array_equal(col,v[:,j]) and not any(np.array_equal(col,z) for z in possible):
                    possible.append(col)
        if possible:
            ranked=rng.permutation(len(possible))
            best=min(ranked,key=lambda k:abs(possible[k][y[active]].mean()-target))
            out[:,j]=possible[best]
    return out


def tilt_fit(base,x,y,v,restricted):
    lp=np.log(base)
    empirical=np.mean(x*v[y],axis=0)
    def value(w):
        logits=lp-(x*w)@v.T
        z=logsumexp(logits,axis=1)
        p=np.exp(logits-z[:,None])
        loss=np.mean(z-logits[np.arange(len(y)),y])+.5*P0*w@w
        grad=empirical-np.mean(x*(p@v),axis=0)+P0*w
        return loss,grad
    result=minimize(value,np.zeros(v.shape[1]),jac=True,method="L-BFGS-B",bounds=[(0,None)]*v.shape[1] if restricted else None,
                    options={"maxiter":200,"gtol":1e-8,"ftol":1e-12})
    assert result.success,result.message
    return {"w":result.x.tolist(),"v":v.tolist(),"n":len(y)}


def tilt_scores(base,x,m):
    logits=np.log(base)-(x*m["w"])@np.asarray(m["v"]).T
    return np.exp(logits-logsumexp(logits,axis=1)[:,None])


def bits_xor(f):
    bit=f[BITS].to_numpy(dtype=int)
    return np.column_stack([bit[:,i]^bit[:,j] for i,j in PAIRS])


def parity_fit(xor,y,base,fixed=False):
    up=base@(PATHS==2)
    observed=(PATHS[y]==2).astype(int)
    rank=(2*xor-1).T@(observed-up)/np.sqrt(np.maximum(1,(up*(1-up)).sum(axis=0)))
    rank[(xor.mean(axis=0)<.1)|(xor.mean(axis=0)>.9),:]=0.
    pair,digit=(0,0) if fixed else np.unravel_index(np.argmax(abs(rank)),rank.shape)
    desired=xor[:,pair]
    matching=(observed[:,digit]==desired)
    prob=np.where(desired==1,up[:,digit],1-up[:,digit])
    offset=np.log(prob/(1-prob))
    w=0.
    for _ in range(18):
        p=expit(offset+w)
        step=(np.mean(p-matching)+P0*w)/(np.mean(p*(1-p))+P0)
        w-=step
        if abs(step)<1e-10: break
    return {"pair":int(pair),"digit":int(digit),"w":float(w)}


def parity_scores(base,xor,m):
    match=xor[:,m["pair"],None]==(PATHS[:,m["digit"]]==2)
    p=base*np.exp(m["w"]*match)
    return p/p.sum(axis=1,keepdims=True)


def fit_paths(core,step,full=False):
    assert core.supported.all()
    f=core[core[f"complete{3*step}"]].reset_index(drop=True)
    y=f[f"path{step}"].to_numpy(int)
    assert ((y>=0)&(y<27)).all()
    a,b=f.prev2.to_numpy(int),f.prev1.to_numpy(int)
    table=markov_fit(a,b,y)
    base=markov_scores(table,a,b)
    out={"table":table.tolist(),"n":len(y)}
    if not full:return out
    x=f[CUES].to_numpy(float)
    v=violations(PATHS)
    rnd=matched_random(x,y,v)
    for name,m,restricted in (("soft",v,True),("free",v,False),("random",rnd,True)):
        out[name]=tilt_fit(base,x,y,m,restricted)
    xor=bits_xor(f)
    out["parity"]=parity_fit(xor,y,base)
    out["preset"]=parity_fit(xor,y,base,True)
    dates=pd_dates(f.decision_ms)
    groups=[]
    for year in np.unique(f.year):
        idx=np.flatnonzero(f.year.to_numpy()==year)
        groups.append([idx[dates[idx]==w] for w in np.unique(dates[idx])])
    rng=np.random.default_rng(20261128)
    nulls=[]
    for _ in range(200):
        idx=np.concatenate([np.concatenate([g[k] for k in rng.permutation(len(g))]) for g in groups])
        perm=y[idx]
        tab=markov_fit(a,b,perm)
        m=parity_fit(xor,perm,markov_scores(tab,a,b))
        nulls.append({**m,"table":tab.tolist()})
    out["nulls"]=nulls
    return out


def pd_dates(ms):
    import pandas as pd
    return pd.to_datetime(ms,unit="ms",utc=True).dt.strftime("%G-%V").to_numpy()


def path_forecasts(m,f):
    base=markov_scores(m["table"],f.prev2.to_numpy(int),f.prev1.to_numpy(int))
    result={"markov":base}
    if "soft" in m:
        x=f[CUES].to_numpy(float);xor=bits_xor(f)
        for name in ("soft","free","random"): result[name]=tilt_scores(base,x,m[name])
        for name in ("parity","preset"): result[name]=parity_scores(base,xor,m[name])
    return result
