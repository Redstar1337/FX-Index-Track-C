"""Fit and nominate only on chronological out-of-fold TRAIN residuals."""
from common import *
from itertools import combinations
from time import perf_counter
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import sklearn

GROUPS=["".join(g) for k in (2,3) for g in combinations(BITS,k)]
FOLDS=(2014,2015,2016)
K={2:3,3:2}
ALPHA=.0025


def states(f):
    x=f[BITS].to_numpy(dtype=float)
    assert np.isin(x,[0,1]).all()
    return 2*x-1


def terms(x,groups):
    if not groups:
        return np.empty((len(x),0))
    return np.column_stack([np.prod(x[:,[BITS.index(ch) for ch in group]],axis=1) for group in groups])


def features(f,groups,scales=None):
    x=states(f)
    z=f[CONTEXT].to_numpy(dtype=float)
    nonfinite=~np.isfinite(z)
    if scales is None:
        med=np.array([np.median(z[~nonfinite[:,j],j]) if (~nonfinite[:,j]).any() else 0. for j in range(z.shape[1])])
        imputed=np.where(nonfinite,med,z)
        mu=imputed.mean(axis=0)
        sd=imputed.std(axis=0)
        sd[sd<=1e-12]=1.
        scales={"median":med.tolist(),"mean":mu.tolist(),"sd":sd.tolist()}
    else:
        imputed=np.where(nonfinite,scales["median"],z)
    zz=(imputed-np.array(scales["mean"]))/np.array(scales["sd"])
    return np.column_stack([x,zz,nonfinite,terms(x,groups)]),scales


def session_weights(f):
    return (1/f.groupby("date_id").t.transform("size")).to_numpy()


def fit(f,groups):
    assert f.eligible.all() and f.ylo.eq(f.yhi).all()
    x,scales=features(f,groups)
    w=session_weights(f);w=w/w.mean()
    model=LogisticRegression(solver="lbfgs",C=1.,tol=1e-8,max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(x,f.ylo.to_numpy(dtype=int),sample_weight=w)
    out={"groups":list(groups),"scales":scales,"intercept":float(model.intercept_[0]),
         "beta":model.coef_[0].tolist(),"iterations":int(model.n_iter_[0]),"fit_rows":len(f),
         "fit_sessions":int(f.date_id.nunique()),"max_fit_maturity":int(f.t.max()+32)}
    np.testing.assert_allclose(model.predict_proba(x)[:,1],predict(f,out),atol=2e-14,rtol=0)
    return out


def predict(f,model):
    x,_=features(f,model["groups"],model["scales"])
    return expit(model["intercept"]+x@np.array(model["beta"]))


def code(f,group):
    bit=f[list(group)].to_numpy(dtype=int)
    return bit@(1<<np.arange(len(group)-1,-1,-1))


def contrast(counts,sums,k):
    if (counts==0).any():
        return np.nan
    signs=np.array([(-1)**(k-i.bit_count()) for i in range(2**k)])
    return float(signs@(sums/counts)/(2**k))


def candidates(oof):
    cells=[];fold_info=[]
    for group in GROUPS:
        k=len(group);size=2**k
        for yr,f in oof.groupby("year",sort=True):
            cell=code(f,group)
            counts=np.bincount(cell,minlength=size)
            sums=np.bincount(cell,weights=f.residual.to_numpy(),minlength=size)
            pos=np.bincount(cell,weights=f.ylo.to_numpy(),minlength=size)
            byday=pd.DataFrame({"cell":cell,"day":f.date_id.to_numpy()}).drop_duplicates().groupby("cell").size()
            for i,c in enumerate(counts):
                cells.append({"group":group,"arity":k,"fold":yr,"pattern":format(i,f"0{k}b"),"count":int(c),
                    "sessions":int(byday.get(i,0)),"residual_mean":sums[i]/c if c else np.nan,
                    "event_rate":pos[i]/c if c else np.nan})
            fold_info.append({"group":group,"arity":k,"fold":yr,"min_count":int(counts.min()),
                "min_sessions":min(int(byday.get(j,0)) for j in range(size)),
                "contrast":contrast(counts,sums,k),"fold_eligible":bool(counts.min()>=100)})
    c=pd.DataFrame(cells);ff=pd.DataFrame(fold_info)
    metadata=[]
    for g,f in ff.groupby("group",sort=False):
        assert tuple(f.fold)==FOLDS
        v=f.contrast.to_numpy()
        metadata.append({"group":g,"arity":len(g),"eligible":bool(f.fold_eligible.all()),
                    "min_cell_count":int(f.min_count.min()),"min_cell_sessions":int(f.min_sessions.min()),
                    "fold_2014":v[0],"fold_2015":v[1],"fold_2016":v[2],
                    "signed_mean":v.mean(),"C_score":abs(v.mean()),
                    "sign_reverses":bool((v>0).any() and (v<0).any())})
    return pd.DataFrame(metadata),c,ff


def lasso_selector(f,groups):
    if not groups:
        return np.array([]),0.
    x=terms(states(f),groups)
    offset=logit(f.oof.to_numpy());y=f.ylo.to_numpy(dtype=float)
    m=len(groups)
    def fun(z):
        coef=z[1:m+1]-z[m+1:]
        score=offset+z[0]+x@coef
        error=(expit(score)-y)/len(y)
        grad=x.T@error
        loss=np.mean(np.logaddexp(0,score)-y*score)+ALPHA*z[1:].sum()
        return loss,np.r_[error.sum(),grad+ALPHA,-grad+ALPHA]
    res=minimize(fun,np.zeros(1+2*m),jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]+[(0,None)]*(2*m),options={"maxiter":2500,"ftol":1e-14,"gtol":1e-9,"maxls":50})
    if not res.success:
        raise ValueError(res.message)
    g=res.jac.copy()
    b=(res.x[1:]<=1e-12)&(g[1:]>0)
    g[1:][b]=0
    grad=float(np.max(abs(g)))
    assert grad<4e-6,(f.year.iat[0],grad)
    return res.x[1:m+1]-res.x[m+1:],grad


def select(oof):
    t0=perf_counter()
    scores,cells,fold=candidates(oof)
    t1=perf_counter()
    mask=scores.eligible
    groups=scores.loc[mask,"group"].tolist()
    stored=[]
    for yr,f in oof.groupby("year"):
        coeff,kkt=lasso_selector(f,groups)
        for g,v in zip(groups,coeff,strict=True):
            stored.append({"fold":yr,"group":g,"coef":v,"kkt_max":kkt})
    b=pd.DataFrame(stored,columns=["fold","group","coef","kkt_max"])
    by=b.groupby("group").coef.mean().abs()
    scores["B_score"]=scores.group.map(by)
    for yr in FOLDS:
        scores[f"B_coef_{yr}"]=scores.group.map(b[b.fold==yr].set_index("group").coef)
    t2=perf_counter()
    choices={"A":[],"B":[],"C":[],"D":[]}
    rng=np.random.default_rng(291129)
    for k in (2,3):
        sub=scores[mask&scores.arity.eq(k)]
        n=min(K[k],len(sub))
        for m in ("B","C"):
            choices[m]+=sub.sort_values([m+"_score","group"],ascending=[False,True]).group.iloc[:n].tolist()
        pool=sorted(sub.group.tolist())
        if n:
            choices["D"]+=sorted(rng.choice(pool,size=n,replace=False).tolist())
    t3=perf_counter()
    assert all(len(choices["B"])==len(choices[m]) for m in ["C","D"])
    for m in ("B","C","D"):
        scores["nominated_"+m]=scores.group.isin(choices[m])
    return choices,scores,cells,fold,b,{"common_cell_stats_and_Taylor_seconds":t1-t0,
                 "incremental_joint_L1_seconds":t2-t1,"final_rankings_and_random_draw_seconds":t3-t2}


def hashes(times):
    a=np.asarray(times,dtype=np.uint64)+np.uint64(291129)+np.uint64(0x9e3779b97f4a7c15)
    a=(a^(a>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    a=(a^(a>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return a^(a>>np.uint64(31))


def cutoff(f,p):
    h=hashes(f.t)
    order=np.lexsort((h,p))
    w=session_weights(f);cum=np.cumsum(w[order])
    i=order[np.searchsorted(cum,.9*cum[-1],side="left")]
    return float(p[i]),int(h[i])


def above(f,p,c):
    level,threshold=c
    return (p>level)|((p==level)&(hashes(f.t)>=np.uint64(threshold)))


def fixtures():
    counts=np.array([100]*4)
    assert abs(contrast(counts,counts*np.array([-.2,.2,.2,-.2]),2)+.2)<1e-14
    signs=np.array([(-1)**(3-i.bit_count()) for i in range(8)])
    assert abs(contrast(np.ones(8,dtype=int)*150,150*.125*signs,3)-.125)<1e-14
    # Nonuniform counts still produce the equal-cell contrast; signed cancellation precedes absolute value.
    uneven=np.array([100,250,110,900]);r=np.array([-.2,.2,.2,-.2])
    assert abs(contrast(uneven,uneven*r,2)+.2)<1e-14
    assert abs(np.mean([contrast(uneven,uneven*r,2),contrast(uneven,-uneven*r,2)]))==0
    return True


def run():
    verify("TRAIN_LABEL_LOCK.json");verify("METHOD_LOCK.json");assert fixtures()
    pref=pd.read_parquet(ROOT/"PREFIX.parquet").sort_values("t")
    labels=pd.read_parquet(ROOT/"TRAIN_LABELS.parquet",columns=["t","ylo","yhi"])
    tr=pref[pref.year<2017].merge(labels,on="t",validate="one_to_one")
    assert len(tr)==len(labels) and len(tr)==int(pref.year.lt(2017).sum())
    tr=tr[tr.eligible&tr.ylo.eq(tr.yhi)].copy()
    oof=[];proof=[]
    for yr in FOLDS:
        past=tr[tr.year<yr]
        now=tr[tr.year==yr].copy()
        mod=fit(past,[])
        assert mod["max_fit_maturity"]<now.t.min()
        now["oof"]=predict(now,mod);now["residual"]=now.ylo-now.oof
        proof.append({"year":yr,"earliest_issue":int(now.t.min()),"issue_rows":len(now),"model":mod})
        oof.append(now)
    oo=pd.concat(oof,ignore_index=True)
    choices,scores,cells,fold,sparse,elapsed=select(oo)
    csvout("CANDIDATES.csv",scores);csvout("OOF_CELLS.csv",cells);csvout("FOLD_CONTRASTS.csv",fold);csvout("SPARSE_COEFFICIENTS.csv",sparse)
    pqout("OOF.parquet",oo[["date_id","t","year",*BITS,"ylo","oof","residual"]])
    jout("OOF_FITS.json",proof)
    after=pref[pref.year>=2017][["date","date_id","year","t","session_end","side","eligible"]].copy()
    models={};boundaries={};activity={}
    for m in ARMS:
        mod=fit(tr,choices[m])
        use=pref.year.ge(2017)&pref.eligible
        pred=predict(pref[use],mod)
        after[m]=np.nan
        after.loc[after.eligible,m]=pred
        gate=after[(after.year==2017)&after.eligible]
        cut=cutoff(gate,gate[m].to_numpy())
        after[m+"_flag"]=False
        valid=after[after.eligible]
        after.loc[after.eligible,m+"_flag"]=above(valid,valid[m].to_numpy(),cut)
        models[m]=mod;boundaries[m]=cut
        w=session_weights(gate)
        activity[m]=float(np.average(above(gate,gate[m],cut),weights=w))
    test=after[after.year>=2018]
    assert len(test)==69225 and test.date_id.nunique()==975 and not test.t.duplicated().any()
    for m in ARMS:
        assert np.array_equal(test.eligible,test[m].notna())
        assert not test.loc[~test.eligible,m+"_flag"].any()
    pqout("FORECASTS.parquet",test)
    pqout("CALIBRATION_2017_CALLS.parquet",after[after.year==2017])
    jout("MODELS.json",models)
    jout("NOMINATIONS.json",{"groups":choices,"eligibility":{"pairs":int((scores.eligible&(scores.arity==2)).sum()),
        "triples":int((scores.eligible&(scores.arity==3)).sum())},"fit_timing":elapsed,"thresholds":boundaries,
        "selection_session_weighted_flag_fraction":activity,"OOF_rows":len(oo),"OOF_sessions":int(oo.date_id.nunique()),
        "fit_resolved":len(tr),"fit_sessions":int(tr.date_id.nunique()),"sklearn":sklearn.__version__,
        "lasso_eligible_zero_ties":[g for g in choices["B"] if float(scores.loc[scores.group==g,"B_score"].iloc[0])==0.]})
    files=["PREFIX_LOCK.json","METHOD_LOCK.json","TRAIN_LABEL_LOCK.json","OOF.parquet","OOF_FITS.json","CANDIDATES.csv",
           "OOF_CELLS.csv","FOLD_CONTRASTS.csv","SPARSE_COEFFICIENTS.csv","CALIBRATION_2017_CALLS.parquet",
           "FORECASTS.parquet","MODELS.json","NOMINATIONS.json"]
    seal("FORECAST_LOCK.json",files,all_four_arms=True,scheduled=len(test),eligible=int(test.eligible.sum()),
         study_forward_outcomes_constructed=0,parameters_refit_after_2016=0)
    print("Arm groups",choices,"OOF",len(oo),"eligible candidates",read(ROOT/"NOMINATIONS.json")["eligibility"])


if __name__=="__main__":
    if sys.argv[1:]==["fixture"]:
        print("Discrete contrasts",fixtures())
    else:
        run()
