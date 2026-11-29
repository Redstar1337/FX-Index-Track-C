"""Closed-form range refit and independent replay of retained probabilities."""

from itertools import product
from study_data import HERE,SYMBOLS,load,save
from experiment import past,features_for
import numpy as np

paths=np.array(list(product(range(3),repeat=3)))


def matrix(df,recipe):
    x=df[recipe["base"]].values.astype(float)
    if not recipe["extra"]:return x
    extra=df[recipe["extra"]].values.astype(float)
    if recipe["project"] is not None:
        extra-=np.c_[np.ones(len(x)),x]@np.asarray(recipe["project"])
    return np.c_[x,extra]


def check_range(model,tr,ca,f,forecast):
    tr=tr[tr.complete15];ca=ca[ca.complete15]
    x=matrix(tr,model["recipe"]);mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-10]=1
    augment=lambda xx:np.c_[np.ones(len(xx)),np.clip((xx-mu)/sd,-8,8)]
    train=augment(x)
    penalty=np.diag([0]+[.02*len(tr)]*x.shape[1])
    response=np.log(np.maximum(tr.rv15/tr.b**2,1e-5))
    param=np.linalg.solve(train.T@train+penalty,train.T@response)
    np.testing.assert_allclose(param,np.r_[model["model"]["a"],model["model"]["w"]],atol=2e-9,rtol=1e-8)
    np.testing.assert_allclose(mu,model["model"]["mu"],atol=1e-12)
    np.testing.assert_allclose(sd,model["model"]["sd"],atol=1e-12)
    v=lambda df:np.exp(np.clip(augment(matrix(df,model["recipe"]))@param,-9,9))
    factor=np.mean(ca.rv15.to_numpy()/ca.b.to_numpy()**2/v(ca))
    np.testing.assert_allclose(factor,model["mean_factor"],rtol=1e-8)
    calib_vol=np.sqrt(np.clip(factor*v(ca),1e-5,1e4))
    ratio=[np.quantile(ca[f"max{h}"]/ca.b/calib_vol/np.sqrt(h/15),.8) for h in (5,10,15)]
    new=np.clip(factor*v(f),1e-5,1e4)
    exact=np.column_stack([new,np.sqrt(new[:,None]*np.array([5,10,15])/15)*ratio])
    np.testing.assert_allclose(exact,forecast,atol=1e-8,rtol=1e-8)


def check_paths(m,f,files,prefix):
    tab=np.array(m["table"])
    a,b=f.prev2.values.astype(int),f.prev1.values.astype(int)
    p0=np.column_stack([tab[a,b,d]*tab[b,d,e]*tab[d,e,g] for d,e,g in paths])
    np.testing.assert_allclose(p0,files[prefix+".p.markov"],atol=1e-12)
    if "soft" not in m:return
    cues=f[[f"cue{i}" for i in range(8)]].to_numpy()
    for n in ("soft","random","free"):
        vv=np.array(m[n]["v"]);ww=np.array(m[n]["w"])
        if n!="free": assert np.min(ww)>=0
        factor=np.stack([np.exp(-(cues*(ww*row)).sum(axis=1)) for row in vv],axis=1)
        expected=factor*p0;expected/=expected.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(expected,files[prefix+".p."+n],atol=2e-12)


def main():
    source=load(HERE/"SOURCE_MODEL.json");st,sc=past("EURUSD",5);nrange=0;nprob=0
    for market in SYMBOLS:
        for frame in (5,15):
            a=features_for(market,frame);f=a[(a.year>=2018)&a.joint].reset_index(drop=True)
            lt,lc=past(market,frame);local=load(HERE/f"LOCAL_{market}_{frame}.json")
            with np.load(HERE/f"PRED_{market}_{frame}.npz") as z:
                for prefix,m,tr,cal in (("S",source,st,sc),("L",local,lt,lc)):
                    for name,model in m["v"].items():
                        check_range(model,tr,cal,f,z[f"{prefix}.v.{name}"])
                        nrange+=1
                    check_paths(m["p"],f,z,prefix)
                for key in z.files:
                    if ".p." in key and not key.startswith("act.") or key.endswith("n.markov"):
                        p=z[key];assert (p>0).all();np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-13);nprob+=len(p)
                    if ".w." in key and not key.startswith("act."):
                        p=z[key];assert (p>0).all()
                        for j,k in ((0,16),(16,19),(19,22),(22,25)):
                            np.testing.assert_allclose(p[:,j:k].sum(axis=1),1,atol=1e-12)
                        nprob+=4*len(p)
    save(HERE/"MODEL_REPLAY.json",{"status":"PASS","range_model_cell_replays":nrange,
         "probability_vectors_checked":nprob,"range_validation":"independent closed-form ridge on 2013-16, mean correction and three 2017 quantiles",
         "sequence_validation":"Markov probabilities and three normalized exact rule tilts from saved parameters"})
    print("Replayed",nrange,"range fits/calibrations and",nprob,"probability vectors")


if __name__=="__main__":main()
