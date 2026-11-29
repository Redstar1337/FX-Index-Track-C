"""Frozen secondary forecasts, matched placebo maps and the paired-visit test."""
from io import BytesIO
from itertools import combinations,product
import sys
import common as c
from forecast import KEY,P,G,R,inputs,derived,slot_maps,encoded,balanced_fit,predict_cls
from scipy.special import zeta
from sklearn.linear_model import LogisticRegression
import numpy as np
import pandas as pd
import joblib

TWINS=19

def age_lut():
    n=np.arange(301);x=np.log1p(n);pr=np.ones(len(n),bool);pr[:2]=False
    for i in range(2,18):
        if pr[i]:pr[i*i::i]=False
    tab={};rng=np.random.default_rng(290916)
    def flags(prefix,a):
        tab[prefix+"a"]=a.astype(float)
        tab[prefix+"b"]=n-np.maximum.accumulate(np.where(a,n,0))
    flags("prime",pr)
    for i in range(TWINS):
        a=pr.copy()
        for j in range(9):
            ix=(n>=2**j)&(n<2**(j+1));a[ix]=rng.permutation(a[ix])
        flags(f"pr{i}",a)
    for key,periods,origin in (("pe",(3*np.pi,3*np.e),0),("neighbor",(3*(np.pi+.125),3*(np.e-.125)),0),
                              ("harmonic",(9.,6.),0),("rot",(3*np.pi,3*np.e),1)):
        for j,T in enumerate(periods):
            tab[f"{key}{j}a"]=np.sin(2*np.pi*(n+origin)/T);tab[f"{key}{j}b"]=np.cos(2*np.pi*(n+origin)/T)
    grid=np.linspace(0,x[-1],1024);signal=zeta(.5+1j*(12+4*grid))
    actual=zeta(.5+1j*(12+4*x));tab["za"]=actual.real;tab["zb"]=actual.imag
    for i in range(TWINS):
        angle=rng.uniform(0,2*np.pi,513);angle[[0,-1]]=0
        phase=np.exp(1j*angle)
        for suffix,y in (("a",signal.real),("b",signal.imag)):
            sur=np.fft.irfft(np.fft.rfft(y)*phase,n=1024)
            tab[f"z{i}{suffix}"]=np.interp(x,grid,sur)
    return pd.DataFrame(tab,index=n)


def logfit(f,y,cols):
    a=np.asarray(y);ok=a>=0;g=f.loc[ok];a=a[ok]
    if len(g)<30 or g.date_id.nunique()<10 or len(np.unique(a))<2:return None
    A=g[cols].to_numpy(float)
    med=np.nan_to_num(np.nanmedian(A,axis=0));A=np.where(np.isfinite(A),A,med)
    mu=A.mean(axis=0);sd=A.std(axis=0);sd=np.where(sd>1e-8,sd,1.)
    reg=LogisticRegression(C=.25,max_iter=200,solver="lbfgs").fit((A-mu)/sd,a,sample_weight=c.weights(g.date_id))
    return (med,mu,sd,reg)


def logpred(model,f,cols):
    if model is None:return np.full((len(f),3),np.nan)
    med,mu,sd,reg=model;A=f[cols].to_numpy(float);A=np.where(np.isfinite(A),A,med)
    p=np.zeros((len(A),3));p[:,reg.classes_.astype(int)]=reg.predict_proba((A-mu)/sd)
    return p


def prepare(m,fr,group,stats,lut):
    f=derived(inputs(m,fr),stats)
    f=f[f.seen&f.adr.notna()].reset_index(drop=True)
    if group=="spectrum":
        f=f[f.t.mod(15).eq(0)&f.age5.notna()&f.age5.between(0,300)].reset_index(drop=True)
        a=f.age5.to_numpy(int)
        f=f.assign(age_log=np.log1p(a),mod2=a%2,mod3=a%3,mod5=a%5)
        f=pd.concat([f,lut.loc[a].reset_index(drop=True)],axis=1)
        bits=[f.return60.gt(0),f.range_adr.gt(.8),f.risk_cost.gt(2),f.compression.lt(.5),f.eff15.gt(0)]
        for i,b in enumerate(bits):f[f"bit{i}"]=b.astype(int)
        f["iv1"]=np.tanh(f.return60/f.sep_bps)*f.range_adr
        f["iv2"]=np.tanh(f.prior_level_dist)*f.vol_ratio
    elif group=="levels":
        f=f[f.prior_level_dist.abs().le(.5)&f.t.mod(15).eq(0)].copy()
        f["near"]=np.exp(-abs(f.prior_level_dist)/.05);f["shiftnear"]=np.exp(-abs(f.prior_level_dist-.10)/.05)
        f["shiftgrid"]=abs(.5-f.round_dist)
    elif group in ("fib","ew"):
        old=c.LANE/"multi_market_ew";path=old/f"FEATURES_{m}_{fr}.parquet"
        manifest=c.load(old/"DELIVERY.json")
        # Inputs were cross-verified in the separately sealed A/B delivery.
        proof=c.load(c.EV/"fxi-track-c-feature-handoff-20261129"/"VERIFICATION.json")["clock_join_inputs"]
        assert c.digest(path)==proof[str(path)]
        ew=pd.read_parquet(path)
        days=c.days(m).set_index("date_id")
        f["decision_ms"]=(f.date_id.map(days.open_minute).astype("int64")+f.t)*60000
        if group=="fib":ew=ew[ew.state.eq("supported")];cols=["swing_sign","range_bps","age_bars","retracement","retracement_change"]+[f"{n}_{i}" for n in ("fib","ordinary") for i in range(4)]
        else:
            ew=ew[ew.ew_state.eq("active")];assert (ew.b_confirm_ms<=ew.decision_ms).all()
            cols=["ew_sign","ew_range_bps","ew_b_retracement","ew_age","ew_position","ew_change"]+[f"{n}_{i}" for n in ("ew_native","ew_alt") for i in range(3)]
        f=f.merge(ew[["decision_ms"]+cols],on="decision_ms",validate="many_to_one")
    elif group=="visit":f=f[f.two_visit.eq(1)].copy()
    elif group=="hazard":f=f[f.t.mod(15).eq(0)&f.horizon.eq(59)].copy()
    return f.reset_index(drop=True)


def models_for(group):
    if group=="spectrum":
        base=P+["age5","age_log","mod2","mod3","mod5"]
        ex={"base":base,"tree_base":base,"bits":[f"bit{i}" for i in range(5)]}
        for name in ("pe","neighbor","harmonic","rot"):
            ex[name]=base+[f"{name}{k}{s}" for k in (0,1) for s in ("a","b")]
        for name in ("prime","z",*[f"pr{i}" for i in range(TWINS)],*[f"z{i}" for i in range(TWINS)]):ex[name]=base+[name+"a",name+"b"]
        raw=base+["range_adr","prior_level_dist"]
        ex.update(additive=raw,interaction=raw+["iv1","iv2"],tree_interaction_control=raw)
        return ex
    if group=="levels":return {"base":P+["sf_location","span_bps"],"actual":P+["sf_location","span_bps","near","round_dist"],"shift":P+["sf_location","span_bps","shiftnear","shiftgrid"]}
    if group=="fib":
        b=P+["swing_sign","range_bps","age_bars","retracement","retracement_change"]
        return {"base":b,"exact":b+[f"fib_{i}" for i in range(4)],"shift":b+[f"ordinary_{i}" for i in range(4)]}
    if group=="ew":
        b=P+["ew_sign","ew_range_bps","ew_b_retracement","ew_age","ew_position","ew_change"]
        return {"price":P,"base":b,"exact":b+[f"ew_native_{i}" for i in range(3)],"shift":b+[f"ew_alt_{i}" for i in range(3)]}
    if group=="visit":
        b=P+["prior_level_dist","p1","p2","visit_lag","bar_location"]
        return {"price":b,"latest":b+["m2"],"paired":b+["m2","flag20"],"swap":b+["m2","swap_flag"]}
    return {}


def sat_rule(tr,y):
    eligible=y>=0;f=tr[eligible];y=y[eligible];earlier=(f.year<=2015)&(f.date_id<c.cutoff(2015))
    validation=(f.year==2016)&(f.date_id<c.cutoff(2016))
    bits=f[[f"bit{i}" for i in range(5)]].to_numpy();w=c.weights(f.date_id)
    def theta(mask,cond):
        p=np.bincount(y[mask&cond],weights=w[mask&cond],minlength=3)+1
        return p/p.sum()
    best=None;tested=0
    for a,b in combinations(range(5),2):
        for av,bv in product((0,1),repeat=2):
            flag=(bits[:,a]==av)&(bits[:,b]==bv)
            p0=theta(earlier,~flag);p1=theta(earlier,flag)
            loss=np.average(-np.log(np.where(flag,p1[y],p0[y])[validation]),weights=w[validation])
            tested+=1
            if best is None or loss<best[0]:best=(loss,(a,b,av,bv),flag)
    _,spec,flag=best;allmask=np.ones(len(y),bool)
    return spec,theta(allmask,~flag),theta(allmask,flag),tested


def run(m):
    c.verify("SECONDARY_DESIGN.json")
    lut=age_lut();stats=joblib.load(c.ROOT/f"MODELS_{m}.joblib")["stats"]
    labelcols=KEY+["eqmask","eq15","eq30"]
    y5=pd.read_parquet(c.ROOT/f"PRIOR_{m}_5.parquet",columns=labelcols)
    files=[];counts=[];filters=[]
    for group in ("hazard","spectrum","levels","fib","ew","visit"):
        fit=prepare(m,5,group,stats,lut);fit=fit[c.periods(fit,"fit")].copy()
        yy=y5.copy()
        if group=="visit":yy["side"]=-yy.side
        tr=fit.merge(yy,on=KEY,validate="one_to_one")
        y=encoded(tr.eqmask);fitted={};cols=models_for(group)
        counts.append(dict(market=m,group=group,train=len(tr),decided=int((y>=0).sum()),days=tr.date_id.nunique()))
        if group=="visit":
            # A training-only table of first-visit oscillator values; lookup key never uses target cash or later outcomes.
            refs={k:g.sort_values(["date_id","t"]).m1.to_numpy() for k,g in tr.groupby("side")}
            def swap(f):
                val=np.full(len(f),np.nan)
                for sd,z in f.groupby("side",sort=False):
                    bank=refs.get(sd,[])
                    if len(bank):
                        idx=(z.date_id.to_numpy("int64")*1009+z.t.to_numpy("int64")*9176+23)%len(bank)
                        val[f.index.get_indexer(z.index)]=bank[idx]
                f["swap_flag"]=((f.m2>0)&(f.m2>val)&(f.p2<f.p1)).astype(int)
            swap(tr)
        if group=="hazard":
            for lab in ("eq15","eq30","eqmask"):
                fitted["direct_"+lab]=balanced_fit(tr,encoded(tr[lab]),P,"class")
            strata=[]
            for i,(target,prev) in enumerate((("eq15",None),("eq30","eq15"),("eqmask","eq30"))):
                g=tr if prev is None else tr[tr[prev].eq(4)]
                g=g[P+["date_id",target]].copy();g["interval"]=i;g["target"]=encoded(g[target]);strata.append(g[P+["date_id","interval","target"]])
            g=pd.concat(strata,ignore_index=True);fitted["hazard"]=balanced_fit(g,g.target,P+["interval"],"class")
        else:
            for name,fields in cols.items():
                fitted[name]=(balanced_fit(tr,y,fields,"class") if name.startswith("tree_") else logfit(tr,y,fields))
            if group=="spectrum":
                spec,a,b,tested=sat_rule(tr,y);filters.append(dict(market=m,clauses=tested,chosen=list(spec)))
                i,j,av,bv=spec;tr["same_clause"]=((tr[f"bit{i}"]==av)&(tr[f"bit{j}"]==bv)).astype(int)
                fitted["ordinary_clause"]=logfit(tr,y,cols["bits"]+["same_clause"])
        for fr in c.FRAMES:
            if group=="visit" and fr!=5:continue
            test=prepare(m,fr,group,stats,lut);test=test[test.year>=2017].reset_index(drop=True)
            out=test[KEY+["year"]].copy()
            if group=="visit":
                swap(test);out["flag20"]=test.flag20;out["tgt_side"]=-out.side
            predicts={}
            if group=="hazard":
                surv=np.ones(len(test));event=np.zeros((len(test),2))
                for i,k in enumerate(("eq15","eq30","eqmask")):
                    predicts["direct_"+k]=predict_cls(fitted["direct_"+k],test,P,3)
                    g=test.assign(interval=i);pr=predict_cls(fitted["hazard"],g,P+["interval"],3)
                    event+=surv[:,None]*pr[:,:2];surv=surv*pr[:,2]
                    predicts["haz_"+k]=np.column_stack([event,surv])
            else:
                for name,fields in cols.items():
                    predicts[name]=(predict_cls(fitted[name],test,fields,3) if name.startswith("tree_") else logpred(fitted[name],test,fields))
                if group=="spectrum":
                    i,j,av,bv=spec;test["same_clause"]=((test[f"bit{i}"]==av)&(test[f"bit{j}"]==bv)).astype(int)
                    predicts["clause"]=np.where(test.same_clause.to_numpy(bool)[:,None],b,a)
                    predicts["ordinary_clause"]=logpred(fitted["ordinary_clause"],test,cols["bits"]+["same_clause"])
            narrow={f"{k}_{i}":pr[:,i].astype("float32") for k,pr in predicts.items() for i in range(3)}
            out=pd.concat([out,pd.DataFrame(narrow)],axis=1)
            name=f"SCALL_{group}_{m}_{fr}.parquet";c.save_table(name,out);files.append(name)
        print(m,group,len(tr),flush=True)
    c.save_table(f"SECONDARY_TRAIN_{m}.csv",pd.DataFrame(counts));c.save(c.ROOT/f"CLAUSES_{m}.json",filters)
    c.seal(f"SECONDARY_{m}.json",files+[f"SECONDARY_TRAIN_{m}.csv",f"CLAUSES_{m}.json"],forward_labels_joined=0)

if __name__=="__main__":run(sys.argv[1])
