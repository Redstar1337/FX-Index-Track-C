"""Random vertical shifts of the finite zeta Euler product and frequency-matched controls."""
from io import BytesIO
import sys
import history as h
import estimate as est
import scoring
import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr, softmax

FACTORS=np.array([2,3,5,7,11,13,17,19,23,29,31])
METHODS=("product","regular","interior")
STEP=2*np.pi/(16*np.log(2.))
NOISE=.5**.5


def ensemble(method, resolution):
    rate=np.log(FACTORS.astype(float))
    weight=FACTORS.astype(float)**-1.5
    if method=="regular":
        rate=np.linspace(rate[0],rate[-1],len(rate))
    elif method=="interior":
        rate[1:-1]=rate[1:-1]+np.diff(rate)[1:]/3.
    offsets=np.arange(-24,2)
    u=(np.arange(resolution)+.5)*4096/resolution
    v=u[:,None]+offsets*STEP
    angle=v[:,:,None]*rate
    field=-.5*np.log(1-2*np.cos(angle)*weight+weight**2).sum(axis=2)
    if method=="product":
        check=np.prod(1/(1-FACTORS.astype(float)**(-1.5-1j*v[:2,:,None])),axis=2)
        np.testing.assert_allclose(field[:2],np.log(abs(check)),rtol=1e-10,atol=1e-12)
    delta=np.diff(field,axis=1)
    delta=NOISE*(delta-delta.mean())/delta.std()
    return delta[:,-2::-1],delta[:,-1]


def mix(f, recent, method, resolution):
    past, nxt=ensemble(method,resolution)
    nvals=f.n_contig.to_numpy(int)
    vol=f.vol.to_numpy()
    lattice=f.tick.to_numpy()/1e4
    lower=1e4*np.log1p(-.5*lattice)
    upper=1e4*np.log1p(.5*lattice)
    out={k:np.empty(len(f)) for k in ("down","tie","up","mean","sd","expected","effective_phases")}
    for n in np.unique(nvals):
        ix=np.flatnonzero(nvals==n)
        signal=past[:,:n]
        for chunk in np.array_split(ix,max(1,int(np.ceil(len(ix)/512)))):
            x=recent[chunk,:n]/vol[chunk,None]
            logw=(x@signal.T-.5*(signal**2).sum(axis=1))/(NOISE**2)
            w=softmax(logw,axis=1)
            mean=w@nxt
            variance=NOISE**2+w@(nxt**2)-mean**2
            size=vol[chunk,None]
            d=(w*ndtr((lower[chunk,None]/size-nxt)/NOISE)).sum(axis=1)
            du=(w*ndtr((upper[chunk,None]/size-nxt)/NOISE)).sum(axis=1)
            out["down"][chunk]=d
            out["tie"][chunk]=du-d
            out["up"][chunk]=1-du
            out["mean"][chunk]=vol[chunk]*mean
            out["sd"][chunk]=vol[chunk]*np.sqrt(variance)
            out["effective_phases"][chunk]=1/(w*w).sum(axis=1)
            out["expected"][chunk]=1e4*(w*np.expm1(size*nxt/1e4+.5*(size*NOISE/1e4)**2)).sum(axis=1)
    return out


def act(market,f,gross):
    v=h.decision_values(market,f,gross)
    return np.select([v["long"]>0,v["short"]>0],[1,-1],default=0).astype("int8")


def register():
    assert not list(h.ROOT.glob("EULER_CALL_*.parquet"))
    h.verify_seal("FORECAST_SEAL.json")
    files=["EULER_PROTOCOL.md","euler_product.py","RESULTS.json","NEUTRAL_BENCHMARKS.csv","FORECAST_SEAL.json"]
    est.dated_seal("EULER_REGISTRATION.json",files,{"main_results_already_known":True,"new_euler_forecasts_scored":0})


def prepare(market):
    h.verify_seal("EULER_REGISTRATION.json")
    tape=h.Tape(market)
    inp=h.read_dataset("INPUT",market)
    py=h.read_dataset("PRIOR",market)
    for fr in h.FRAMES:
        allf=inp[inp.frame.eq(fr)].reset_index(drop=True).copy()
        for name,yrs in (("core",(2013,2015)),("cal",(2016,2016)),("rehearsal",(2017,2017))):
            allf[name]=h.good_period(allf,*yrs)
        ends,_,valid,ret,_,_,_=h.session_bars(tape,allf,fr)
        f=allf[allf.common].reset_index(drop=True)
        f.attrs["market"]=market
        loc=ends.get_indexer(f.decision_ms)
        idx=loc[:,None]-np.arange(24)
        recent=np.where((idx>=0)&valid[idx.clip(0)],ret[idx.clip(0)],np.nan)
        labels=py[py.frame.eq(fr)].set_index("decision_ms").reindex(f.decision_ms)
        y=labels.endpoint.to_numpy()
        core=f.core.to_numpy()&np.isfinite(y)
        cal=f.cal.to_numpy()&np.isfinite(y)
        tie=((labels.direction.to_numpy()[cal]==1).sum()+.5)/(cal.sum()+1.5)
        base=f[est.CORE_COLS].to_numpy()
        budget=f.s0.to_numpy()
        keep=f.year.ge(2018)|f.rehearsal
        outputs={k:f[k].to_numpy() for k in ("decision_ms","year","slot","rehearsal","s0")}
        outputs["cal_tie"]=np.full(len(f),tie)
        fits={}
        for method in METHODS:
            raw=mix(f,recent,method,256)
            for k in ("down","tie","up","mean","sd","effective_phases","expected"):
                outputs["raw_"+method+"."+k]=raw[k]
            outputs["raw_"+method+".action"]=act(market,f,raw["expected"])
            x=np.column_stack([base,raw["mean"]/budget,np.log(raw["sd"]/budget)])
            heads=est.fit_heads(x[core],y[core]/budget[core])
            mu,sd=est.normal_parameters(heads,x,budget)
            mult=est.scale_multiplier(y,mu,sd,cal)
            sd*=mult
            preds=est.forecast_values(f,mu,sd)
            preds.update(est.economics(market,f,mu,sd,False))
            for k,v in preds.items():outputs["learned_"+method+"."+k]=v
            fits[method]=(heads,mult)
        ids=np.flatnonzero(f.year.ge(2018))[:40]
        fine=mix(f.iloc[ids],recent[ids],"product",512)
        diagnostic=pd.DataFrame({"decision_ms":f.decision_ms.to_numpy()[ids],"frame":fr,"market":market,
            "up256":outputs["raw_product.up"][ids],"up512":fine["up"],
            "ess256":outputs["raw_product.effective_phases"][ids],"ess512":fine["effective_phases"]})
        h.save_csv(h.ROOT/f"EULER_GRID_{market}_{fr}.csv",diagnostic)
        dest=h.ROOT/f"EULER_CALL_{market}_{fr}.parquet"
        h.save_frame(dest,pd.DataFrame(outputs).loc[keep].reset_index(drop=True))
        buf=BytesIO()
        joblib.dump(fits,buf,compress=3)
        h.put(h.ROOT/f"EULER_FIT_{market}_{fr}.joblib",buf.getvalue())
        print(market,fr,"direct Euler calls",int(keep.sum()),flush=True)


def seal():
    files=["EULER_REGISTRATION.json"]
    for m in h.MARKETS:
        for f in h.FRAMES:
            files += [f"EULER_CALL_{m}_{f}.parquet",f"EULER_FIT_{m}_{f}.joblib",f"EULER_GRID_{m}_{f}.csv"]
    est.dated_seal("EULER_CALL_SEAL.json",files,{"euler_scores_joined":0,"parent_forward_labels_preexisting":True})


def score():
    h.verify_seal("EULER_CALL_SEAL.json")
    contrasts,ins,returns,scores=[],[],[],[]
    for m in h.MARKETS:
        yall=h.read_dataset("FORWARD",m)
        for fr in h.FRAMES:
            y=yall[yall.frame.eq(fr)]
            calls=pd.read_parquet(h.ROOT/f"EULER_CALL_{m}_{fr}.parquet")
            shared=pd.read_parquet(h.ROOT/f"CALL_{m}_{fr}.parquet",columns=["decision_ms","local.down","local.tie","local.up"])
            f=y.merge(calls[calls.year.ge(2018)].drop(columns=["year"]),on="decision_ms",how="left",validate="one_to_one")
            f=f.merge(shared,on="decision_ms",how="left",validate="one_to_one")
            available=f.s0.notna().to_numpy()
            observed=f.direction.ge(0).to_numpy()
            label=np.maximum(0,f.direction.to_numpy(int))
            vals={}
            for arm in [kind+"_"+mode for kind in ("raw","learned") for mode in METHODS]+["local","neutral_tie"]:
                if arm=="neutral_tie":
                    t=f.cal_tie.to_numpy()
                    p=np.column_stack([(1-t)/2,t,(1-t)/2])
                else:
                    p=f[[arm+"."+j for j in ("down","tie","up")]].to_numpy()
                vals[arm]=p
                good=available&observed
                score_value=np.mean(((p[good]-np.eye(3)[label[good]])**2).sum(axis=1))
                scores.append(dict(market=m,frame=fr,arm=arm,n=int(good.sum()),brier=score_value,
                    accuracy=np.mean(p[good].argmax(axis=1)==label[good])))
                if arm in ("local","neutral_tie"):continue
                action=f[arm+".action"].fillna(0).to_numpy()
                for side, mask in (("long",action==1),("short",action==-1),("both",action!=0)):
                    pay=np.select([action==1,action==-1],[f.long,f.short],default=0.)
                    known=mask&np.isfinite(pay)
                    returns.append(dict(market=m,frame=fr,arm=arm,side=side,eligible=len(f),orders=int(mask.sum()),
                        priced=int(known.sum()),known_net_per_eligible=pay[known].sum()/len(f),
                        net_per_priced=pay[known].mean() if known.any() else np.nan))
            for form in ("raw","learned"):
                a=form+"_product"
                pa=vals[a]
                for c in (form+"_regular",form+"_interior","local","neutral_tie"):
                    pc=vals[c]
                    diff=((pc**2-pa**2).sum(axis=1))[:,None]-2*(pc-pa)
                    g=diff[np.arange(len(f)),label]
                    v,inf=scoring.summarize(g,observed,available,diff.min(axis=1),f)
                    contrasts.append(dict(market=m,frame=fr,form=form,control=c,**v))
                    ins.append(inf)
    c=pd.DataFrame(contrasts)
    ii=np.array(ins)
    signs=np.random.default_rng(28081).choice([-1,1],size=(8192,52))
    critical=float(np.quantile(np.max(abs(signs@(ii/c.se.to_numpy()[:,None]).T),axis=1),.95,method="higher"))
    c["adjusted_low"]=c.gain-critical*c.se
    c["adjusted_high"]=c.gain+critical*c.se
    reg=[]
    for (m,fr,form),a in c.groupby(["market","frame","form"]):
        qualified=(a.adjusted_low.gt(0)&a.positive_years.ge(3)&a.missing_bound.gt(0)).all()
        reg.append(dict(market=m,frame=fr,form=form,tier="provisional_replication" if qualified else "not_selected",
            min_adjusted_low=a.adjusted_low.min(),minimum_positive_years=a.positive_years.min()))
    r=pd.DataFrame(reg)
    for name,data in (("EULER_CONTRASTS",c),("EULER_REGISTRY",r),("EULER_SCORES",scores),("EULER_ECONOMICS",returns)):
        h.save_csv(h.ROOT/(name+".csv"),pd.DataFrame(data))
    grid=pd.concat([pd.read_csv(p) for p in sorted(h.ROOT.glob("EULER_GRID_*.csv"))],ignore_index=True)
    h.save(h.ROOT/"EULER_RESULTS.json",dict(exploratory=True,contrasts=len(c),cell_form_claims=len(r),
        provisional_replications=int(r.tier.eq("provisional_replication").sum()),critical=critical,
        resolution_probe_clocks=len(grid),median_absolute_up_probability_grid_change=float(abs(grid.up512-grid.up256).median()),
        p95_absolute_up_probability_grid_change=float(abs(grid.up512-grid.up256).quantile(.95))))
    print(r.tier.value_counts().to_dict(),flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="register":register()
    elif action=="seal":seal()
    elif action=="score":score()
    else:prepare(action)
