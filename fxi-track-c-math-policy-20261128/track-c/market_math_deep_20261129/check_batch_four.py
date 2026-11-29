"""Independent score and action readbacks for the final batch."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
def same(a,b):
    if not np.isclose(a,b,atol=1e-7,rtol=3e-5):raise ValueError((a,b))
def write(i,data):
    f=ROOT/"reviews"/f"{i:02d}_RECOUNT.json";raw=(json.dumps(data,indent=2,sort_keys=True,default=lambda z:z.item())+"\n").encode()
    if f.exists():assert f.read_bytes()==raw
    else:
        with f.open("xb") as out:out.write(raw)
    print(i,data)
def zeta():
    """Reconstruct saved logit surfaces into first-hit distributions and deadline scores."""
    from hashlib import sha256
    import joblib
    from scipy.interpolate import CubicSpline
    from scipy.special import expit

    folder=ROOT/"14_zeta"
    scores=pd.read_csv(folder/"SCORECARD.csv",dtype={"year":str})
    output=[]
    with np.load(folder/"CURVES.npz",allow_pickle=False) as curves:
        zeta_grid=curves["zeta"]
    spline=CubicSpline(np.linspace(0.,np.log1p(4096.),len(zeta_grid)),zeta_grid)
    for market,frame,clock in (("USTech",5,"physical"),("EURUSD",15,"variance")):
        name=f"{market}_{frame}_{clock}"
        calls=pd.read_parquet(folder/f"CALLS_{name}.parquet")
        marks=pd.read_parquet(folder/f"LABELS_{name}.parquet")
        keys=["day","decision","maturity"]
        pd.testing.assert_frame_equal(calls[keys],marks[keys])
        assert (calls.maturity-calls.decision).eq(60).all()
        active=calls[calls.ready].reset_index(drop=True)
        days=active.day.to_numpy()
        mask=marks.loc[calls.ready,"possible_mask"].to_numpy(dtype=np.int64)
        valid=((mask>0)&((mask&(mask-1))==0))
        y=np.array([max(0,int(k).bit_length()-1) for k in mask])
        ages=active.age0.to_numpy()[:,None]+active.speed.to_numpy()[:,None]*np.arange(12)[None,:]
        terms=spline(np.log1p(np.clip(ages,0.,4096.)))
        proof=json.loads((folder/f"HASHES_{name}.json").read_bytes())["branches"]
        params=joblib.load(folder/f"FIT_{name}.joblib")
        with np.load(folder/f"BASE_{name}.npz",allow_pickle=False) as bases:
            for family in ("linear","boost"):
                for arm in ("ordinary","zeta"):
                    z=bases[family]
                    cal=params[family]["calibration"]
                    if arm=="zeta":
                        center,scale,coef,cal=params[family]["add"]["zeta"]
                        z=z+(((terms-center)/scale).reshape(-1,2)@coef).reshape(z.shape)
                    hazards=np.clip(expit(cal[0]+cal[1]*z),1e-6,1.-1e-6)
                    alive=np.ones(len(active))
                    probabilities=np.empty((len(active),13))
                    for step in range(12):
                        probabilities[:,step]=alive*hazards[:,step]
                        alive=alive*(1.-hazards[:,step])
                    probabilities[:,-1]=alive
                    assert np.allclose(probabilities.sum(axis=1),1.)
                    digest=sha256(probabilities.astype("<f4").tobytes()).hexdigest()
                    assert digest==proof[f"{family}.{arm}"]["marginal"]
                    ref=scores[(scores.market==market)&(scores.frame==frame)&(scores.clock==clock)&
                               (scores.family==family)&(scores.arm==arm)&(scores.year=="all")]
                    for horizon in (0,15,30,60):
                        if horizon:
                            split=(1<<(horizon//5))-1
                            before=(mask&split)>0
                            after=(mask&(((1<<13)-1)^split))>0
                            use=before^after
                            p=probabilities[:,:horizon//5].sum(axis=1)
                            observed=np.where(before,p,1.-p)
                            brier=(p-before.astype(float))**2
                            outcome=f"hit{horizon}"
                        else:
                            use=valid
                            observed=probabilities[np.arange(len(active)),y]
                            brier=1.+(probabilities**2).sum(axis=1)-2.*observed
                            outcome="timing"
                        date_mean=lambda vals:pd.Series(vals[use],index=days[use]).groupby(level=0).mean().mean()
                        ll=date_mean(-np.log(observed.clip(1e-15,1.)))
                        bs=date_mean(brier)
                        row=ref[ref.outcome==outcome].iloc[0]
                        assert use.sum()==row.resolved and len(active)==row.issued
                        same(ll,row.equal_date_log_loss);same(bs,row.brier)
                        output.append(dict(market=market,frame=frame,clock=clock,family=family,arm=arm,
                                           outcome=outcome,issued=len(active),resolved=int(use.sum()),
                                           date_log_loss=ll,date_brier=bs,issued_sha256=digest))
    write(14,output)

def routing():
    d=ROOT/"19_routing";a=pd.read_parquet(d/"WATCH_MARKS.parquet");a=a[(a.phase=="forward")&(a.roster=="broad")].reset_index(drop=True)
    assert len(a)==6138 and not a.watch_id.duplicated().any()
    pub=pd.read_csv(d/"CONTRASTS.csv");pub=pub[(pub.phase=="forward")&(pub.roster=="broad")&(pub["mode"]=="independent")&(pub.scenario=="quote")&(pub.test=="direct")]
    out=[]
    def leg(name,tail):
        choices=a[name].to_numpy()
        return np.select([choices=="cross",choices=="post"],[a["cross_"+tail],a["post_"+tail]],default=0.)
    for ref in ("best_fixed","same_mix","ridge"):
        v={}
        for direction,ta,tb in (("lower","lo","hi"),("upper","hi","lo")):
            same_instructions=a.direct==a[ref]
            x=pd.Series(np.where(same_instructions,0,leg("direct",ta)-leg(ref,tb)),index=a.index)
            r=pub[(pub.base==ref)&(pub.statistic==direction)].iloc[0]
            assert x.isna().sum()==r.paired_unbounded and ((~same_instructions).sum()==r.changed_actions)
            avg=x.groupby(a.date_id).mean().mean();same(avg,r.gain);same(x.mean(),r["paired_bounded_mean_"+direction])
            v[direction]=dict(equal_date_gain=avg,bounded_watches=x.notna().sum(),lower95=r.low,upper95=r.high)
        out.append(dict(base=ref,planned=len(a),changed=(a.direct!=a[ref]).sum(),**v))
    write(19,out)
def sat():
    d=ROOT/"15_sat";s=pd.read_csv(d/"PAIRED_FORECAST.csv");out=[]
    k=["date_id","t","side","frame"];cols=[f"{name}_{i}" for name in ("soft","logit_full") for i in range(3)]
    for m in ("EURUSD","USTech"):
        a=pd.read_parquet(d/f"CALLS_{m}.parquet",columns=k+["phase"]+cols).query("phase=='forward'")
        y=pd.read_parquet(d/f"LABELS_{m}.parquet",columns=k+["mask"])
        z=a.merge(y,on=k,validate="one_to_one").dropna(subset=cols)
        for frame,v in z.groupby("frame"):
            g=v[v["mask"].isin([1,2,4])]
            p=g[cols[:3]].to_numpy(float);q=g[cols[3:]].to_numpy(float)
            p/=p.sum(axis=1,keepdims=True);q/=q.sum(axis=1,keepdims=True)
            label=g["mask"].map({1:0,2:1,4:2}).to_numpy(int);ix=np.arange(len(g))
            diff=np.log(p[ix,label].clip(1e-8,1))-np.log(q[ix,label].clip(1e-8,1))
            score=pd.Series(diff,index=g.date_id).groupby(level=0).mean().mean()
            v0=s[(s.market==m)&(s.frame==frame)&(s.phase=="forward")&(s.test=="soft")&(s.control=="logit_full")&(s.metric=="log_loss")&(s.treatment=="resolved")].iloc[0];same(score,v0.gain)
            out.append(dict(market=m,frame=frame,known=len(g),same_bits_and_clause_log_gain=score,low=v0.low,high=v0.high))
    write(15,out)
def stack():
    d=ROOT/"17_combinations";summ=pd.read_csv(d/"PAIRED_BRIER.csv");out=[]
    folds=pd.read_csv(d/"FIRST_STAGE_CUTOFFS.csv")
    assert (folds.max_fit_maturity<folds.first_issued_t).all() and folds.train_unique_market_t.all()
    held=folds[folds.scope=="held"];assert not held.market_roster.str.contains("USA500").any() and not held.frame_roster.astype(str).str.contains("15").any()
    for scope,m,fr in (("stocked","USTech",5),("stocked","USTech",15),("held","EURUSD",15),("held","USA500",15)):
        a=pd.read_parquet(d/f"CALLS_{m}_{scope}.parquet");b=pd.read_parquet(d/f"FORWARD_{m}.parquet",columns=["market","t","label"])
        a=a[(a.frame==fr)&(a.stage=="forward")&a.feature_supported]
        z=a.merge(b,on=["market","t"],validate="one_to_one");z=z[z.label.notna()]
        for model,base in (("additive","best_single"),("full","additive")):
            p=z[[f"{model}_p{i}" for i in range(3)]].to_numpy(float);q=z[[f"{base}_p{i}" for i in range(3)]].to_numpy(float)
            y=np.eye(3)[z.label.to_numpy(int)]
            diff=((q-y)**2-(p-y)**2).sum(axis=1)
            val=pd.Series(diff,index=z.date_id).groupby(level=0).mean().mean()
            v=summ[(summ.scope==scope)&(summ.market==m)&(summ.frame==fr)&(summ.stage=="forward")&(summ.population=="all")&(summ.assignment=="resolved")&(summ.test==model)&(summ.control==base)].iloc[0]
            same(val,v.gain);out.append(dict(scope=scope,market=m,frame=fr,test=model,control=base,rows=len(z),gain=val,low=v.low,high=v.high))
    write(17,out)
def visits():
    d=ROOT/"20_repeat_visit";summ=pd.read_csv(d/"PRIMARY_INTERVALS.csv");out=[]
    for m in ("EURUSD","GBPUSD","USTech"):
        a=pd.read_parquet(d/f"CALLS_{m}.parquet").query("year>=2018 and frame==5 and mode=='interior'")
        y=pd.read_parquet(d/f"MARKS_forward_{m}.parquet",columns=["eid","eqmask"])
        g=a.merge(y,on="eid",validate="one_to_one")
        for view,z in g.groupby("view"):
            cols=lambda n:[f"hgb_{n}_{i}" for i in range(3)]
            z=z.dropna(subset=cols("flag")+cols("latest"))
            if z.empty:continue
            p=z[cols("flag")].to_numpy(float);q=z[cols("latest")].to_numpy(float);mask=z.eqmask.to_numpy(int)
            allowed=(mask[:,None]&(1<<np.arange(3)))>0;resolved=allowed.sum(axis=1)==1
            ds=((q*q-p*p).sum(axis=1)[:,None]+2*(p-q))
            exact=pd.Series(ds[np.arange(len(z))[resolved],allowed.argmax(axis=1)[resolved]],index=z.date_id.to_numpy()[resolved]).groupby(level=0).mean().mean()
            worst=pd.Series(np.where(allowed,ds,np.inf).min(axis=1),index=z.date_id).groupby(level=0).mean().mean()
            v=summ[(summ.view==view)&(summ.family=="hgb")&(summ.challenger=="flag")&(summ.benchmark=="latest")].iloc[0]
            same(exact,v.exact_gain);same(worst,v.worst_gain)
            out.append(dict(view=view,episodes=len(z),flagged=int(z.flag.sum()),known=int(resolved.sum()),gain=exact,worst_gain=worst))
    write(20,out)
if __name__=="__main__":
    checks={"14":zeta,"15":sat,"17":stack,"19":routing,"20":visits}
    for k in sys.argv[1:]:checks[k]()
