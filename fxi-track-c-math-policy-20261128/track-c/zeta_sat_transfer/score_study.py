"""Paired proper scores, coverage bounds, economic readout and simultaneous selection decisions."""

import json
import numpy as np
import pandas as pd
from study_data import HERE, SYMBOLS, digest, load, save
from experiment import actuals, features_for
from learners import PATHS, bits_xor, markov_scores, parity_scores
from registry import hypotheses
from panel_market import save_csv

EPS=1e-13
YEARS=(2018,2019,2020,2021)


def week(ms):
    return pd.to_datetime(np.asarray(ms),unit="ms",utc=True).strftime("%G-%V").to_numpy()


def pinball(y,q):
    return np.where(y>=q,.8*(y-q),.2*(q-y))


class Cell:
    def __init__(self,market,frame):
        pred=np.load(HERE/f"PRED_{market}_{frame}.npz",allow_pickle=False)
        self.p={n:pred[n] for n in pred.files}
        pred.close()
        all_f=features_for(market,frame)
        eligible=all_f[(all_f.year>=2018)&all_f.eligible]
        f=eligible[eligible.joint].reset_index(drop=True)
        y=actuals(market,"forward").set_index("decision_ms").loc[f.decision_ms].reset_index()
        assert np.array_equal(f.decision_ms,self.p["t"]) and np.array_equal(f.b,self.p["b"])
        assert f.joint.all() and y.event_defined.all() and y.k.ge(0).all()
        self.f,self.y,self.eligible=f,y,eligible
        self.w=week(f.decision_ms)
        self.ew=week(eligible.decision_ms)
        self.market,self.frame=market,frame

    def pnl(self,name):
        side=self.p["act."+name] if name!="cash" else np.zeros(len(self.f),int)
        y=self.y
        return side,np.select([side==1,side==-1],[y.long,y.short],default=0.)

    def probabilities(self,name,metric):
        val=self.p[name]
        if metric=="time": return val[:,:16]
        if metric.startswith("joint"):
            j=(5,10,15).index(int(metric[5:]))
            return val[:,16+j*3:19+j*3]
        if metric=="direction":return np.column_stack((1-val,val))
        return val

    def classes(self,metric):
        y=self.y
        if metric.startswith("path"):
            step=int(metric[4:])
            observed=y[f"complete{step*3}"].to_numpy(bool)
            assert y.loc[observed,f"path{step}"].between(0,26).all()
            truth=np.maximum(0,y[f"path{step}"].to_numpy(int))
            possible=np.ones((len(y),27),bool)
            for j in range(3):
                d=y[f"digit{step}_{j}"].to_numpy(int)
                possible&=(d[:,None]<0)|(d[:,None]==PATHS[:,j])
        elif metric=="direction":
            observed=y.complete15.to_numpy(bool)
            truth=y.up.fillna(0).to_numpy(int)
            possible=y.up.isna().to_numpy()[:,None]|(truth[:,None]==np.arange(2))
        elif metric=="time":
            observed=y.complete15.to_numpy(bool)
            k=y.k.to_numpy(int)
            truth=np.where(k>0,k-1,15)
            possible=np.arange(16)[None,:]>=y.prefix.to_numpy(int)[:,None]
            possible[k>0]=np.arange(16)[None,:]==(k[k>0]-1)[:,None]
        else:
            h=int(metric[5:]);k=y.k.to_numpy(int)
            hit=(k>0)&(k<=h)
            truth=np.where(hit,np.where(y.hit_side>0,0,1),2)
            observed=y[f"complete{h}"].to_numpy(bool)
            known=hit|(y.prefix.to_numpy()>=h)
            possible=(~known[:,None])|(truth[:,None]==np.arange(3))
        assert possible.any(axis=1).all()
        return truth,observed,possible

    def contrast(self,candidate,control,metric):
        y=self.y
        if metric=="net":
            s,a=self.pnl(candidate);t,b=self.pnl(control)
            val=np.where(s==t,0.,a-b)
            missing=~np.isfinite(val)
            return val,np.ones(len(val),bool),np.where(missing,-np.inf,val),np.where(missing,np.inf,val),int(missing.sum())
        if metric=="variance":
            a,b=self.p[candidate][:,0],self.p[control][:,0]
            obs=y.complete15.to_numpy(bool)
            v=y.rv15.to_numpy()/self.f.b.to_numpy()**2
            intercept=np.log(b/a);slope=1/b-1/a
            val=intercept+slope*v
            low=np.where(slope>=0,intercept,-np.inf)
            high=np.where(slope<=0,intercept,np.inf)
        elif metric=="band15":
            a,b=self.p[candidate][:,3],self.p[control][:,3]
            obs=y.complete15.to_numpy(bool)
            v=y.max15.to_numpy()/self.f.b.to_numpy()
            val=pinball(v,b)-pinball(v,a)
            low=np.minimum(.2*(b-a),.8*(a-b))
            high=np.maximum(.2*(b-a),.8*(a-b))
        else:
            truth,obs,possible=self.classes(metric)
            lr=np.log(np.maximum(self.probabilities(candidate,metric),EPS))-np.log(np.maximum(self.probabilities(control,metric),EPS))
            val=lr[np.arange(len(y)),truth]
            low=np.where(possible,lr,np.inf).min(axis=1)
            high=np.where(possible,lr,-np.inf).max(axis=1)
        return np.where(obs,val,np.nan),obs,np.where(obs,val,low),np.where(obs,val,high),int((~obs).sum())

    def parity_null(self,step,trained):
        f,y=self.f,self.y
        obs=y[f"complete{step*3}"].to_numpy(bool)
        truth=y[f"path{step}"].to_numpy(int)[obs]
        a,b=f.prev2.to_numpy(int)[obs],f.prev1.to_numpy(int)[obs]
        xor=bits_xor(f)[obs]
        q=[]
        for m in trained["nulls"]:
            # Markov marginals depend only on the two observed starting trits.
            aa,bb=np.divmod(np.arange(9),3)
            pup=(markov_scores(m["table"],aa,bb)@(PATHS[:,m["digit"]]==2))[a*3+b]
            parity=xor[:,m["pair"]]
            pr=np.where(parity==1,pup,1-pup)
            matches=parity==(PATHS[truth,m["digit"]]==2)
            q.append(float(np.mean(m["w"]*matches-np.log1p(pr*np.expm1(m["w"])))))
        base=self.p["S.p.markov"][obs]
        cand=self.p["S.p.parity"][obs]
        gain=float(np.log(cand[np.arange(len(truth)),truth]/base[np.arange(len(truth)),truth]).mean())
        return {"market":self.market,"frame":self.frame,"step":step,"graded":len(truth),"actual_gain":gain,
                "null95":float(np.quantile(q,.95)),"null_p":(1+sum(v>=gain for v in q))/(len(q)+1),
                "null_trials":len(q)}

    def diagnostics(self):
        y=self.y;rows=[]
        for name,v in self.p.items():
            pieces=name.split(".")
            if len(pieces)!=3:continue
            kind=pieces[1]
            r={"market":self.market,"frame":self.frame,"model":name,"eligible":len(self.eligible),"supported":len(y)}
            mask=y.complete15.to_numpy(bool)
            if kind=="v":
                actual=y.rv15.to_numpy()/self.f.b.to_numpy()**2
                r["qlike"]=float(np.mean(np.log(v[mask,0])+actual[mask]/v[mask,0]))
                for i,h in enumerate((5,10,15),1):
                    ok=y[f"complete{h}"].to_numpy(bool)
                    actual=y[f"max{h}"].to_numpy()/self.f.b.to_numpy()
                    r[f"coverage{h}"]=float(np.mean(actual[ok]<=v[ok,i]))
                    r[f"mean_halfwidth_bps{h}"]=float(np.mean(v[ok,i]*self.f.b.to_numpy()[ok]))
                    r[f"pinball{h}"]=float(np.mean(pinball(actual[ok],v[ok,i])))
            elif kind=="w":
                for i,h in enumerate((5,10,15)):
                    truth,ok,_=self.classes("joint"+str(h))
                    p=v[:,16+3*i:19+3*i]
                    hit=(truth!=2)
                    r[f"cross_brier{h}"]=float(np.mean(((1-p[ok,2])-hit[ok])**2))
                    r[f"cross_observed{h}"]=float(hit[ok].mean())
                    r[f"cross_forecast{h}"]=float((1-p[ok,2]).mean())
                    r[f"joint_nll{h}"]=float(-np.log(np.maximum(p[ok,truth[ok]],EPS)).mean())
                for key,metric in (("time_nll","time"),):
                    truth,ok,_=self.classes(metric);p=self.probabilities(name,metric)
                    r[key]=float(-np.log(np.maximum(p[ok,truth[ok]],EPS)).mean())
                hit=(y.k>0).to_numpy()&mask
                if hit.any():
                    cum_side=v[:,22:24]
                    # Deadline-conditional side; excludes no-crossing mass.
                    ph=cum_side[:,0]/np.maximum(EPS,cum_side.sum(axis=1))
                    r["conditional_upper_brier15"]=float(np.mean((ph[hit]-(y.hit_side.to_numpy()[hit]>0))**2))
            elif kind in ("p","n"):
                step=15 if kind=="n" else 5
                truth,ok,_=self.classes("path"+str(step))
                r["path_nll"]=float(-np.mean(np.log(np.maximum(v[ok,truth[ok]],EPS))))
            elif kind=="d":
                truth,ok,_=self.classes("direction")
                r["direction_brier"]=float(np.mean((v[ok]-truth[ok])**2))
                r["direction_accuracy"]=float(np.mean((v[ok]>.5)==truth[ok]))
                r["direction_nll"]=float(-np.mean(np.log(np.maximum(np.where(truth[ok],v[ok],1-v[ok]),EPS))))
            if "act."+name in self.p:
                side,pay=self.pnl(name);sel=side!=0;bad=sel&~np.isfinite(pay)
                r.update(orders=int(sel.sum()),long_orders=int((side==1).sum()),short_orders=int((side==-1).sum()),
                         unknown_entry=int((sel&~y.entry_seen.to_numpy()).sum()),
                         unknown_exit=int((sel&y.entry_seen.to_numpy()&~y.exit_seen.to_numpy()).sum()),
                         priced_orders=int((sel&np.isfinite(pay)).sum()),unresolved=int(bad.sum()),
                         known_net_bps_eligible=float(np.nansum(pay)/len(self.eligible)),
                         net_bps_priced=float(np.nanmean(pay[sel])) if (sel&np.isfinite(pay)).any() else np.nan)
            rows.append(r)
        return rows


def main():
    cells={(m,f):Cell(m,f) for m in SYMBOLS for f in (5,15)}
    weeks=sorted(set(np.concatenate([c.ew for c in cells.values()])))
    draws=np.random.default_rng(20261128).integers(0,len(weeks),size=(2000,len(weeks)))
    weights=np.zeros((len(draws),len(weeks)),dtype=int)
    np.add.at(weights,(np.arange(len(draws))[:,None],draws),1)
    records=[];nums=[];dens=[];annual=[];diagnostics=[];nulls=[];cover=[];hazards=[]
    trained=load(HERE/"SOURCE_MODEL.json")["p"]
    for (market,frame),c in cells.items():
        y=c.y
        counts=np.bincount(y.k[y.complete15].to_numpy(int),minlength=16)
        for yr in YEARS:
            sub=y[(y.year==yr)&y.complete15]
            nn=np.bincount(sub.k.to_numpy(int),minlength=16)
            sel=(y.year.eq(yr)&y.complete15).to_numpy()
            modeled=c.p["S.w.zeta"][sel,:16].mean(axis=0)
            for minute in range(1,16):
                risk=len(sub)-int(nn[1:minute].sum())
                hazards.append({"market":market,"frame":frame,"year":yr,"minute":minute,"complete":len(sub),
                     "at_risk":risk,"first_cross":nn[minute],"mass":nn[minute]/len(sub),
                     "empirical_hazard":nn[minute]/risk if risk else np.nan,"zeta_predicted_mass":modeled[minute-1]})
        cover.append({"market":market,"frame":frame,"eligible":len(c.eligible),"supported":len(c.f),
                "complete15":int(y.complete15.sum()),"complete45":int(y.complete45.sum()),
                "median_15m_close_range_bps":float(y.range15.median()),"median_estimated_roundtrip_bps":float(c.f.cost.median()),
                "median_b_bps":float(c.f.b.median()),"gap_before_deadline":int((y.prefix<15).sum()),
                "witnessed_cross_before_gap":int(((y.k>0)&(y.prefix<15)).sum()),
                "mode_crossing_minute":int(np.argmax(counts[1:])+1),"minute1_cross_count":int(counts[1]),
                "first_cross_by_minute":json.dumps(counts[1:].tolist()),"no_cross_by_15":int(counts[0])})
        diagnostics.extend(c.diagnostics())
        for step in ([5,15] if frame==15 else [5]):
            nulls.append(c.parity_null(step,trained))
        for family,name,arm,metric,controls,pri in hypotheses(frame):
            for control in controls:
                val,obs,low,high,unknown=c.contrast(arm,control,metric)
                is_net=metric=="net"
                denom=len(c.eligible) if is_net else int(obs.sum())
                idx=len(records)
                record={"id":idx,"market":market,"frame":frame,"family":family,"claim":name,"metric":metric,
                       "arm":arm,"control":control,"primary":pri,"transfer":(market,frame)!=("EURUSD",5),
                       "eligible":len(c.eligible),"supported":len(c.f),"graded_denom":denom,"unknown":unknown,
                       "gain":np.nansum(val)/denom,"gap_lower_per_supported":low.sum()/len(low),
                       "gap_upper_per_supported":high.sum()/len(high),"gap_lower_per_eligible":low.sum()/len(c.eligible),
                       "gap_upper_per_eligible":high.sum()/len(c.eligible)}
                positive=[]
                for yr in YEARS:
                    mask=c.f.year.to_numpy()==yr
                    n=int((c.eligible.year==yr).sum()) if is_net else int((obs&mask).sum())
                    outcome=np.nansum(val[mask])/n if n else np.nan
                    positive.append(outcome>0)
                    annual.append({"id":idx,"market":market,"frame":frame,"claim":name,"control":control,
                                   "year":yr,"denom":n,"gain":outcome})
                record["positive_years"]=sum(positive)
                records.append(record)
                nums.append(pd.Series(np.nan_to_num(val,nan=0.)).groupby(c.w).sum().reindex(weeks,fill_value=0).to_numpy())
                if is_net:
                    d=pd.Series(np.ones(len(c.ew))).groupby(c.ew).sum()
                else:
                    d=pd.Series(obs.astype(float)).groupby(c.w).sum()
                dens.append(d.reindex(weeks,fill_value=0).to_numpy())
    num=np.stack(nums,axis=1);den=np.stack(dens,axis=1)
    boots=(weights@num)/(weights@den)
    df=pd.DataFrame(records)
    np.testing.assert_allclose(df.gain,num.sum(axis=0)/den.sum(axis=0),atol=1e-12)
    se=boots.std(axis=0,ddof=1)
    df["point_low"],df["point_high"]=np.quantile(boots,[.025,.975],axis=0)
    df["adjusted_low"]=np.nan;df["adjusted_high"]=np.nan
    critical={}
    for (fam,transfer),group in df.groupby(["family","transfer"]):
        ii=group.index.to_numpy()
        keep=ii[se[ii]>1e-12]
        stat=np.max(np.abs((boots[:,keep]-df.gain.to_numpy()[keep])/se[keep]),axis=1)
        # The reference EURUSD 5m interval is explicitly separate from the seven transfer cells.
        q=float(np.quantile(stat,.9875))
        critical[f"{fam}_{'transfer' if transfer else 'source'}"]=q
        df.loc[ii,"adjusted_low"]=df.gain.to_numpy()[ii]-q*se[ii]
        df.loc[ii,"adjusted_high"]=df.gain.to_numpy()[ii]+q*se[ii]
    nd=pd.DataFrame(nulls);tiers=[]
    for (m,fr,name),g in df.groupby(["market","frame","claim"],sort=False):
        principal=g.iloc[0]
        strong=bool((g.adjusted_low>1e-12).all() and (g.positive_years>=3).all())
        watch=bool((g.gain>1e-12).all() and (g.positive_years>=3).all() and principal.point_low>1e-12)
        if "parity" in name:
            step=15 if "45m" in name else 5
            n=nd[(nd.market==m)&nd.frame.eq(fr)&nd.step.eq(step)].iloc[0]
            strong &= n.actual_gain>n.null95
            watch &= n.actual_gain>n.null95
        if principal.metric=="net" and g.unknown.sum()>0:
            strong=watch=False
        tier="strong_complete_window" if strong else "watch" if watch else "not_selected"
        if "baseline" in name and tier!="not_selected":
            tier="benchmark_"+tier
        tiers.append({"market":m,"frame":fr,"claim":name,"family":principal.family,"metric":principal.metric,
                      "primary":bool(principal.primary),"transfer":bool(principal.transfer),"tier":tier,
                      "principal_control":principal.control,"principal_gain":principal.gain,
                      "principal_point_low":principal.point_low,"principal_adjusted_low":principal.adjusted_low,
                      "worst_adjusted_lower":g.adjusted_low.min(),"minimum_positive_years":g.positive_years.min(),
                      "missing_outcome_bound_positive_all":bool((g.gap_lower_per_eligible>0).all())})
    tiers=pd.DataFrame(tiers)
    for name,frame in (("CONTRASTS",df),("ANNUAL",pd.DataFrame(annual)),("POTENTIAL_REGISTRY",tiers),
                       ("SCORECARD",pd.DataFrame(diagnostics)),("PARITY_NULL",nd),("COVERAGE",pd.DataFrame(cover)),
                       ("FIRST_CROSS_MINUTES",pd.DataFrame(hazards))):
        save_csv(HERE/f"{name}.csv",frame)
    opt=tiers[tiers.tier.ne("not_selected")]
    save(HERE/"RESULTS.json",{"cell_count":len(cells),"weeks":len(weeks),"source_refits_on_targets":0,
         "critical_values":critical,"paired_contrasts":len(df),"registered_cell_claims":len(tiers),
         "eligible_cell_clocks":sum(len(c.eligible) for c in cells.values()),
         "matching_feature_cell_clocks":sum(len(c.f) for c in cells.values()),
         "potential_by_tier":opt.tier.value_counts().to_dict(),"forecast_or_economic_leads":opt[["market","frame","claim","tier"]].to_dict("records")})
    print("scored",len(df),"contrasts across",len(weeks),"weeks",opt.tier.value_counts().to_dict())


if __name__=="__main__":main()
