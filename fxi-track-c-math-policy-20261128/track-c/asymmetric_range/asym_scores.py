"""Paired directional band, probability and normal-cost scores with shared-week uncertainty."""

from asym_data import FAMILIES,MENUS,ROOT,SYMBOLS,WIDTH_ARMS,digest,fdata,labels,load,save,save_csv
import numpy as np
import pandas as pd

YEARS=(2018,2019,2020,2021)
CONTROLS=("pooled","direct","symmetric","price")
CLASS_TASKS=("terminal","dominance","first","profitable")
SIDES=("both","long","short")
EPS=1e-14


def weeks(x):
    return pd.to_datetime(np.asarray(x),unit="ms",utc=True).strftime("%G-%V").to_numpy()


def pin(y,q):
    return np.where(y>=q,.9*(y-q),.1*(q-y))


def spans(z,budget,arm):
    if budget=="marginal":
        tag="raw" if arm=="raw" else "cal"
        return z[tag+"_up"],z[tag+"_down"]
    w=z["width" if budget=="retained" else "matched_width"]
    tilt={"equal":np.zeros(len(w)),"slot":z["slot_tilt"],"split":z["tilt"],"swapped":-z["tilt"]}[arm]
    return w*(1+tilt),w*(1-tilt)


def paired_pin(ymin,p1,p0):
    at_min=pin(ymin,p0)-pin(ymin,p1)
    at_infinity=.9*(p1-p0)
    return np.minimum(at_min,at_infinity),np.maximum(at_min,at_infinity)


class Cell:
    def __init__(self,m,fr,stage="forward"):
        self.market,self.frame,self.stage=m,fr,stage
        f=fdata(m,fr)
        self.eligible=f[f.eligible&(f.year.ge(2018) if stage=="forward" else f.year.eq(2017))].reset_index(drop=True)
        self.f=self.eligible[self.eligible.joint].reset_index(drop=True)
        y=labels(m,"forward" if stage=="forward" else "prior").set_index("decision_ms").loc[self.f.decision_ms]
        self.y=y.reset_index()
        name=("PRED" if stage=="forward" else "REHEARSAL")+f"_{m}_{fr}.npz"
        proof=load(ROOT/f"CELL_{m}_{fr}.json")["files"][name]
        assert digest(ROOT/name)==proof
        with np.load(ROOT/name,allow_pickle=False) as d:self.z={k:d[k] for k in d.files}
        assert np.array_equal(self.z["decision_ms"],self.f.decision_ms) and np.array_equal(self.y.decision_ms,self.f.decision_ms)
        self.w=weeks(self.f.decision_ms);self.ew=weeks(self.eligible.decision_ms)
        self.b=self.z["b"];self.complete=self.y.complete.to_numpy(bool)

    def band_result(self,tail,budget,control):
        up,dn=spans(self.z,budget,"split")
        bu,bd=spans(self.z,budget,control)
        y=self.y
        u,d=y.u.to_numpy()/self.b,y.d.to_numpy()/self.b
        pu=pin(u,bu)-pin(u,up);pdn=pin(d,bd)-pin(d,dn)
        ulo,uhi=paired_pin(y.partial_up.to_numpy()/self.b,up,bu)
        dlo,dhi=paired_pin(y.partial_down.to_numpy()/self.b,dn,bd)
        if tail=="up":v,lo,hi=pu,ulo,uhi
        elif tail=="down":v,lo,hi=pdn,dlo,dhi
        else:v,lo,hi=(pu+pdn)/2,(ulo+dlo)/2,(uhi+dhi)/2
        return v,self.complete,np.where(self.complete,v,lo),np.where(self.complete,v,hi)

    def truth(self,task):
        raw=self.y[task].to_numpy(int)
        known=raw>=0
        required=known & self.complete if task in ("first","dominance") else known
        allowed=~known[:,None]|(raw[:,None]==np.arange(3))
        return np.maximum(raw,0),required,allowed

    def probability_result(self,task,metric,control):
        a=self.z["split."+task];b=self.z[control+"."+task]
        true,obs,allowed=self.truth(task)
        if metric=="log":
            grid=np.log(np.maximum(a,EPS))-np.log(np.maximum(b,EPS))
        else:
            side=2 if metric=="upper" else 0
            exists=np.eye(3)[side].reshape(1,3)
            grid=(exists-b[:,side,None])**2-(exists-a[:,side,None])**2
        loss=grid[np.arange(len(true)),true]
        lo=np.min(np.where(allowed,grid,np.inf),axis=1);hi=np.max(np.where(allowed,grid,-np.inf),axis=1)
        return np.where(obs,loss,np.nan),obs,np.where(obs,loss,lo),np.where(obs,loss,hi)

    def side_cash(self,arm,side):
        act=self.z[arm+".action"].copy() if arm!="cash" else np.zeros(len(self.f),int)
        if side=="long":act[act<0]=0
        if side=="short":act[act>0]=0
        net=np.select([act==1,act==-1],[self.y.long,self.y.short],default=0.)
        return act,net

    def financial_result(self,side,control):
        a,pa=self.side_cash("split",side);b,pb=self.side_cash(control,side)
        v=np.where(a==b,0.,pa-pb)
        return v,np.ones(len(v),bool),np.where(np.isfinite(v),v,-np.inf),np.where(np.isfinite(v),v,np.inf)


def descriptions(c):
    for tail in ("mean","up","down"):
        for budget in FAMILIES:
            for control in ("equal","slot","swapped"):
                yield "band","band_"+tail,budget+"_"+control,c.band_result(tail,budget,control)
    for target in CLASS_TASKS:
        for metric in (("log","upper","lower") if target in ("terminal","profitable") else ("log",)):
            for control in CONTROLS:
                yield "direction",target+"_"+metric,control,c.probability_result(target,metric,control)
    for side in SIDES:
        for control in ("cash",*CONTROLS):
            yield "economics","net_"+side,control,c.financial_result(side,control)


def describe(c):
    band=[];prob=[];econ=[];shadows=[];changes=[]
    y=c.y
    for period in ("all",*YEARS):
        sel=np.ones(len(c.f),bool) if period=="all" else c.f.year.eq(period).to_numpy()
        tot=len(c.eligible) if period=="all" else int(c.eligible.year.eq(period).sum())
        ok=sel&c.complete
        u=y.u.to_numpy()[ok]/c.b[ok];d=y.d.to_numpy()[ok]/c.b[ok]
        for budget,variants in [*( (b,WIDTH_ARMS) for b in FAMILIES),("marginal",("raw","calibrated"))]:
            for arm in variants:
                up,dn=spans(c.z,budget,arm);up=up[ok];dn=dn[ok]
                l1=pin(u,up);l2=pin(d,dn)
                band.append({"period":period,"budget":budget,"arm":arm,"complete":int(ok.sum()),
                    "up_pinball":l1.mean(),"down_pinball":l2.mean(),"mean_pinball":.5*(l1+l2).mean(),
                    "up_coverage":(u<=up).mean(),"down_coverage":(d<=dn).mean(),"whole_path_coverage":((u<=up)&(d<=dn)).mean(),
                    "mean_up_bps":np.mean(up*c.b[ok]),"mean_down_bps":np.mean(dn*c.b[ok])})
        for arm in MENUS:
            for task in CLASS_TASKS:
                truth,obs,_=c.truth(task)
                mask=obs&sel;p=c.z[arm+"."+task][mask];truth=truth[mask]
                row={"period":period,"arm":arm,"task":task,"graded":len(truth),
                     "nll":-np.log(np.maximum(p[np.arange(len(truth)),truth],EPS)).mean(),
                     "top_class_accuracy":(p.argmax(axis=1)==truth).mean()}
                for j,side in ((0,"lower"),(1,"middle"),(2,"upper")):
                    event=truth==j
                    row[side+"_events"]=int(event.sum())
                    row[side+"_forecast_mean"]=p[:,j].mean()
                    row[side+"_observed"]=event.mean()
                    row[side+"_brier"]=np.mean((p[:,j]-event)**2)
                prob.append(row)
            for side in SIDES:
                act,net=c.side_cash(arm,side)
                active=(act!=0)&sel;priced=active&np.isfinite(net)
                econ.append({"period":period,"arm":arm,"side":side,"eligible":tot,"asof_supported":int(sel.sum()),
                     "orders":int(active.sum()),"priced":int(priced.sum()),"active_weeks":len(np.unique(c.w[active])),
                     "entry_unresolved":int((active&~y.entry_seen.to_numpy()).sum()),
                     "exit_unresolved":int((active&y.entry_seen.to_numpy()&~y.exit_seen.to_numpy()).sum()),
                     "known_net_bps_per_eligible":np.nansum(net[sel])/tot,
                     "net_bps_per_priced":net[priced].mean() if priced.any() else np.nan,
                     "positive_priced_fraction":(net[priced]>0).mean() if priced.any() else np.nan,
                     "max_forecast_net_bps":float(max(np.max(c.z[arm+"."+s+"_value"][sel]) for s in
                                                    (("long","short") if side=="both" else (side,))))})
        for side in ("long","short"):
            mark=y[side].to_numpy();priced=sel&np.isfinite(mark)
            shadows.append({"period":period,"side":side,"asof_supported":int(sel.sum()),"priced":int(priced.sum()),
                         "positive_net_fraction":(mark[priced]>0).mean(),"mean_shadow_net_bps":mark[priced].mean(),
                         "median_shadow_net_bps":np.median(mark[priced]),"unpriced":int(sel.sum()-priced.sum())})
    for control in CONTROLS:
        aa=c.z["split.action"];bb=c.z[control+".action"]
        changes.append({"control":control,"clocks":len(aa),"action_differs":int(sum(aa!=bb)),
                        "opposite_sides":int(sum(aa*bb==-1)),"new_long":int(sum((aa==1)&(bb!=1))),
                        "new_short":int(sum((aa==-1)&(bb!=-1))),"removed_long":int(sum((aa!=1)&(bb==1))),
                        "removed_short":int(sum((aa!=-1)&(bb==-1)))})
    return [pd.DataFrame(rows).assign(market=c.market,frame=c.frame) for rows in (band,prob,econ,shadows,changes)]


def support_checks(m,frame):
    c=Cell(m,frame,"rehearsal");rows=[]
    for arm in MENUS:
        for side in ("long","short"):
            act,net=c.side_cash(arm,side);sel=act!=0;priced=np.isfinite(net)&sel
            rows.append({"market":m,"frame":frame,"arm":arm,"side":side,"supported":len(act),"natural_orders":int(sel.sum()),
                         "priced":int(priced.sum()),"active_weeks":len(np.unique(c.w[sel])),
                         "max_expected_net_bps":float(c.z[arm+"."+side+"_value"].max()),
                         "known_net_bps_per_eligible":np.nansum(net)/len(c.eligible)})
    return rows


def main():
    cdict={(m,f):Cell(m,f) for m in SYMBOLS for f in (5,15)}
    univers=sorted(set(np.concatenate([c.ew for c in cdict.values()])))
    draws=np.random.default_rng(20261128).integers(0,len(univers),size=(2000,len(univers)))
    weights=np.zeros((2000,len(univers)),dtype=int);np.add.at(weights,(np.arange(2000)[:,None],draws),1)
    rs=[];nums=[];dens=[];annual=[];raw=[[] for _ in range(5)];coverage=[];support=[];shares=[]
    for (m,fr),c in cdict.items():
        sup=support_checks(m,fr);support.extend(sup)
        for i,table in enumerate(describe(c)):raw[i].append(table)
        coverage.append({"market":m,"frame":fr,"calendar_eligible":len(c.eligible),"joint_prefix_supported":len(c.f),
                "complete_paths":int(c.complete.sum()),"known_terminal":int(c.y.terminal.ge(0).sum()),
                "known_crossing_class":int(c.y["first"].ge(0).sum()),"paired_normal_cost_marks":int(c.y.profitable.ge(0).sum())})
        share=(1+c.z["tilt"])/2;flip=c.z["reflected_tilt"]
        pct=np.quantile(share,[.05,.5,.95])
        shares.append({"market":m,"frame":fr,"mean":np.mean(share),"std":np.std(share),"q05":pct[0],"median":pct[1],"q95":pct[2],
                       "fraction_on_clip":np.mean((c.z["raw_share"]<=.1)|(c.z["raw_share"]>=.9)),
                       "tilt_favors_upper":np.mean(share>.5),"reflection_abs_tilt_sum":np.mean(abs(c.z["tilt"]+flip)),
                       "reflection_reverses_sign":np.mean(np.sign(c.z["tilt"])==-np.sign(flip))})
        for family,claim,control,(val,obs,lo,hi) in descriptions(c):
            econ=family=="economics";n=len(c.eligible) if econ else int(obs.sum());idx=len(rs)
            signs=[]
            for yr in YEARS:
                mask=c.f.year.eq(yr).to_numpy();den=int(c.eligible.year.eq(yr).sum()) if econ else int((mask&obs).sum())
                g=np.nansum(val[mask])/den;signs.append(g>0)
                annual.append({"id":idx,"year":yr,"market":m,"frame":fr,"claim":claim,"control":control,"denom":den,"gain":g})
            rs.append({"id":idx,"market":m,"frame":fr,"family":family,"claim":claim,"control":control,
                       "eligible":len(c.eligible),"supported":len(val),"graded_denom":n,"positive_years":sum(signs),
                       "unknown":int((~np.isfinite(val)).sum()),"gain":np.nansum(val)/n,
                       "lower_per_supported":lo.sum()/len(lo),"upper_per_supported":hi.sum()/len(hi),
                       "lower_per_eligible":lo.sum()/len(c.eligible),"upper_per_eligible":hi.sum()/len(c.eligible)})
            nums.append(pd.Series(np.nan_to_num(val,nan=0.)).groupby(c.w).sum().reindex(univers,fill_value=0).to_numpy())
            d=pd.Series(np.ones(len(c.ew))).groupby(c.ew).sum() if econ else pd.Series(obs.astype(float)).groupby(c.w).sum()
            dens.append(d.reindex(univers,fill_value=0).to_numpy())
    df=pd.DataFrame(rs)
    num=np.stack(nums).T;den=np.stack(dens).T
    mean=num.sum(axis=0)/den.sum(axis=0);np.testing.assert_allclose(mean,df.gain,atol=1e-11)
    bs=(weights@num)/(weights@den);sd=bs.std(axis=0,ddof=1)
    df["point_low"],df["point_high"]=np.quantile(bs,[.025,.975],axis=0)
    crit={}
    for fam,g in df.groupby("family"):
        ids=g.id.to_numpy();nz=ids[sd[ids]>1e-12]
        cut=np.quantile(np.max(abs((bs[:,nz]-mean[nz])/sd[nz]),axis=1),1-.05/3)
        crit[fam]=float(cut);df.loc[ids,"joint_low"]=mean[ids]-cut*sd[ids];df.loc[ids,"joint_high"]=mean[ids]+cut*sd[ids]
    band,prob,econ,shadow,changes=[pd.concat(v,ignore_index=True) for v in raw]
    supp=pd.DataFrame(support);tiers=[]
    for (m,fr,claim),g in df.groupby(["market","frame","claim"],sort=False):
        fam=g.iloc[0].family
        principal=("retained_equal" if fam=="band" else "pooled" if fam=="direction" else "cash")
        first=g[g.control.eq(principal)].iloc[0]
        enough=True;side_state="forecast endpoint"
        if fam=="economics":
            side=claim.split("_")[1];list_sides=("long","short") if side=="both" else (side,)
            achieved=[]
            for sdname in list_sides:
                pre=supp[(supp.market==m)&supp.frame.eq(fr)&supp.arm.eq("split")&supp.side.eq(sdname)].iloc[0]
                e=econ[(econ.market==m)&econ.frame.eq(fr)&econ.arm.eq("split")&econ.side.eq(sdname)]
                fw=e[e.period=="all"].iloc[0];years_active=int((e[e.period!="all"].orders>0).sum())
                achieved.append(pre.active_weeks>=4 and fw.active_weeks>=16 and years_active>=3)
            enough=all(achieved) and g.unknown.sum()==0
            side_state="natural support and complete cash flows" if enough else "insufficient natural support or unresolved cash flows"
        stable=bool((g.positive_years>=3).all())
        strong=bool(enough and stable and (g.joint_low>1e-12).all())
        watch=bool(enough and stable and (g.gain>1e-12).all() and first.point_low>1e-12)
        tier=("lead" if strong else "watch" if watch else "unsupported_or_incomplete" if not enough else "not_selected")
        tiers.append({"market":m,"frame":fr,"family":fam,"claim":claim,"tier":tier,"principal_control":principal,
                      "principal_gain":first.gain,"principal_low":first.point_low,"principal_joint_low":first.joint_low,
                      "minimum_joint_low":g.joint_low.min(),"minimum_positive_years":g.positive_years.min(),
                      "all_gap_bound_points_positive":bool((g.lower_per_supported>0).all()),"side_support":side_state})
    tiers=pd.DataFrame(tiers)
    tables={"CONTRASTS":df,"ANNUAL":pd.DataFrame(annual),"REGISTRY":tiers,"BAND_SCORES":band,"DIRECTION_SCORES":prob,
            "ECONOMICS":econ,"SHADOW_SIDES":shadow,"ACTION_CHANGES":changes,"REHEARSAL_SCORES":supp,
            "COVERAGE":pd.DataFrame(coverage),"SHARE_DIAGNOSTICS":pd.DataFrame(shares)}
    for name,table in tables.items():save_csv(ROOT/(name+".csv"),table)
    save(ROOT/"RESULTS.json",{"weeks":len(univers),"bootstrap_draws":2000,"critical":crit,"paired_comparisons":len(df),
         "cell_claims":len(tiers),"dispositions":tiers.tier.value_counts().to_dict(),"eligible_cell_clocks":sum(len(c.eligible) for c in cdict.values()),
         "forecast_cell_clocks":sum(len(c.f) for c in cdict.values()),"complete_path_cell_clocks":sum(int(c.complete.sum()) for c in cdict.values())})
    print(len(df),"paired contrasts",tiers.tier.value_counts().to_dict())


if __name__=="__main__":main()
