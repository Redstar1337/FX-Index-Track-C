"""Matched proof across the four original claims, with common time-block inference."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
import replication_data as d

ORIGIN=pd.Timestamp("2018-01-01",tz="UTC").value//1_000_000
K=52
CLASSES=("short","neither","long")
THRESHOLD=.9


def probs(f,arm):
    return f[[arm+"."+label for label in CLASSES]].to_numpy()


def pin(y,w):
    return np.maximum(THRESHOLD*(y-w),(THRESHOLD-1)*(y-w))


def allocations(f,budget,arm):
    base=f["width" if budget=="retained" else "matched_width"].to_numpy()
    tilt={"split":f.tilt,"equal":0.,"slot":f.slot_tilt,"swapped":-f.tilt}[arm]
    return np.asarray(base*(1+tilt)),np.asarray(base*(1-tilt))


def difference(f,claim,control):
    if claim=="down_pinball":
        budget,alt=control.split("_")
        _,split=allocations(f,budget,"split")
        _,ref=allocations(f,budget,alt)
        y=f.d.to_numpy()/f.b.to_numpy()
        floor=f.partial_down.to_numpy()/f.b.to_numpy()
        a,b=pin(y,split),pin(y,ref)
        pair=b-a
        lower=np.minimum(pin(floor,ref)-pin(floor,split),THRESHOLD*(split-ref))
        ok=f.complete.to_numpy(bool)
        return a,b,pair,ok,np.where(ok,pair,lower)
    p,q=probs(f,"split"),probs(f,control)
    label=f.profitable.to_numpy(int)
    k=np.maximum(0,label)
    if claim=="short_brier":
        outcomes=np.array([1.,0.,0.])
        la=(outcomes[None,:]-p[:,0,None])**2
        lb=(outcomes[None,:]-q[:,0,None])**2
    else:
        la=-np.log(p)
        lb=-np.log(q)
    j=np.arange(len(f))
    g=lb-la
    ok=label>=0
    return la[j,k],lb[j,k],g[j,k],ok,np.where(ok,g[j,k],g.min(axis=1))


def contrast(f, claim, control, original):
    a,b,g,ok,lows=difference(f,claim,control)
    assert np.isfinite(lows).all()
    t=f.decision_ms.to_numpy()
    blocks=(t-ORIGIN)//(28*d.DAY)
    assert np.all((blocks>=0)&(blocks<K))
    count=np.bincount(blocks[ok],minlength=K)
    sumg=np.bincount(blocks[ok],weights=g[ok],minlength=K)
    used=(count>0).sum()
    estimate=g[ok].mean()
    influence=(sumg-estimate*count)/ok.sum()*np.sqrt(used/(used-1))
    se=np.linalg.norm(influence)
    margin=student.ppf(.975,used-1)*se
    yr=f.year.to_numpy()
    annual={str(y):g[ok&(yr==y)].mean() for y in (2018,2019,2020,2021)}
    summary=dict(claim=claim,control=control,known=int(ok.sum()),forecast=len(f),missing=int((~ok).sum()),
        original_gain=original,candidate_loss=float(a[ok].mean()),control_loss=float(b[ok].mean()),gain=float(estimate),
        worst_missing_point=float(lows.mean()),se=float(se),point_low=float(estimate-margin),point_high=float(estimate+margin),
        positive_years=sum(x>0 for x in annual.values()),ex2020=g[ok&(yr!=2020)].mean(),nonempty_four_week_blocks=int(used),**annual)
    return summary,influence


def bins_and_absolute(f, market, schedule, version, ref):
    valid=f.profitable.ge(0).to_numpy()
    x=f.loc[valid].reset_index(drop=True)
    truth=x.profitable.to_numpy(int)
    neutral=np.asarray([r["p"] for r in ref["slot_rates"]])[x.slot.to_numpy(int)]
    scores,diagnostics,binrows=[],[],[]
    for arm in (*d.ARMS,"prior_slot"):
        p=neutral if arm=="prior_slot" else probs(x,arm)
        scores.append(dict(arm=arm,graded=len(x),short_brier=np.mean((p[:,0]-(truth==0))**2),
            nll=-np.log(p[np.arange(len(x)),truth]).mean(),observed_short=(truth==0).mean(),
            mean_p_short=p[:,0].mean(),observed_neither=(truth==1).mean(),mean_p_neither=p[:,1].mean(),
            accuracy=np.mean(p.argmax(axis=1)==truth)))
        for j,name in enumerate(CLASSES):
            pred=p[:,j]
            obs=(truth==j).astype(float)
            rate=obs.mean()
            ix=np.searchsorted(ref["bin_edges"][name],pred,side="right")
            reliability=resolution=0.
            for k in range(len(ref["bin_edges"][name])+1):
                members=ix==k
                if not members.any():continue
                prob,actual=pred[members].mean(),obs[members].mean()
                reliability+=members.mean()*(prob-actual)**2
                resolution+=members.mean()*(actual-rate)**2
                binrows.append(dict(arm=arm,side=name,bin=k,n=int(members.sum()),predicted=prob,observed=actual))
            brier=np.mean((pred-obs)**2)
            diagnostics.append(dict(arm=arm,side=name,n=len(x),brier=brier,rate=rate,mean_prediction=pred.mean(),
                calibration_bias=pred.mean()-rate,grouped_reliability=reliability,grouped_resolution=resolution,
                uncertainty=rate*(1-rate),grouping_remainder=brier-(rate*(1-rate)-resolution+reliability)))
    bands=[]
    use=f[f.complete].reset_index(drop=True)
    for budget in ("retained","matched"):
        for arm in ("equal","slot","split","swapped"):
            up,dn=allocations(use,budget,arm)
            u=(use.u/use.b).to_numpy()
            y=(use.d/use.b).to_numpy()
            bands.append(dict(budget=budget,arm=arm,complete=len(use),down_loss=pin(y,dn).mean(),
                upper_loss=pin(u,up).mean(),downside_exceptions=int((y>dn).sum()),upside_exceptions=int((u>up).sum()),
                down_coverage=np.mean(y<=dn),whole_path_coverage=np.mean((u<=up)&(y<=dn)),
                mean_down_bps=np.mean(dn*use.b),mean_up_bps=np.mean(up*use.b)))
    return [[dict(market=market,schedule=schedule,version=version,**row) for row in group]
            for group in (scores,diagnostics,binrows,bands)]


def econ_rows(inputs, calls, targets, market, sch, ver, period):
    mask=inputs.eligible & (inputs.year.eq(2017) if period=="rehearsal" else inputs.year.ge(2018))
    allrows=inputs.loc[mask,["decision_ms","year","slot"]].merge(targets.drop(columns="year"),on="decision_ms",validate="one_to_one")
    use=calls[calls.year.eq(2017) if period=="rehearsal" else calls.year.ge(2018)]
    df=allrows.merge(use[["decision_ms",*[a+".action" for a in d.ARMS]]],on="decision_ms",how="left",validate="one_to_one")
    forecast=df["split.action"].notna().to_numpy()
    econ,shadow=[],[]
    for part in (["all"] if period=="rehearsal" else ["all",2018,2019,2020,2021]):
        chosen=np.ones(len(df),bool) if part=="all" else df.year.eq(part).to_numpy()
        for side in ("long","short"):
            v=df[side].to_numpy()
            for pop,sel in (("all_eligible",chosen),("forecastable",chosen&forecast)):
                known=sel&np.isfinite(v)
                shadow.append(dict(market=market,schedule=sch,version=ver,period=period,year=part,side=side,roster=pop,
                    eligible=int(sel.sum()),priced=int(known.sum()),profitable_rate=np.mean(v[known]>0),
                    net_bps_per_priced=v[known].mean()))
        for arm in d.ARMS:
            act=df[arm+".action"].fillna(0).to_numpy(int)
            pay=np.select([act==1,act==-1],[df.long,df.short],default=0.)
            for label in ("long","short","both"):
                side=(act!=0) if label=="both" else act==(1 if label=="long" else -1)
                selected=chosen&side
                known=selected&np.isfinite(pay)
                total=pay[known].sum()
                econ.append(dict(market=market,schedule=sch,version=ver,period=period,year=part,arm=arm,side=label,
                    eligible=int(chosen.sum()),forecast=int((forecast&chosen).sum()),orders=int(selected.sum()),
                    priced=int(known.sum()),unpriced_entry=int((selected&~df.entry_seen).sum()),
                    unresolved_exit=int((selected&df.entry_seen&~df.exit_seen).sum()),
                    active_weeks=int(pd.to_datetime(df.loc[selected,"decision_ms"],unit="ms",utc=True).dt.strftime("%G-%V").nunique()),
                    active_years=int(df.loc[selected,"year"].nunique()),net_bps_per_priced=total/known.sum() if known.any() else np.nan,
                    known_net_bps_per_eligible=total/chosen.sum(),positive_priced_share=np.mean(pay[known]>0) if known.any() else np.nan))
    return econ,shadow


def covariates(m, sch, inputs):
    original=d.fdata(m,5)
    r=[]
    for slot in range(4):
        old=original[original.joint&original.year.ge(2018)&original.slot.eq(slot)]
        new=inputs[inputs.joint&inputs.year.ge(2018)&inputs.slot.eq(slot)]
        for col in ["b","spread_rel","activity","vshort","vlong","semivar15","last_skew15"]:
            values=old[col]
            delta=(new[col].mean()-values.mean())/values.std(ddof=1)
            r.append(dict(market=m,schedule=sch,slot=slot,feature=col,n_original=len(old),n_new=len(new),
                          original_median=values.median(),new_median=new[col].median(),standardized_mean_change=delta))
    return r


def main():
    d.verify("FORECAST_SEAL.json")
    rows,inf,abs_scores,diagnostics,binrows,tail,econ,shadows,coverage,shifts=[],[],[],[],[],[],[],[],[],[]
    for market in d.MARKETS:
        d.verify(f"FORWARD_SEAL_{market}.json")
        original=pd.read_csv(d.ROOT/f"ORIGINAL_{market}.csv").set_index(["claim","control"]).original_gain
        for sch in d.SCHEDULES:
            inp=pd.read_parquet(d.ROOT/f"INPUT_{market}_{sch}.parquet")
            target=pd.read_parquet(d.ROOT/f"FORWARD_{market}_{sch}.parquet")
            prior=pd.read_parquet(d.ROOT/f"PRIOR_{market}_{sch}.parquet")
            shifts.extend(covariates(market,sch,inp))
            for version in d.VERSIONS:
                calls=pd.read_parquet(d.ROOT/f"CALL_{market}_{sch}_{version}.parquet")
                f=calls[calls.year.ge(2018)].merge(target.drop(columns="year"),on="decision_ms",validate="one_to_one")
                assert np.array_equal(f.decision_ms,inp.loc[inp.joint&inp.year.ge(2018),"decision_ms"])
                for claim in d.CLAIMS[market]:
                    ctrls=([b+"_"+a for b in ("retained","matched") for a in ("equal","slot","swapped")]
                           if claim=="down_pinball" else d.CONTROLS)
                    for c in ctrls:
                        rec,i=contrast(f,claim,c,original.loc[claim,c])
                        rows.append(dict(market=market,schedule=sch,version=version,**rec))
                        inf.append(i)
                ref=d.load(d.ROOT/f"REFERENCE_{market}_{sch}_{version}.json")
                a,b,c,down=bins_and_absolute(f,market,sch,version,ref)
                abs_scores+=a;diagnostics+=b;binrows+=c;tail+=down
                for period,y in (("rehearsal",prior),("forward",target)):
                    e,s=econ_rows(inp,calls,y,market,sch,version,period)
                    econ+=e;shadows+=s
                if version=="frozen":
                    for (yr,slot),ix in inp[inp.year.ge(2018)&inp.eligible].groupby(["year","slot"]):
                        zz=f[f.year.eq(yr)&f.slot.eq(slot)]
                        coverage.append(dict(market=market,schedule=sch,year=yr,slot=slot,eligible=len(ix),
                            supported_5m=int(ix.supported.sum()),supported_15m=int(ix.support_15.sum()),joint=len(zz),
                            priced=int(zz.profitable.ge(0).sum()),complete_path=int(zz.complete.sum())))
    table=pd.DataFrame(rows)
    assert len(table)==72
    se=table.se.to_numpy()
    coeff=np.divide(np.array(inf),se[:,None],out=np.zeros((len(table),K)),where=se[:,None]>1e-15)
    signs=np.random.default_rng(281126).choice([-1,1],size=(8192,K))
    critical=float(np.quantile(abs(signs@coeff.T).max(axis=1),.95,method="higher"))
    table["simultaneous_margin"]=critical*se
    table["joint_low"]=table.gain-critical*se
    table["joint_high"]=table.gain+critical*se
    table["old_gain_in_new_interval"]=(table.original_gain>=table.joint_low)&(table.original_gain<=table.joint_high)
    registry=[]
    for (m,s,v,c),gg in table.groupby(["market","schedule","version","claim"],sort=False):
        p=gg.iloc[0]
        assert p.control==("retained_equal" if c=="down_pinball" else "pooled")
        stable=(gg.gain.gt(0)&gg.worst_missing_point.gt(0)&gg.positive_years.ge(3)).all()
        tier=("replicated" if stable and gg.joint_low.gt(0).all() else
              "nominal" if stable and p.point_low>0 else "did_not_replicate")
        registry.append(dict(market=m,schedule=s,version=v,claim=c,tier=tier,known=p.known,forecast=p.forecast,
            principal=p.control,original_gain=p.original_gain,new_gain=p.gain,point_low=p.point_low,point_high=p.point_high,
            joint_low=p.joint_low,joint_high=p.joint_high,old_gain_in_new_interval=p.old_gain_in_new_interval,
            principal_positive_years=p.positive_years,min_positive_years=gg.positive_years.min(),
            min_joint_low=gg.joint_low.min(),min_missing_point=gg.worst_missing_point.min(),ex2020_gain=p.ex2020))
    reg=pd.DataFrame(registry)
    for filename,records in (("REGISTRY",reg),("CONTRASTS",table),("ABSOLUTE_SCORES",abs_scores),("CALIBRATION",diagnostics),
            ("CALIBRATION_BINS",binrows),("BANDS",tail),("ECONOMICS",econ),("SHADOW_SIDES",shadows),
            ("COVERAGE",coverage),("CLOCK_COVARIATES",shifts)):
        d.save_csv(d.ROOT/(filename+".csv"),pd.DataFrame(records))
    primary=reg[reg.schedule.eq("separate")&reg.version.eq("frozen")]
    d.save(d.ROOT/"RESULTS.json",dict(primary_claims=len(primary),primary_tiers=primary.tier.value_counts().to_dict(),
        all_schedule_versions=len(reg),all_tiers=reg.tier.value_counts().to_dict(),matched_contrasts=len(table),
        shared_four_week_blocks=K,draws=len(signs),critical=critical))
    print(primary[["market","claim","tier","new_gain","joint_low","joint_high"]].to_string(index=False))


if __name__=="__main__":
    main()
