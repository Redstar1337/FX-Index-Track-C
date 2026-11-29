"""Proper probability scores on feasible path labels and separate source masks."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import leg_sources as s
from leg_models import SCALES,threshold,labels_for,fill_bounds
from ledger import intervals
from leg_models import date_number


def score(m,fr,f,yys,rows,formal,influences,calibration):
    maps=s.load(s.ROOT/"SCALE_MAP.json")
    meta=pd.read_csv(s.ROOT/f"PROB_FITS_{m}_{fr}.csv")
    for domain in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):
        mapping=maps["cells"][f"{m}_{fr}_{domain}"]
        fcast=pd.read_parquet(s.ROOT/f"PCALL_{m}_{fr}_{domain}.parquet").set_index("pid").loc[f.pid].reset_index()
        for aid,route in enumerate(s.ROUTES):
            y=yys[aid]
            for tag in ("fill",*SCALES,"clean025"):
                distance=threshold(f,tag,mapping,maps["common"]) if tag!="fill" else np.zeros(len(f))
                for kind in (("joint",) if tag=="fill" else ("joint","conditional")):
                    if tag=="fill":
                        lower,upper=fill_bounds(y);eligible=np.ones(len(f),bool)
                    else:
                        lower,upper,eligible=labels_for(y,f[domain].to_numpy(),distance,kind=="conditional",tag=="clean025")
                    key=".".join((route,tag,kind))
                    p=fcast[key+".structure"].to_numpy()
                    q=fcast[key+".price"].to_numpy()
                    roster=eligible&np.isfinite(p)&np.isfinite(q)
                    known=roster&(lower==upper)
                    real=lower[known]
                    summary=meta[meta.domain.eq(domain)&meta.route.eq(route)&meta.tag.eq(tag)&meta.condition.eq(kind)]
                    trained=bool(len(summary)==2 and summary.trained.all())
                    rec=dict(market=m,frame=fr,domain=domain,route=route,tag=tag,condition=kind,train_supported=trained,
                        parent_roster=len(f),eligible=int(eligible.sum()),forecast=int(roster.sum()),graded=int(known.sum()),
                        unknown=int((roster&~known).sum()),positive=int(real.sum()),
                        distinct_days=f.loc[known,"date_id"].nunique(),mean_ruler=float(np.mean(distance[known])) if known.any() else np.nan)
                    if known.any():
                        base=summary[summary.arm.eq("structure")].climatology.iloc[0]
                        pred=p[known];control=q[known]
                        a=(pred-real)**2;b=(control-real)**2;g=b-a
                        grid0=q*q-p*p
                        grid1=(1-q)**2-(1-p)**2
                        lower_g=np.where(lower==upper,np.where(lower==1,grid1,grid0),np.minimum(grid0,grid1))
                        rec.update(brier_structure=a.mean(),brier_price=b.mean(),brier_climatology=np.mean((base-real)**2),
                            gain=g.mean(),missing_lower=lower_g[roster].mean(),mean_prediction=pred.mean(),event_rate=real.mean(),
                            possible_frequency_low=lower[roster].mean(),possible_frequency_high=upper[roster].mean(),
                            average_precision=average_precision_score(real,pred) if real.sum()>0 else np.nan)
                        if tag!="fill" and kind=="joint":
                            factor=fcast[f"{route}.fill.joint.structure"].to_numpy()*fcast[f"{route}.{tag}.conditional.structure"].to_numpy()
                            use=known&np.isfinite(factor)
                            if use.any():rec["factorized_brier"]=np.mean((factor[use]-lower[use])**2)
                        if tag in ("025","clean025") and domain=="adr":
                            for bucket in range(10):
                                hit=known&(np.minimum((np.nan_to_num(p)*10).astype(int),9)==bucket)
                                if hit.any():
                                    calibration.append(dict(market=m,frame=fr,route=route,tag=tag,condition=kind,bin=bucket,
                                        n=int(hit.sum()),predicted=p[hit].mean(),observed=lower[hit].mean()))
                            if trained and f.loc[known,"date_id"].nunique()>=20:
                                block=(f.loc[known,"date_id"].to_numpy()-date_number("2018-01-01"))//28
                                dates=f.loc[known,"year"].to_numpy()
                                count=np.bincount(block,minlength=52);sm=np.bincount(block,weights=g,minlength=52)
                                nblock=np.count_nonzero(count)
                                if nblock>1:
                                    i=(sm-g.mean()*count)/len(g)*np.sqrt(nblock/(nblock-1))
                                    rr={**rec,"positive_years":sum(np.mean(g[dates==yr])>0 for yr in np.unique(dates))}
                                    formal.append(rr);influences.append(i)
                    rows.append(rec)


def finish(rows,formal,inf,calibration):
    s.save_csv(s.ROOT/"PROBABILITY_SCORES.csv",pd.DataFrame(rows))
    s.save_csv(s.ROOT/"PROBABILITY_CALIBRATION.csv",pd.DataFrame(calibration))
    if formal:
        f,crit=intervals(formal,inf)
        f["favorable"]=f.joint_low.gt(0)&f.missing_lower.gt(0)&f.positive_years.ge(3)
    else:f=pd.DataFrame({"favorable":[]});crit=0.
    s.save_csv(s.ROOT/"PROBABILITY_CONTRASTS.csv",f)
    return {"contrasts":len(f),"qualified":int(f.favorable.sum()),"critical":crit}
