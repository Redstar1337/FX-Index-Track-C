"""Rebuild actions, EW pivots, cash flows, chronology and uncertainty through a second calculation."""

from decimal import Decimal
from fractions import Fraction
import os
for setting in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[setting]="1"

import numpy as np
import pandas as pd
from scipy.special import expit

from bind_inputs import FRAMES, FX, ROOT, SYMBOLS, YEARS, digest, load, save
from panel_market import MIN, Tape


def source_cash(tape,times):
    x=tape.data
    ep=x.reindex(times+MIN)
    xp=x.reindex(times+31*MIN)
    scale=tape.unit
    b0,a0,b1,a1=[v.to_numpy() for v in (ep.bid_open,ep.ask_open,xp.bid_open,xp.ask_open)]
    available=[]
    for r in (ep,xp):
        if tape.market in FX:
            ok=r.same_ms_price_conflict.eq(False).to_numpy() & (r.ask_open>=r.bid_open).to_numpy()
        else:
            ok=(r.ask_open>r.bid_open).to_numpy() & (r.ask_volume>0).to_numpy() & (r.bid_volume>0).to_numpy()
        available.append(ok)
    ok_e,ok_x=available
    known=ok_e&ok_x
    result=pd.DataFrame(index=times)
    start=np.rint(b0*scale)+np.rint(a0*scale)
    delta=np.rint(b1*scale)+np.rint(a1*scale)-start
    result["move"]=np.where(known,10_000*delta/start,np.nan)
    result["up"]=np.where(known,delta>0,np.nan)
    for s,name in ((1,"long"),(-1,"short")):
        if tape.market in FX:
            e,close=(a0,b1) if s==1 else (b0,a1)
            net=1e4*(s*(close/e-1)-.00005*(1+close/e))
        else:
            point=5 if tape.market=="USA500" else 2
            cost=4.97 if point==5 else 2.72
            entered=(a0+b0)/2+s*.375
            net=1e4*(s*delta/(2*scale)*point-cost)/(entered*point)
        result[name+"_net"]=np.where(known,net,np.nan)
    return result,ok_e,ok_x


def confirm_bases(tape,frame,data):
    g=data.loc[data.state.eq("supported") & data.year.ge(2018)]
    times=g.decision_ms.to_numpy()
    idx=tape.index.get_indexer((times[:,None]+np.arange(-13*frame,0)*MIN).ravel()).reshape(-1,13,frame)
    assert (idx>=0).all() and tape.valid[idx].all()
    hi=np.rint(tape.x["bid_high"][idx].max(axis=2)*tape.unit).astype(np.int64)
    lo=np.rint(tape.x["bid_low"][idx].min(axis=2)*tape.unit).astype(np.int64)
    active=0
    for pos,row in enumerate(g.itertuples()):
        bends=[]
        for i in range(2,11):
            high,low=hi[pos,i],lo[pos,i]
            hr,lr=hi[pos,i-2:i+3],lo[pos,i-2:i+3]
            is_high,is_low=(hr<=high).all(),(lr>=low).all()
            if is_high or is_low:
                ambiguous=(is_high and is_low) or (is_high and sum(hr==high)>1) or (is_low and sum(lr==low)>1)
                bends.append((i,1 if is_high else -1,int(high if is_high else low),ambiguous))
        if len(bends)<3:
            state="fewer_than_three"
        else:
            three=bends[-3:]
            (_,s0,u,_),(_,sa,a,_),(ib,sb,b,_)=three
            if any(p[3] for p in three):
                state="tied_or_dual"
            elif s0!=sb or sa==sb:
                state="nonalternating"
            elif not (min(u,a)<b<max(u,a) and (a-u)*sa>0):
                state="b_outside_leg"
            else:
                state="active"
        assert row.ew_state==state
        if state!="active":
            continue
        active+=1
        dates=[int(row.decision_ms-(12-k)*frame*MIN) for k,_,_,_ in three]
        assert dates==[int(row.p0_end_ms),int(row.a_end_ms),int(row.b_end_ms)]
        assert row.b_confirm_ms==dates[-1]+2*frame*MIN<=row.decision_ms
        for k,ratio in enumerate((Fraction(618,1000),Fraction(1),Fraction(1236,1000))):
            p=(b+ratio*(a-u))/tape.unit
            assert abs(float(p)-getattr(row,f"target_{k}"))<1e-11
            close=Fraction(Decimal(str(row.close_bid)))
            span=Fraction(a-u,tape.unit)
            assert abs(float(abs((close-p)/span))-getattr(row,f"ew_native_{k}"))<1e-8
            alt=p+span/16
            assert abs(float(abs((close-alt)/span))-getattr(row,f"ew_alt_{k}"))<1e-8
    return active,len(g)


def verify_fits(data,target,years_saved,yearframes,market,frame,errors):
    times=data.decision_ms.to_numpy()
    assert list(target.index)==times.tolist()
    years=data.year.to_numpy()
    supported=data.state.eq("supported").to_numpy()
    active=data.ew_state.eq("active").to_numpy()
    counter=0
    for year in YEARS:
        before=int(pd.Timestamp(f"{year}-01-01",tz="UTC").timestamp())*1000
        train=(times+32*MIN<before)&(years<year)&supported&target.up.notna().to_numpy()
        future=years==year
        info=years_saved[year][f"{market}_{frame}"]
        assert int(train.sum())==info["train"] and int((train&active).sum())==info["ew_train"]
        assert int(max(times[train])+32*MIN)==int(pd.Timestamp(info["max_training_maturity"]).timestamp()*1000)<before
        actual=yearframes[year]
        actual=actual[(actual.market==market)&actual.frame.eq(frame)]
        swing=None
        for name in ("price","swing","ordinary","fibonacci","ew_geometry","ew_ordinary","ew_fibonacci"):
            ew=name.startswith("ew_")
            spec=info["parameters"][name]
            expected=swing.copy() if ew else np.full((future.sum(),4),np.nan)
            if "parameters" in spec:
                par=spec["parameters"]
                mask=train&active if ew else train
                forward=future&active if ew else future&supported
                use=active[future] if ew else supported[future]
                X=data[par["columns"]].to_numpy(dtype=float)
                m=X[mask].mean(axis=0)
                sd=X[mask].std(axis=0)
                sd[sd==0]=1.
                np.testing.assert_allclose(m,par["mean"],rtol=1e-9,atol=1e-9)
                np.testing.assert_allclose(sd,par["sd"],rtol=1e-9,atol=1e-9)
                x=(X-m)/sd
                w=np.array(par["ridge_weights"])
                v=np.array(par["logit_weights"])
                regr=x[mask]@w.T+par["ridge_intercepts"]
                re=regr-target.loc[mask,["move","long_net","short_net"]].to_numpy()
                ce=expit(x[mask]@v+par["logit_intercept"])-target.up[mask].to_numpy()
                rg=x[mask].T@re/len(re)+.02*w.T
                lg=x[mask].T@ce/len(ce)+.02*v
                errors["ridge_gradient"]=max(errors["ridge_gradient"],float(abs(rg).max()),float(abs(re.mean(axis=0)).max()))
                errors["logit_gradient"]=max(errors["logit_gradient"],float(abs(lg).max()),float(abs(ce.mean())))
                expected[use]=np.column_stack([expit(x[forward]@v+par["logit_intercept"]),
                                                x[forward]@w.T+par["ridge_intercepts"]])
            if name=="swing":
                swing=expected
            published=actual[actual.arm.eq(name)].set_index("decision_ms").loc[times[future]]
            saved=published[["p_up","move_hat","long_hat","short_hat"]].to_numpy()
            assert np.array_equal(np.isfinite(expected),np.isfinite(saved))
            errors["forecast_values"]=max(errors["forecast_values"],float(np.nanmax(abs(expected-saved))))
            side=np.select([(expected[:,2]>np.maximum(0,expected[:,3])),
                            (expected[:,3]>np.maximum(0,expected[:,2]))],[1,-1],default=0)
            assert np.array_equal(side,published.side.to_numpy())
            counter+=len(side)
    return counter


def main():
    sources=load(ROOT/"SOURCES.json")
    for v in sources["ew_sources"].values():
        assert digest(ROOT/v["borrowed_as"])==v["sha256"]
    fs,models={},{}
    for year in YEARS:
        seal=load(ROOT/f"FORECAST_SEAL_{year}.json")
        for n,h in seal["files"].items():
            assert digest(ROOT/n)==h
        fs[year]=pd.read_parquet(ROOT/f"FORECASTS_{year}.parquet")
        models[year]=load(ROOT/f"FITS_{year}.json")
    forecasts=pd.concat(fs.values(),ignore_index=True)
    intervals=pd.read_csv(ROOT/"INTERVALS.csv")
    card=pd.read_csv(ROOT/"SCORECARD.csv")
    errors={"ridge_gradient":0.,"logit_gradient":0.,"forecast_values":0.}
    weeks=sorted(pd.to_datetime(forecasts.decision_ms,unit="ms",utc=True).dt.strftime("%G-%V").unique())
    nums,dens,stats=[],[],[]
    actions,anchors,prefixes=0,0,0
    for market in SYMBOLS:
        tape=Tape(market)
        bound=load(ROOT/f"FEATURE_SEAL_{market}.json")
        assert tape.receipt==bound["source"]
        for n,h in bound["files"].items():
            assert digest(ROOT/n)==h
        labels=pd.read_parquet(ROOT/f"LABELS_{market}.parquet").set_index("decision_ms")
        real,seen,ended=source_cash(tape,labels.index.to_numpy())
        np.testing.assert_allclose(real,labels[real.columns],atol=4e-11,rtol=0,equal_nan=True)
        assert np.array_equal(seen,labels.entry_seen) and np.array_equal(ended,labels.exit_seen)
        for frame in FRAMES:
            data=pd.read_parquet(ROOT/f"FEATURES_{market}_{frame}.parquet")
            y,_,_=source_cash(tape,data.decision_ms.to_numpy())
            n,p=confirm_bases(tape,frame,data)
            anchors+=n
            prefixes+=p
            actions+=verify_fits(data,y,models,fs,market,frame,errors)
            scope=forecasts[(forecasts.market==market)&forecasts.frame.eq(frame)&forecasts.eligible]
            sides=scope.pivot(index="decision_ms",columns="arm",values="side")
            pay={}
            for arm,s in sides.items():
                yr=real.reindex(s.index)
                v=np.select([s==1,s==-1],[yr.long_net,yr.short_net],default=0.)
                pay[arm]=pd.Series(v,index=s.index)
                cardrow=card[(card.market==market)&card.frame.eq(frame)&card.arm.eq(arm)&card.period.eq("all")].iloc[0]
                assert cardrow.orders==s.ne(0).sum() and cardrow.unresolved==sum(~np.isfinite(v))
                assert abs(np.nansum(v)/len(s)-cardrow.known_net_bps_per_eligible)<1e-10
            wi=pd.to_datetime(sides.index,unit="ms",utc=True).strftime("%G-%V")
            for fam,arm,comparators in (("generic","fibonacci",("price","swing","ordinary")),
                                       ("ew","ew_fibonacci",("price","ew_geometry","ew_ordinary"))):
                values={"absolute":pay[arm],**{"minus_"+other:(pay[arm]-pay[other]).mask(sides[arm].eq(sides[other]),0.)
                                             for other in comparators}}
                for name,v in values.items():
                    num=v.groupby(wi).sum().reindex(weeks,fill_value=0)
                    den=v.groupby(wi).size().reindex(weeks,fill_value=0)
                    nums.append(num.to_numpy())
                    dens.append(den.to_numpy())
                    saved=intervals[(intervals.market==market)&intervals.frame.eq(frame)&intervals.family.eq(fam)&intervals.comparison.eq(name)].iloc[0]
                    stats.append(saved)
                    assert int(v.isna().sum())==saved.unresolved
    num,den=np.stack(nums).T,np.stack(dens).T
    observed=num.sum(axis=0)/den.sum(axis=0)
    rg=np.random.default_rng(20261128)
    draws=[]
    for _ in range(2000):
        w=rg.choice(len(weeks),len(weeks),replace=True)
        draws.append(num[w].sum(axis=0)/den[w].sum(axis=0))
    draws=np.stack(draws)
    sd=draws.std(axis=0,ddof=1)
    keep=sd>1e-14
    critical=np.quantile(np.max(np.abs((draws[:,keep]-observed[keep])/sd[keep]),axis=1),.95)
    for i,result in enumerate(stats):
        delta=critical*sd[i] if keep[i] else 0.
        np.testing.assert_allclose([observed[i],observed[i]-delta,observed[i]+delta],
            [result.known_bps_per_eligible,result.joint_low,result.joint_high],rtol=0,atol=1e-9)
    assert errors["ridge_gradient"]<1e-7 and errors["logit_gradient"]<2e-6 and errors["forecast_values"]<1e-8
    r={"status":"PASS","checked_arm_forecasts_and_actions":actions,"independently_checked_supported_prefixes":prefixes,
       "independently_rebuilt_ew_bases_and_exact_target_triples":anchors,"joint_intervals_rebuilt":len(stats),
       "joint_critical_value":float(critical),"max_errors":errors,
       "source":"verified paired JForex minute inputs; separate pivot, exact projection, cash-flow, model and interval calculations"}
    save(ROOT/"VERIFICATION.json",r)
    print(r)


if __name__=="__main__":
    main()
