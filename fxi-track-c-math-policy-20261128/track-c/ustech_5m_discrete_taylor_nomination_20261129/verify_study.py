"""Independent checks of raw endpoints, feature states, nominations, forecasts and books."""
from common import *
from datetime import date,datetime,timedelta,timezone
from hashlib import sha256
from itertools import combinations,product
from math import ceil,log
from struct import Struct
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit,logit

REC=Struct(">5if")
ALLGROUPS=["".join(v) for k in [2,3] for v in combinations(BITS,k)]


def close(a,b,tol=5e-12):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=True)


def data_day(d,source,all_minutes=False):
    assert date(2012,12,1)<=d<=date(2021,12,20)
    names=[f"{d.year}/{d.month-1:02d}/{d.day:02d}/{s}_candles_min_1.bi5" for s in ["BID","ASK"]]
    roles=source.get(d.isoformat())
    if not roles or None in roles:
        return {}
    raw=[(RAW/k).read_bytes() for k in names]
    assert all(sha256(raw[i]).hexdigest()==roles[i] for i in [0,1])
    daybase=int(datetime(d.year,d.month,d.day,tzinfo=timezone.utc).timestamp()//60)
    obs={}
    for i,(bid,ask) in enumerate(zip(REC.iter_unpack(raw[0]),REC.iter_unpack(raw[1]),strict=True)):
        assert bid[0]==ask[0]==60*i
        # Raw format uses open, close, low, high, volume. Source prices are thousandths of a point.
        if bid[5]>0 and ask[5]>0 and ask[1]>=bid[1] and ask[2]>=bid[2]:
            obs[daybase+i]=(bid,ask)
    return obs


def audit_labels(phase,source):
    f=pd.read_parquet(ROOT/(phase+"_LABELS.parquet")).sort_values("t")
    verified=0
    for d,group in f.groupby("date"):
        rows=data_day(date.fromisoformat(d),source)
        lookup={}
        for t,(b,a) in rows.items():
            if a[1]==b[1]:
                continue
            op=b[1]+a[1];end=b[2]+a[2];cross1=b[4]+a[3];cross2=b[3]+a[4]
            lookup[t]=(op,min(op,end,cross1,cross2,2*a[3]),max(op,end,cross1,cross2,2*b[4]),b[3]+a[3],b[4]+a[4])
        for r in group.itertuples(index=False):
            start=lookup.get(r.t+1);finish=lookup.get(r.t+31)
            assert (r.mid_entry==start[0]/2000. if start else pd.isna(r.mid_entry))
            assert (r.mid_exit==finish[0]/2000. if finish else pd.isna(r.mid_exit))
            if start is None:
                expected=(0,1)
            else:
                ref=start[0];certain=False;possible=False
                outside=lambda u,v: 400*(ref-u)>=ref or 400*(v-ref)>=ref
                for minute in range(r.t+1,r.t+32):
                    m=lookup.get(minute)
                    if m is None:
                        possible=True
                    elif minute==r.t+31:
                        certain|=outside(m[0],m[0])
                    else:
                        certain|=outside(m[1],m[2])
                        possible|=outside(m[3],m[4])
                expected=(int(certain),int(certain or possible))
            assert expected==(r.ylo,r.yhi),(r.t,expected,r.ylo,r.yhi)
            verified+=1
    return verified


def weighted(x):
    return np.dot(np.arange(1,len(x)+1),x)/sum(range(1,len(x)+1))


def audit_indicators(pref,source):
    samples=[]
    # Pick by clock ordinal, independent of price and target values.
    for yr,ann in pref.groupby("year"):
        known=ann[ann.eligible]
        for i in [len(known)//5,4*len(known)//5]:
            rec=known.iloc[i];today=date.fromisoformat(rec.date)
            raw={}
            for ago in range(6,-1,-1):
                raw.update(data_day(today-timedelta(days=ago),source))
            tt=int(rec.t)
            prices=[];vol=[]
            # Consume only completed 5m bars, stopping at the first historical gap.
            while True:
                group=[raw.get(t) for t in range(tt-5,tt)]
                if any(v is None for v in group):
                    break
                prices.append(group[-1][0][2]/1000.)
                vol.append(sum(v[0][5] for v in group))
                tt-=5
            c=np.array(prices[::-1]);v=np.array(vol[::-1])
            assert len(c)>=24
            def hma(end):
                pa=c[:end]
                w=[2*weighted(pa[k-10:k])-weighted(pa[k-20:k]) for k in range(len(pa)-3,len(pa)+1)]
                return weighted(w)
            bh=hma(len(c))-hma(len(c)-1)
            vw=c[-1]-np.average(c[-20:],weights=v[-20:])
            ret=np.diff(np.log(c[-22:]))
            corr=np.corrcoef(ret[:-1],ret[1:])[0,1]
            op=int(rec.t-rec.offset)
            span=[raw[t][0] for t in range(op,int(rec.t))]
            assert len(span)==rec.offset
            consumed=(max(z[4] for z in span)-min(z[3] for z in span))/(1000*rec.adr)
            def dema(values,n):
                first=second=values[0];out=[]
                for x in values:
                    first+=(x-first)*2/(n+1);second+=(first-second)*2/(n+1)
                    out.append(2*first-second)
                return np.array(out)
            main=dema(c,12)-dema(c,24)
            slope=np.dot(main[-5:],[-2,-1,0,1,2])/10
            assert (slope>0)==bool(rec.A) and (bh>0)==bool(rec.B) and (consumed>=.5)==bool(rec.C)
            assert (rec.rads_level>0)==bool(rec.D) and (vw>0)==bool(rec.E) and (corr>0)==bool(rec.F)
            close([bh,vw,consumed,corr],[rec.hma_delta,rec.vw_delta,rec.consumed,rec["autocorr"]],3e-9)
            samples.append({"year":int(yr),"t":int(rec.t),"bits":"".join(str(int(rec[k])) for k in BITS),"prefix_bars":len(c)})
    return samples


def matrix(frame,model):
    cont=frame[CONTEXT].to_numpy(float)
    raw=cont.copy();nonfinite=~np.isfinite(raw)
    s=model["scales"]
    for j in range(raw.shape[1]):
        raw[nonfinite[:,j],j]=s["median"][j]
    raw=(raw-np.asarray(s["mean"]))/np.asarray(s["sd"])
    signs=dict(zip(BITS,(2*frame[BITS].to_numpy()-1).T))
    parts=[*[signs[k] for k in BITS],*raw.T,*nonfinite.astype(float).T]
    for g in model["groups"]:
        parts.append(np.prod([signs[k] for k in g],axis=0))
    return np.column_stack(parts)


def proba(frame,m):
    return expit(matrix(frame,m)@m["beta"]+m["intercept"])


def validate_fit(frame,m):
    assert frame.t.max()+32==m["max_fit_maturity"]
    z=frame[CONTEXT].to_numpy(dtype=float)
    med=np.array([np.nanmedian(z[:,i]) if np.isfinite(z[:,i]).any() else 0. for i in range(z.shape[1])])
    for j in range(z.shape[1]):
        z[~np.isfinite(z[:,j]),j]=med[j]
    close(med,m["scales"]["median"]);close(z.mean(axis=0),m["scales"]["mean"])
    sd=z.std(axis=0);sd[sd<=1e-12]=1
    close(sd,m["scales"]["sd"])
    x=matrix(frame,m);p=expit(x@m["beta"]+m["intercept"])
    w=(1/frame.groupby("date_id").t.transform("size")).to_numpy();w/=w.mean()
    err=w*(p-frame.ylo.to_numpy())
    grad=(x.T@err+np.array(m["beta"]))/w.sum()
    delta=max(abs(err.sum()/w.sum()),np.abs(grad).max())
    assert delta<2e-6,delta
    return float(delta)


def selection_and_forecasts(pref):
    y=pd.read_parquet(ROOT/"TRAIN_LABELS.parquet",columns=["t","ylo","yhi"])
    tr=pref.merge(y,on="t",validate="one_to_one")
    tr=tr[tr.eligible&(tr.ylo==tr.yhi)]
    oo=pd.read_parquet(ROOT/"OOF.parquet").set_index("t")
    max_grad=0.
    for fold in read(ROOT/"OOF_FITS.json"):
        yr=fold["year"];old=tr[tr.year<yr];out=tr[tr.year==yr]
        assert old.t.max()+32<out.t.min()
        max_grad=max(max_grad,validate_fit(old,fold["model"]))
        close(oo.loc[out.t,"oof"],proba(out,fold["model"]))
    close(oo.residual,oo.ylo-oo.oof);assert len(oo)==int(tr.year.ge(2014).sum())
    candidates=pd.read_csv(ROOT/"CANDIDATES.csv",float_precision="round_trip").set_index("group")
    assert list(candidates.index)==ALLGROUPS
    eligible=[];contrasts={}
    for name in ALLGROUPS:
        ds=[];counts=[]
        for yr in [2014,2015,2016]:
            q=oo[oo.year==yr]
            cell=q.groupby(list(name),sort=True).residual.agg(["mean","count"])
            vals=[]; signs=[]
            for bits in product([0.,1.],repeat=len(name)):
                if bits not in cell.index:
                    counts.append(0);vals.append(np.nan)
                else:
                    vals.append(cell.loc[bits,"mean"]);counts.append(cell.loc[bits,"count"])
                signs.append(np.prod([2*z-1 for z in bits]))
            ds.append(np.mean(np.array(vals)*signs))
        if min(counts)>=100:
            eligible.append(name)
        assert bool(candidates.loc[name,"eligible"])==(min(counts)>=100)
        close(ds,candidates.loc[name,["fold_2014","fold_2015","fold_2016"]].to_numpy(dtype=float))
        assert candidates.loc[name,"min_cell_count"]==min(counts)
        contrasts[name]=abs(np.mean(ds))
    sp=pd.read_csv(ROOT/"SPARSE_COEFFICIENTS.csv",float_precision="round_trip")
    for yr,q in oo.groupby("year"):
        z=sp[sp.fold==yr].set_index("group").loc[eligible,"coef"].to_numpy()
        mat=np.array([np.prod(2*q[list(g)].to_numpy()-1,axis=1) for g in eligible]).T
        base=logit(q.oof.to_numpy())+mat@z;y=q.ylo.to_numpy()
        intercept=brentq(lambda c:(expit(base+c)-y).mean(),-10,10)
        grad=mat.T@(expit(base+intercept)-y)/len(q)
        violations=np.where(np.abs(z)>1e-10,np.abs(grad+.0025*np.sign(z)),np.maximum(0,np.abs(grad)-.0025))
        assert np.max(violations)<5e-6
    groups=read(ROOT/"NOMINATIONS.json")["groups"]
    rng=np.random.default_rng(291129)
    rebuilt={"A":[],"B":[],"C":[],"D":[]}
    for k,cap in [(2,3),(3,2)]:
        pool=sorted(g for g in eligible if len(g)==k);kk=min(cap,len(pool))
        rebuilt["C"]+=sorted(pool,key=lambda g:(-contrasts[g],g))[:kk]
        rebuilt["B"]+=sorted(pool,key=lambda g:(-abs(sp[sp.group==g].coef.mean()),g))[:kk]
        rebuilt["D"]+=sorted(rng.choice(pool,size=kk,replace=False).tolist())
    assert rebuilt==groups
    models=read(ROOT/"MODELS.json")
    calls=pd.read_parquet(ROOT/"FORECASTS.parquet")
    calibration=pd.read_parquet(ROOT/"CALIBRATION_2017_CALLS.parquet")
    joined=pref.merge(pd.concat([calls,calibration])[["t",*ARMS]],on="t",validate="one_to_one",suffixes=("_state","_arm"))
    # Feature state names overlap arm codes A through D. Restore the original state columns on the merge.
    for m in ARMS:
        joined[m]=joined[m+"_state"]
    for m in ARMS:
        max_grad=max(max_grad,validate_fit(tr,models[m]))
        assert models[m]["groups"]==groups[m]
        v=joined[joined.eligible]
        close(v[m+"_arm"],proba(v,models[m]))
    return {"verified_model_arms":4,"oof_rows":len(oo),"training_fold_and_full_fit_max_gradient":max_grad,
            "candidate_fold_contrasts":len(ALLGROUPS)*3,"admitted_groups":len(eligible),"verified_forecasts_per_arm":int(calls.eligible.sum())}


def independent_limits(sr):
    start=date(2018,1,1);finish=date(2021,12,20)
    startday=(start-date(1970,1,1)).days;n=(finish-start).days//28+1
    signs=np.random.default_rng(291129).choice([-1.,1.],size=(8192,n))
    fc=[]
    for m,vec in sr.items():
        vec=vec.dropna();ix=(vec.index-startday)//28
        center=np.mean(vec.to_numpy());counts=pd.Series(1.,index=ix).groupby(level=0).sum()
        op=len(counts);infl=(vec-center).groupby(ix.to_numpy()).sum().reindex(range(n),fill_value=0)
        infl=infl.to_numpy()*np.sqrt(op/(op-1))/len(vec)
        scale=np.sqrt(sum(v*v for v in infl))
        fc.append((m,center,scale,np.abs(signs@(infl/scale)) if scale>1e-15 else np.zeros(8192)))
    crit=np.sort(np.max([u[3] for u in fc],axis=0))[ceil(.95*(8192-1))]
    return {m:[c,c-crit*se,c+crit*se] for m,c,se,z in fc}


def scores_and_books():
    pred=pd.read_parquet(ROOT/"FORECASTS.parquet")
    truth=pd.read_parquet(ROOT/"FORWARD_LABELS.parquet")
    j=pred.merge(truth,on=["date","t","date_id","year"],validate="one_to_one")
    q=j[j.eligible]
    report=pd.read_csv(ROOT/"PAIRED_INTERVALS.csv",float_precision="round_trip")
    for metric in ("brier","logloss"):
        for treatment in ("resolved","adverse","favorable"):
            sr={}
            for m in ["A","B","D"]:
                pp=q.C;raw=q[m]
                if metric=="brier":
                    y0=(raw-pp)*(raw+pp);y1=(raw-pp)*(raw+pp-2)
                else:
                    y0=np.log((1-pp)/(1-raw));y1=np.log(pp/raw)
                known=q.ylo==q.yhi
                g=pd.Series(np.where(q.ylo==0,y0,y1),index=q.index)
                if treatment=="resolved":
                    g=g.where(known)
                else:
                    alt=np.minimum(y0,y1) if treatment=="adverse" else np.maximum(y0,y1)
                    g=g.where(known,alt)
                sr[m]=g.groupby(q.date_id).mean()
            expected=independent_limits(sr)
            dat=report[(report.metric==metric)&(report.treatment==treatment)].set_index("comparator")
            for k,res in expected.items():
                close(dat.loc[k,["mean","low","high"]].to_numpy(float),res)
    day_book=pd.read_parquet(ROOT/"SESSION_BOOKS.parquet").set_index(["date_id","arm"])
    order_book=pd.read_parquet(ROOT/"ORDERS.parquet").set_index(["t","arm"])
    counts=0
    for d,fr in j.groupby("date_id"):
        for m in ARMS:
            pick=fr[fr.eligible&fr[m+"_flag"]&fr.side.ne(0)]
            prev=-1;normal=0.;stress=0.;un=0;selected=0
            for z in pick.itertuples(index=False):
                if z.t<=prev:
                    continue
                rec=order_book.loc[(z.t,m)]
                if np.isfinite(z.mid_entry+z.mid_exit):
                    a=z.side*(z.mid_exit-z.mid_entry)
                    nom=1e4*(a-1.36)/(z.mid_entry+z.side*.375)
                    st=1e4*(a-1.61)/(z.mid_entry+z.side*.5)
                    close([rec["net"],rec.stress],[nom,st],2e-10)
                    normal+=nom;stress+=st;prev=z.t+31
                else:
                    un+=1;prev=z.session_end-1
                assert rec.release_t==prev
                selected+=1;counts+=1
            rec=day_book.loc[(d,m)]
            close([rec.known_net,rec.known_stress],[normal,stress],2e-9)
            assert rec.unknown==un and rec.accepted==selected and rec.blocked==len(pick)-selected
    assert counts==len(order_book)
    dp=day_book.net.unstack()
    expected=independent_limits({**{m:dp.C-dp[m] for m in ["A","B","D"]},"cash":dp.C})
    intervals=pd.read_csv(ROOT/"CASH_INTERVALS.csv",float_precision="round_trip").set_index("comparator")
    for m,x in expected.items():
        close(x,intervals.loc[m,["mean","low","high"]].to_numpy(float))
    return {"probability_intervals":len(report),"cash_intervals":len(intervals),"single_position_orders":counts,"model_session_rows":len(day_book)}


def run():
    names=["DESIGN_LOCK.json","PREFIX_LOCK.json","METHOD_LOCK.json","TRAIN_LABEL_LOCK.json","FORECAST_LOCK.json","SCORER_LOCK.json","FORWARD_LABEL_LOCK.json","RESULTS_LOCK.json"]
    evidence=[verify(k) for k in names]
    times=[datetime.fromisoformat(z["utc"]) for z in evidence]
    assert all(x<y for x,y in zip(times,times[1:]))
    source=read(ROOT/"ASOF_DAY_BINDINGS.json")
    pref=pd.read_parquet(ROOT/"PREFIX.parquet")
    assert np.array_equal(pref.eligible,pref.feature_supported&pref[BITS].notna().all(axis=1))
    market={p:audit_labels(p,source) for p in ["TRAIN","FORWARD"]}
    causal=audit_indicators(pref,source)
    models=selection_and_forecasts(pref);scores=scores_and_books()
    seal("VERIFICATION.json",["verify_study.py",*names],result="PASS",numeric_raw_window_checks=market,causal_feature_samples=causal,
         payoff_and_interval_checks=scores,model_checks=models,reserve_price_bodies_opened=0)
    print("Verified",market,models,scores)


if __name__=="__main__":
    run()
