"""Next-session log-range forecasts, region-specific and pooled, on common support."""
import sys
from pathlib import Path
from io import BytesIO
import common as c
from rulers import build as rulers
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

USPATH=Path("D:/US/coordination/us-hma-2020-unfunded-20261127-019f6b7b-v1/STAGED")
WIT=Path("D:/US/coordination/us-hma-2020-source-reconciliation-repeat-20261127-019f6b7b-v2/LIVE/WITNESS.json")
POINTER=Path("D:/pm-task-evidence/equity-daily-data-pointers-20261129-pm-01/PRE2022_RANGE_PROJECTION.md")
COLS=["r","fast","slow","fast_sd","slow_sd","ratio","weekday"]
REGIONS=["GCC","US","EURUSD","GBPUSD","USA500","USTech"]
VENUES=["SA","DU","AD","XNYS_US","FX","XNYS_CFD"]

def make_member(region,venue,member,index,values):
    d=pd.DatetimeIndex(index)
    assert d.is_unique and d.is_monotonic_increasing and d.max()<pd.Timestamp("2022-01-01")
    g=pd.DataFrame({"r":np.asarray(values,float)},index=d)
    g["fast"]=g.r.rolling(5).mean();g["slow"]=g.r.rolling(20).mean()
    g["fast_sd"]=g.r.rolling(5).std(ddof=0);g["slow_sd"]=g.r.rolling(20).std(ddof=0)
    g["ratio"]=g.fast/g.slow.clip(lower=1e-8)
    g["emp_lo"]=g.r.rolling(20).quantile(.1);g["emp_hi"]=g.r.rolling(20).quantile(.9)
    g["weekday"]=d.weekday;g["region"]=region;g["venue"]=venue;g["member"]=member
    g["date_id"]=d.to_numpy("datetime64[D]").astype(int);g["u"]=g.date_id.shift(-1)
    g["year"]=d.year
    return g.reset_index(drop=True)


def source_roster():
    assert c.digest(POINTER)=="b929c98aad4bca09219ce9a208dfbc4d1f2fdcd59753d829c48c3f9fa7bcb885"
    fx=[];proof={}
    for m in c.source.MARKETS:
        z=rulers(m)
        s=np.log(z.high/z.low).where(z.admitted)
        fx.append(make_member(m,"FX" if m in c.source.FX else "XNYS_CFD",m,z.session,s))
    ready=c.load(USPATH/"READY.json")["inputs"]
    assert c.digest(WIT)=="23698387a98d565844dd6112652896911d462b28ded8e071f3d8f973af40721d"
    witness=c.load(WIT)
    cs=rulers("USA500").session
    cal=cs[cs<="2020-12-31"]
    assert cal[cal.str.startswith("2020")].tolist()==witness["year"]
    for m,ric in (("AAPL","AAPL.OQ"),("MSFT","MSFT.OQ"),("HBI","HBI.N^L25")):
        loc=USPATH/(m+"_ANCESTRY.json");model=USPATH/(m+"_MODEL.json")
        assert c.digest(loc)==ready[ric]["ancestry"]["sha256"] and c.digest(model)==ready[ric]["model"]["sha256"]
        identity=c.load(model)["instrument"];assert identity["source_identifier"]==ric
        source=c.load(loc);assert max(z[0] for z in source)=="2020-12-31"
        a=pd.DataFrame(source,columns=["session","o","h","l","c","v"]).set_index("session").astype(float)
        assert a.index.is_unique
        w=witness["by_security"][identity["permanent_id"]]
        raw=np.asarray(w["raw_2020"],float);adj=np.asarray(w["adjusted_2020"],float)
        np.testing.assert_allclose(a.loc[witness["year"]].to_numpy(),adj,rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(np.log(raw[:,1]/raw[:,2]),np.log(adj[:,1]/adj[:,2]),rtol=1e-9,atol=1e-10)
        z=a.reindex(cal)
        ok=(z.l>0)&(z.h>=z[["o","c"]].max(axis=1))&(z.l<=z[["o","c"]].min(axis=1))&(z.v>0)
        vals=np.log(z.h/z.l).where(ok)
        fx.append(make_member("US","XNYS_US",ric,z.index,vals))
        proof[m]=dict(sha256=c.digest(loc),identity=identity["permanent_id"],retained=int(vals.count()),paired_2020=len(adj))
    cfg=c.ROOT/"GCC_PROJECTION.json"
    if cfg.exists():
        import gcc_adapter
        gcc,meta=gcc_adapter.source();fx.extend(gcc);proof["GCC"]=meta
    return pd.concat(fx,ignore_index=True),proof


def feature_set(a):
    result=a[COLS].copy()
    for r in REGIONS:result["domain_"+r]=a.region.eq(r).astype(float)
    for v in VENUES:result["venue_"+v]=a.venue.eq(v).astype(float)
    return result


def join_target(g,prices):
    lookup=prices.set_index(["region","member","date_id"]).r
    key=pd.MultiIndex.from_arrays([g.region,g.member,g.u])
    return lookup.reindex(key).to_numpy()


def fits(g):
    if len(g)<100 or g.date_id.nunique()<50:return None
    count=g.groupby(["region","date_id"],sort=False).r.transform("size").to_numpy()
    ndate=g.groupby("region",sort=False).date_id.transform("nunique").to_numpy()
    w=1/(count*ndate);w/=w.mean()
    A=feature_set(g)
    return [HistGradientBoostingRegressor(loss="quantile",quantile=q,**c.OPT).fit(A,g.y,sample_weight=w) for q in (.1,.9)]


def run(tag):
    c.verify("DAILY_DESIGN.json")
    data,proof=source_roster()
    hasgcc="GCC" in set(data.region)
    assert (tag=="with_gcc")==hasgcc
    f=data[data[COLS+["u"]].notna().all(axis=1)].copy()
    train=f[(f.year<=2016)&(f.u<c.cutoff(2016))].copy()
    train["y"]=join_target(train,data);train=train.dropna(subset=["y"])
    future=f[f.year>=2017].copy();out=future[["region","member","venue","date_id","u","year","emp_lo","emp_hi"]].copy()
    models={};counts=[]
    for r,g in train.groupby("region"):
        models[r]=fits(g)
        counts.append(dict(region=r,train_rows=len(g),train_days=g.date_id.nunique(),named_members=g.member.nunique(),first_T=int(g.date_id.min()),last_U=int(g.u.max())))
    models["all"]=fits(train)
    if hasgcc:models["equity"]=fits(train[train.region.isin(["GCC","US"])])
    for name in ("local","all","equity"):
        out[name+"_lo"]=np.nan;out[name+"_hi"]=np.nan
        for reg,sub in future.groupby("region"):
            if name=="equity" and (not hasgcc or reg not in ("GCC","US")):continue
            mods=models.get(reg if name=="local" else name)
            if mods is None:continue
            a=feature_set(sub);pred=np.sort(np.vstack([h.predict(a) for h in mods]),axis=0).clip(0)
            out.loc[sub.index,name+"_lo"]=pred[0];out.loc[sub.index,name+"_hi"]=pred[1]
    prefix=f"DAILY_{tag}_"
    buf=BytesIO();joblib.dump(models,buf,compress=3)
    c.put(c.ROOT/(prefix+"FIT.joblib"),buf.getvalue());c.save_table(prefix+"CALLS.parquet",out)
    c.save_table(prefix+"TRAIN.csv",pd.DataFrame(counts));c.save(c.ROOT/(prefix+"SOURCE.json"),proof)
    c.seal(prefix+"LOCK.json",[prefix+"FIT.joblib",prefix+"CALLS.parquet",prefix+"TRAIN.csv",prefix+"SOURCE.json","DAILY_DESIGN.json"],
           new_forward_targets_joined=0)
    print(tag,len(out),counts,flush=True)


def assess(tag):
    pref=f"DAILY_{tag}_";c.verify(pref+"LOCK.json")
    data,_=source_roster()
    out=pd.read_parquet(c.ROOT/(pref+"CALLS.parquet"));out["y"]=join_target(out,data)
    cutoff=int(np.datetime64(c.LAST,"D").astype(int))
    rows=[];vec=[];summary=[];coverage=[];daywise=[]
    for name,(a,b) in {"gate":(int(np.datetime64("2017-01-01","D").astype(int)),c.cutoff(2017)-1),
                         "forward":(int(np.datetime64("2018-01-01","D").astype(int)),cutoff)}.items():
        tab=out[(out.date_id>=a)&(out.u<=b)].copy()
        for r,sub in tab.groupby("region"):
            for scope,ss in (("all",sub),("common_2018_20",sub[sub.u<=np.datetime64("2020-12-31","D").astype(int)])):
                if name=="gate" and scope!="all":continue
                known=ss.dropna(subset=["y","local_lo","local_hi"]).copy()
                coverage.append(dict(phase=name,scope=scope,region=r,issued=len(ss),graded=len(known),
                    missing=len(ss)-len(known),members=known.member.nunique(),days=known.date_id.nunique()))
                for alg in ("emp","local","all","equity"):
                    z=known.dropna(subset=[alg+"_lo",alg+"_hi"]).copy()
                    if not len(z):continue
                    lo=z[alg+"_lo"];hi=z[alg+"_hi"];y=z.y
                    sc=hi-lo+10*((lo-y).clip(lower=0)+(y-hi).clip(lower=0))
                    dt=pd.DataFrame(dict(date_id=z.date_id,loss=sc,inside=(lo<=y)&(y<=hi),width=hi-lo)).groupby("date_id").mean()
                    summary.append(dict(phase=name,scope=scope,region=r,model=alg,rows=len(z),days=len(dt),
                        score=dt.loss.mean(),coverage=dt.inside.mean(),width=dt.width.mean()))
                    daywise.append(dt.reset_index().assign(phase=name,scope=scope,region=r,model=alg))
        h=pd.concat([x for x in daywise if x.phase.iloc[0]==name],ignore_index=True)
        rr=[];ss=[]
        for (region,scope),g in h.groupby(["region","scope"]):
            piv=g.pivot(index="date_id",columns="model",values="loss")
            for alg,base in (("local","emp"),("equity","local"),("all","local")):
                if alg not in piv or base not in piv:continue
                rr.append(dict(phase=name,region=region,scope=scope,test=alg,control=base));ss.append(piv[base]-piv[alg])
        c.save_table(pref+name+"_CONTRASTS.csv",c.interval_table(rr,ss,name))
    c.save_table(pref+"METRICS.csv",pd.DataFrame(summary));c.save_table(pref+"COVERAGE.csv",pd.DataFrame(coverage))
    c.save_table(pref+"DAY_SCORES.parquet",pd.concat(daywise,ignore_index=True))
    print(tag,"scored",len(summary),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="register":c.seal("DAILY_DESIGN.json",["INPUTS.json","DAILY_DESIGN.md","daily.py"],pm_projection=c.digest(POINTER),new_forward_targets_joined=0)
    elif sys.argv[1]=="fit":run(sys.argv[2])
    else:assess(sys.argv[2])
