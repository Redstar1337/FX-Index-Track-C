"""Once-per-week AWR14 and daily US signed terminal/gap forecast screens."""
from io import BytesIO
import sys
import common as c
from daily import USPATH,USPATH as US
from rulers import build
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from score import proper_delta
import joblib
import numpy as np
import pandas as pd

WCOL=["span","last","q10","q20","weekday","left"]
XCOL=["one_abs","five_abs","twenty_abs","vol","scale","weekday"]
SIGNED=["one","five","twenty"]
TARGETS=["gap","h1","h3","h5"]

def weekly(m,phase):
    z=build(m);rows=[]
    for week,g in z.groupby("week",sort=True):
        if len(g)<4 or week<pd.Timestamp(c.FLOOR_DATE) or week+pd.Timedelta(days=4)>pd.Timestamp(c.LAST):continue
        first=g.iloc[:3];f=first.iloc[-1];d=int(f.date_id)
        if not first.admitted.all() or first[["high","low"]].isna().any().any() or not np.isfinite([f.adr,f.adr10,f.adr20,f.awr14]).all():continue
        hi=first.high.max();lo=first.low.min();v=dict(date_id=d,year=f.year,region=m,span=(hi-lo)/f.adr,last=(f.high-f.low)/f.adr,
            q10=f.adr10/f.adr,q20=f.adr20/f.adr,weekday=pd.Timestamp(f.session).weekday(),left=len(g)-3,
            use_week=(hi-lo)/f.awr14,weekly_daily=f.awr14/f.adr,u=int(g.iloc[-1].date_id))
        grade=(phase=="fit" and v["u"]<c.cutoff(2016)) or (phase=="score" and v["year"]>=2017)
        if grade:
            future=g.iloc[3:]
            if future.admitted.all() and future[["high","low"]].notna().all().all():
                v["y"]=(max(0,future.high.max()-hi)+max(0,lo-future.low.min()))/f.adr
        rows.append(v)
    return pd.DataFrame(rows)

def equities(phase):
    cs=build("USA500").session;cs=cs[cs<="2020-12-31"];frames=[]
    ready=c.load(US/"READY.json")["inputs"]
    for sym,ric in (("AAPL","AAPL.OQ"),("MSFT","MSFT.OQ"),("HBI","HBI.N^L25")):
        path=US/(sym+"_ANCESTRY.json");assert c.digest(path)==ready[ric]["ancestry"]["sha256"]
        a=pd.DataFrame(c.load(path),columns=["session","o","h","l","c","v"]).set_index("session").astype(float).reindex(cs)
        ok=(a.l>0)&(a.h>=a[["o","c"]].max(axis=1))&(a.l<=a[["o","c"]].min(axis=1))&(a.v>0)
        a=a.where(ok);ix=pd.to_datetime(a.index);log=np.log(a.c);r=log.diff()
        f=pd.DataFrame(dict(date_id=ix.to_numpy("datetime64[D]").astype(int),year=ix.year,member=sym,weekday=ix.weekday,
               one=r,five=r.rolling(5).sum(),twenty=r.rolling(20).sum(),vol=r.rolling(20).std(),scale=np.log(a.h/a.l).rolling(5).mean()),index=a.index)
        for k in SIGNED:f[k+"_abs"]=f[k].abs()
        for k in TARGETS:
            n=int(k[1:]) if k!="gap" else 1
            f["u_"+k]=f.date_id.shift(-n)
            grade=f["u_"+k].lt(c.cutoff(2016)) if phase=="fit" else f.year.ge(2017)
            i=np.flatnonzero(grade.to_numpy()&f["u_"+k].notna().to_numpy());target=np.full(len(f),np.nan)
            end=np.log(a.o.to_numpy()[i+n]) if k=="gap" else log.to_numpy()[i+n]
            target[i]=end-log.to_numpy()[i]
            f["y_"+k]=target
        frames.append(f.reset_index(drop=True))
    return pd.concat(frames,ignore_index=True)

def fit():
    ws=[];models={};counts=[]
    for m in c.source.MARKETS:
        d=weekly(m,"fit")
        if not len(d):counts.append(dict(region=m,task="weekly",fit=0));continue
        tr=d[d.u.lt(c.cutoff(2016))].dropna(subset=["y"]) if "y" in d else d.iloc[:0]
        out=d[d.year>=2017].drop(columns=["y"],errors="ignore").copy()
        for model,cols in (("ordinary",WCOL),("awr",WCOL+["use_week","weekly_daily"])):
            if len(tr)<20:out[model]=np.nan;continue
            obj=HistGradientBoostingRegressor(loss="quantile",quantile=.8,max_iter=32,max_leaf_nodes=3,min_samples_leaf=8,l2_regularization=5.,early_stopping=False,random_state=291129)
            obj.fit(tr[cols],tr.y);models[(m,model)]=obj
            out[model]=obj.predict(out[cols]) if len(out) else np.array([])
        counts.append(dict(region=m,task="weekly",fit=len(tr),issued=len(out)));ws.append(out)
    c.save_table("WEEKLY_CALLS.parquet",pd.concat(ws,ignore_index=True))
    s=equities("fit").dropna(subset=XCOL+SIGNED);calls=[]
    for target in TARGETS:
        tr=s[s["u_"+target].lt(c.cutoff(2016))].dropna(subset=["y_"+target])
        yy=tr["y_"+target];y=np.where(yy>0,0,np.where(yy<0,1,2))
        pred=s[s.year.ge(2017)&s["u_"+target].notna()].copy()
        out=pred[["date_id","year","member","u_"+target]].rename(columns={"u_"+target:"u"});out["target"]=target
        for name,cols in (("ordinary",XCOL),("signed",XCOL+SIGNED)):
            mu=tr[cols].mean();sigma=tr[cols].std().replace(0,1)
            reg=LogisticRegression(C=.25,max_iter=250).fit((tr[cols]-mu)/sigma,y,sample_weight=c.weights(tr.date_id))
            models[("US",target,name)]=(mu,sigma,reg);p=np.zeros((len(pred),3))
            p[:,reg.classes_]=reg.predict_proba((pred[cols]-mu)/sigma)
            for i in range(3):out[name+str(i)]=p[:,i]
        counts.append(dict(region="US",task=target,fit=len(tr),issued=len(out)));calls.append(out)
    c.save_table("SWING_CALLS.parquet",pd.concat(calls,ignore_index=True));c.save_table("LONGER_TRAIN.csv",pd.DataFrame(counts))
    b=BytesIO();joblib.dump(models,b,compress=3);c.put(c.ROOT/"LONGER_MODELS.joblib",b.getvalue())
    c.seal("LONGER_LOCK.json",["longer.py","FOLLOWUP_DESIGN.md","SWING_CALLS.parquet","WEEKLY_CALLS.parquet","LONGER_TRAIN.csv","LONGER_MODELS.joblib"],new_forward_labels_joined=0)
    print(counts,flush=True)

def score():
    c.verify("LONGER_LOCK.json");c.verify("FORECAST_LOCK.json")
    wx=pd.read_parquet(c.ROOT/"WEEKLY_CALLS.parquet");y=[weekly(m,"score") for m in c.source.MARKETS]
    lab=pd.concat([v for v in y if len(v)],ignore_index=True)
    wx=wx.merge(lab[["region","date_id","y"]],on=["region","date_id"],validate="one_to_one")
    eq=pd.read_parquet(c.ROOT/"SWING_CALLS.parquet");ey=equities("score")
    roster=[]
    for phase in ("gate","forward"):
        rows=[];vec=[];rs=[];vs=[]
        for m in c.source.MARKETS:
            f=wx[(wx.region==m)&c.periods(wx,phase)]
            f=f[f.u<(c.cutoff(2017) if phase=="gate" else np.datetime64(c.LAST,"D").astype(int)+1)]
            z=f.dropna(subset=["ordinary","awr","y"])
            roster.append(dict(phase=phase,region=m,issued=len(f),scored=len(z)))
            if len(z)<10:continue
            a=z.y-z.awr;b=z.y-z.ordinary;v=lambda r:np.maximum(.8*r,-.2*r)
            rows.append(dict(market=m,test="awr",control="ordinary",candidate_quantile_coverage=(a<=0).mean(),control_quantile_coverage=(b<=0).mean(),unit="ADR14"));vec.append(pd.Series((v(b)-v(a)).to_numpy(),index=z.date_id))
        for k,sub in eq.groupby("target"):
            z=sub.merge(ey[["member","date_id","y_"+k]],on=["member","date_id"],validate="one_to_one")
            z=z[c.periods(z,phase)&z.u.lt(c.cutoff(2017) if phase=="gate" else np.datetime64(c.LAST,"D").astype(int)+1)]
            y=z["y_"+k];mask=np.where(y.isna(),7,np.where(y>0,1,np.where(y<0,2,4)))
            for name,g in [("three_names",z)]+list(z.groupby("member")):
                idx=z.index.get_indexer(g.index)
                p=lambda s:g[[s+str(i) for i in range(3)]].to_numpy()
                proper_delta(rs,vs,dict(market="US",name=name,target=k,flat=int((mask[idx]==4).sum())),g,p("signed"),p("ordinary"),mask[idx])
        c.save_table(f"WEEKLY_{phase}.csv",c.interval_table(rows,vec,phase));c.save_table(f"SWING_{phase}.csv",c.interval_table(rs,vs,phase))
    c.save_table("WEEKLY_SUPPORT.csv",pd.DataFrame(roster))

if __name__=="__main__":fit() if sys.argv[1]=="fit" else score()
