"""Independent checks of path construction, genuine side support, fitted outputs and inference."""

from asym_data import BASE,HIST,MENUS,PARENT,ROOT,SIGNED,SYMBOLS,FX,MIN,Tape,digest,fdata,labels,load,save
import joblib
import numpy as np
import pandas as pd


def source_targets(tape,y):
    t=y.decision_ms.to_numpy()
    def indices(a):
        ix=tape.index.get_indexer(a.ravel()).reshape(a.shape)
        j=np.maximum(ix,0)
        return j,(ix>=0)&tape.valid[j]
    now,now_ok=indices(t-MIN)
    ix,ok=indices(t[:,None]+MIN*np.arange(15))
    ok &=now_ok[:,None]
    unit=tape.unit;x=tape.x
    tick=lambda side,kind:np.rint(x[side+"_"+kind]*unit).astype(np.int64)
    total=tick("bid","close")+tick("ask","close");base=total[now];dest=total[ix]
    high=np.maximum(np.max(np.where(ok,dest,0),axis=1),base)
    low=np.minimum(np.min(np.where(ok,dest,np.iinfo(np.int64).max),axis=1),base)
    up=1e4*np.log(high/base);down=-1e4*np.log(low/base)
    full=ok.all(axis=1)
    assert np.array_equal(full,y.complete) and np.array_equal(np.isfinite(y.partial_up),now_ok)
    np.testing.assert_allclose(y.partial_up[now_ok],up[now_ok],atol=4e-12,rtol=1e-10)
    np.testing.assert_allclose(y.partial_down[now_ok],down[now_ok],atol=4e-12,rtol=1e-10)
    np.testing.assert_allclose(y.u[full],up[full],atol=4e-12);np.testing.assert_allclose(y.d[full],down[full],atol=4e-12)
    assert np.array_equal(y.dominance,np.where(full,1+np.sign(high*low-base**2),-1))
    assert np.array_equal(y.terminal,np.where(ok[:,-1],1+np.sign(dest[:,-1]-base),-1))
    cc=1e4*np.log(dest/base[:,None]);bo=y.b.to_numpy()
    expected=np.full(len(t),-1)
    for i in range(len(t)):
        if not np.isfinite(bo[i]):continue
        for j in range(15):
            if not ok[i,j]:break
            if abs(cc[i,j])>=bo[i]:
                expected[i]=2 if cc[i,j]>0 else 0
                break
        else:expected[i]=1
    assert np.array_equal(expected,y["first"])
    data=tape.data
    pair=[]
    for offset in (1,16):
        pp,valid=indices(t+offset*MIN)
        bb,aa=data.bid_open.values[pp],data.ask_open.values[pp]
        if tape.market not in FX:valid&=aa>bb
        pair.append((np.where(valid,bb,np.nan),np.where(valid,aa,np.nan)))
    (be,ae),(bx,ax)=pair
    for n,v in zip(("entry_bid","entry_ask","exit_bid","exit_ask"),(be,ae,bx,ax)):np.testing.assert_allclose(y[n],v,atol=0,rtol=0,equal_nan=True)
    for s,name in ((1,"long"),(-1,"short")):
        if tape.market in FX:
            entry,exit_=(ae,bx) if s==1 else (be,ax)
            cash=1e4*(s*(exit_/entry-1)-.00005*(1+exit_/entry))
        else:
            point=5 if tape.market=="USA500" else 2;mid0=(ae+be)/2;mid1=(ax+bx)/2
            cash=1e4*(s*(mid1-mid0)*point-(4.97 if point==5 else 2.72))/((mid0+s*.375)*point)
        np.testing.assert_allclose(cash,y[name],atol=4e-11,rtol=0,equal_nan=True)
    has=np.isfinite(ae)&np.isfinite(ax)
    assert np.array_equal(y.profitable,np.where(has,np.where(y.short>0,0,np.where(y.long>0,2,1)),-1))


def history_check(tape,f):
    c=tape.data
    for row in f.iloc[::83].itertuples():
        q=c.loc[np.arange(row.decision_ms-60*MIN,row.decision_ms,MIN)]
        price=np.r_[float(q.iloc[0].ask_open+q.iloc[0].bid_open),q.ask_close.to_numpy()+q.bid_close.to_numpy()]
        change=np.diff(np.log(price))
        for h,n in ((15,"semivar15"),(60,"semivar60")):
            r=change[-h:];v=r@r
            s=((np.maximum(r,0)**2).sum()-(np.minimum(r,0)**2).sum())/v if v>0 else 0.
            assert abs(s-getattr(row,n))<2e-8
        for start,n in ((30,"prior_skew15"),(45,"last_skew15")):
            subset=price[start:start+16]
            u=np.log(subset.max()/subset[0]);d=np.log(subset[0]/subset.min())
            s=(u-d)/(u+d) if u+d>0 else 0.
            assert abs(s-getattr(row,n))<2e-8
    return len(f.iloc[::83])


def check_actions(market,f,z,arm):
    g=z[arm+".gross_bps"]
    if market in FX:
        ask=f.at_ask.to_numpy();bid=f.at_bid.to_numpy();ratio=1+g/1e4
        a=ratio*bid/ask;c=ratio*ask/bid
        long=1e4*((a-1)-.00005*(1+a));short=1e4*((1-c)-.00005*(1+c))
    else:
        point=5 if market=="USA500" else 2;m=f.m0.to_numpy();cost=4.97 if point==5 else 2.72
        long=(g*point*m-1e4*cost)/(point*(m+.375));short=(-g*point*m-1e4*cost)/(point*(m-.375))
    np.testing.assert_allclose(long,z[arm+".long_value"],atol=4e-11,rtol=1e-10)
    np.testing.assert_allclose(short,z[arm+".short_value"],atol=4e-11,rtol=1e-10)
    np.testing.assert_equal(np.select([long>0,short>0],[1,-1],0),z[arm+".action"])


def model_replay(market,frame,f,z):
    p=ROOT/f"FITS_{market}_{frame}.joblib"
    assert digest(p)==load(ROOT/f"CELL_{market}_{frame}.json")["files"][p.name]
    bundle=joblib.load(p);st=bundle["stages"][2018];cols=BASE+HIST
    x=f[cols].values
    vals=[np.maximum(.025,np.expm1(st[k].predict(x))) for k in ("qu","qd","pq")]
    np.testing.assert_allclose(vals[0],z["raw_up"]);np.testing.assert_allclose(vals[1],z["raw_down"])
    share=np.clip(vals[0]/(vals[0]+vals[1]),.1,.9)
    np.testing.assert_allclose(2*share-1,z["tilt"],atol=1e-12)
    np.testing.assert_allclose(vals[2]*st["pool_scale"],z["matched_width"])
    with np.load(PARENT/f"PRED_{market}_{frame}.npz") as reference:
        assert np.array_equal(z["decision_ms"],reference["t"])
        np.testing.assert_allclose(reference["L.v.base"][:,3],z["width"],atol=1e-12)
    for w in (z["width"],z["matched_width"]):np.testing.assert_allclose(w*2*share+w*2*(1-share),2*w,atol=1e-12)
    meta=f.copy()
    for n in ("tilt","width","amount"):meta[n]=z[n]
    for arm,m in bundle["models"].items():
        xx=meta[m["columns"]].values
        for outcome,(clf,classes,n) in m["classifier"].items():
            restore=np.full((len(xx),3),.5)
            if clf is None:restore[:,classes[0]]+=n
            else:restore[:,clf.classes_]+=n*clf.predict_proba(xx)
            restore/=n+1.5
            np.testing.assert_allclose(restore,z[arm+"."+outcome],atol=2e-12)
        orientation=[]
        for s in (1,-1):
            coeff=np.array([s if key in SIGNED else 1 for key in m["columns"]])
            orientation.append(m["pay"].predict(np.c_[xx*coeff,np.repeat(s,len(xx))]))
        np.testing.assert_allclose(f.b.to_numpy()*(orientation[0]-orientation[1])/2,z[arm+".gross_bps"],atol=1e-12)
        check_actions(market,f,z,arm)
    info=load(ROOT/f"CELL_{market}_{frame}.json")
    assert info["meta_last_label_ms"]<info["first_rehearsal_ms"]<info["first_forward_ms"]
    for year,stage in info["stages"].items():
        start=int(pd.Timestamp(str(year)+"-01-01",tz="UTC").timestamp()*1000)
        assert stage["train_last_label_ms"]<stage["cal_last_label_ms"]<start


def loss_pin(y,q):
    return np.maximum(.9*(y-q),-.1*(y-q))


def main():
    seal=load(ROOT/"FORWARD_SEAL.json")
    for n,h in seal["files"].items():assert digest(ROOT/n)==h
    for n,h in load(ROOT/"IMPLEMENTATION.json")["files"].items():assert digest(ROOT/n)==h
    contrasts=pd.read_csv(ROOT/"CONTRASTS.csv");ann=pd.read_csv(ROOT/"ANNUAL.csv");tier=pd.read_csv(ROOT/"REGISTRY.csv")
    reg_support=pd.read_parquet(ROOT/"REHEARSAL_SUPPORT.parquet");scores=pd.read_csv(ROOT/"ECONOMICS.csv")
    clock_weeks=set();by_id={};checked_actions=0;checked_labels=0;checks=0
    for m in SYMBOLS:
        tape=Tape(m);yfull=labels(m,"forward");source_targets(tape,yfull);checked_labels+=len(yfull)
        for fr in (5,15):
            raw=fdata(m,fr);e=raw[raw.eligible&raw.year.ge(2018)];f=e[e.joint].reset_index(drop=True)
            y=yfull.set_index("decision_ms").loc[f.decision_ms].reset_index()
            with np.load(ROOT/f"PRED_{m}_{fr}.npz",allow_pickle=False) as obj:z={n:obj[n] for n in obj.files}
            model_replay(m,fr,f,z);checks+=history_check(tape,f)
            checked_actions+=len(f)*len(MENUS)
            rr=raw[raw.joint&raw.year.eq(2017)].reset_index(drop=True)
            with np.load(ROOT/f"REHEARSAL_{m}_{fr}.npz",allow_pickle=False) as r:
                assert np.array_equal(rr.decision_ms,r["decision_ms"])
                for arm in MENUS:
                    check_actions(m,rr,r,arm);checked_actions+=len(rr)
                    for s,side in ((1,"long"),(-1,"short")):
                        use=r[arm+".action"]==s
                        row=reg_support[(reg_support.market==m)&reg_support.frame.eq(fr)&reg_support.arm.eq(arm)&reg_support.side.eq(side)].iloc[0]
                        assert int(use.sum())==row.orders
                        assert len(set(pd.to_datetime(rr.decision_ms[use],unit="ms",utc=True).dt.strftime("%G-%V")))==row.active_weeks
            w=pd.to_datetime(f.decision_ms,unit="ms",utc=True).dt.strftime("%G-%V").to_numpy()
            ew=pd.to_datetime(e.decision_ms,unit="ms",utc=True).dt.strftime("%G-%V").to_numpy();clock_weeks.update(ew)
            for row in contrasts[(contrasts.market==m)&contrasts.frame.eq(fr)].itertuples():
                if row.family=="band":
                    budget,control=row.control.split("_",1)
                    w0=z["width" if budget=="retained" else "matched_width"]
                    m1=z["tilt"];m0={"equal":np.zeros(len(f)),"slot":z["slot_tilt"],"swapped":-m1}[control]
                    u=y.u.to_numpy()/z["b"];d=y.d.to_numpy()/z["b"]
                    du=loss_pin(u,w0*(1+m0))-loss_pin(u,w0*(1+m1));dd=loss_pin(d,w0*(1-m0))-loss_pin(d,w0*(1-m1))
                    v=du if row.claim=="band_up" else dd if row.claim=="band_down" else (du+dd)/2
                    den=pd.Series(np.isfinite(v).astype(int)).groupby(w).sum()
                elif row.family=="direction":
                    target,metric=row.claim.rsplit("_",1);tv=y[target].to_numpy(int);valid=tv>=0
                    if target in ("dominance","first"):valid&=y.complete.to_numpy()
                    pa=z["split."+target];pb=z[row.control+"."+target]
                    if metric=="log":
                        k=np.maximum(tv,0);v=np.log(pa[np.arange(len(y)),k]/pb[np.arange(len(y)),k])
                    else:
                        j=2 if metric=="upper" else 0
                        v=(pb[:,j]-(tv==j))**2-(pa[:,j]-(tv==j))**2
                    v=np.where(valid,v,np.nan);den=pd.Series(valid.astype(int)).groupby(w).sum()
                else:
                    side=row.claim.split("_")[1]
                    def eval_side(arm):
                        pos=z[arm+".action"].copy() if arm!="cash" else np.zeros(len(y),int)
                        if side=="long":pos=np.maximum(pos,0)
                        if side=="short":pos=np.minimum(pos,0)
                        return pos,np.select([pos==1,pos==-1],[y.long,y.short],default=0.)
                    a,va=eval_side("split");b,vb=eval_side(row.control);v=np.where(a==b,0.,va-vb)
                    den=pd.Series(np.ones(len(ew))).groupby(ew).sum()
                num=pd.Series(np.nan_to_num(v,nan=0.)).groupby(w).sum()
                assert abs(float(num.sum()/den.sum())-row.gain)<2e-10
                by_id[row.id]=(num,den)
    allw=sorted(clock_weeks)
    n=np.stack([by_id[i][0].reindex(allw,fill_value=0).values for i in contrasts.id]).T
    d=np.stack([by_id[i][1].reindex(allw,fill_value=0).values for i in contrasts.id]).T
    rng=np.random.default_rng(20261128);boot=[]
    for _ in range(2000):
        s=rng.choice(len(allw),len(allw),replace=True);boot.append(n[s].sum(axis=0)/d[s].sum(axis=0))
    boot=np.stack(boot);se=boot.std(axis=0,ddof=1);mean=n.sum(axis=0)/d.sum(axis=0)
    for fam,v in contrasts.groupby("family"):
        idx=v.id.to_numpy();choose=idx[se[idx]>1e-12]
        critical=np.quantile(np.max(abs((boot[:,choose]-mean[choose])/se[choose]),axis=1),1-.05/3)
        np.testing.assert_allclose(v.joint_low,mean[idx]-critical*se[idx],atol=1e-9)
        np.testing.assert_allclose(v.joint_high,mean[idx]+critical*se[idx],atol=1e-9)
    positive=ann.assign(wins=ann.gain.gt(0)).groupby("id").wins.sum()
    assert np.array_equal(positive.loc[contrasts.id],contrasts.positive_years)
    for r in tier.itertuples():
        g=contrasts[(contrasts.market==r.market)&contrasts.frame.eq(r.frame)&contrasts.claim.eq(r.claim)]
        enough=True
        if r.family=="economics":
            s=r.claim.split("_")[1];side_list=["long","short"] if s=="both" else [s]
            for side in side_list:
                sel=reg_support[(reg_support.market==r.market)&reg_support.frame.eq(r.frame)&reg_support.arm.eq("split")&reg_support.side.eq(side)]
                z=scores[(scores.market==r.market)&scores.frame.eq(r.frame)&scores.arm.eq("split")&scores.side.eq(side)]
                enough &= sel.active_weeks.iloc[0]>=4 and z[z.period=="all"].active_weeks.iloc[0]>=16 and (z[z.period!="all"].orders>0).sum()>=3
            enough &=g.unknown.sum()==0
        tier_name="not_selected" if enough else "unsupported_or_incomplete"
        if enough and g.positive_years.min()>=3:
            if g.joint_low.min()>1e-12:tier_name="lead"
            elif g.gain.min()>1e-12 and g[g.control==r.principal_control].point_low.iloc[0]>1e-12:tier_name="watch"
        assert r.tier==tier_name
    proof={"status":"PASS","raw_forward_market_timestamps":checked_labels,"history_samples":checks,
         "rehearsal_and_forward_actions_verified":checked_actions,"joint_intervals_reproduced":len(contrasts),
         "registry_decisions_reconstructed":len(tier),"weeks":len(allw),"retained_width_reproduced_all_cells":True}
    save(ROOT/"VERIFICATION.json",proof);print(proof)


if __name__=="__main__":main()
