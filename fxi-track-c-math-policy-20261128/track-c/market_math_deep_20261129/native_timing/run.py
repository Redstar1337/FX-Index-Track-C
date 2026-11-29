"""Mark unchanged USTech timing forecasts against separate native futures observations."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import native_sources as ns
from project_features import digest
WAVE=HERE.parents[1]/"market_math_wave1_20261129"
sys.path.insert(0,str(WAVE))
import common as c
from rulers import build as rulers
import numpy as np
import pandas as pd
from numba import njit

MODELS=[("hazard_price","direct_price"),("hazard_indicators","direct_indicators"),
        ("hazard_price","time_vol"),("hazard_indicators","time_vol")]
def save(name,obj):c.save(HERE/name,obj)
def table(name,f):
    if name.endswith(".csv"):c.save_csv(HERE/name,f)
    else:c.save_frame(HERE/name,f)

def register():
    save("DESIGN.json",dict(utc=c.utc(),new_native_evaluation_labels=0,files={n:digest(HERE/n) for n in ("PROTOCOL.md","run.py")},
      source_receipt=digest(HERE.parent/"NATIVE_SOURCE_AUDIT.json"),parent_protocol=digest(HERE.parent/"07_hazard"/"PROTOCOL.md")))

def guarded(day):
    t=pd.Timestamp(day)
    if t.month not in (3,6,9,12):return False
    first=t.replace(day=1);third=first+pd.Timedelta(days=(4-first.weekday())%7+14)
    return third-pd.Timedelta(days=10)<=t<=third

@njit
def outcomes(ohlc,minute_offsets,sides,daily,days,delta):
    mask=np.zeros(len(sides),np.uint8)
    for i in range(len(sides)):
        t=minute_offsets[i];s=sides[i];n=len(ohlc);adr=daily[days[i]]
        if t<1 or t>=n or not np.isfinite(ohlc[t-1,3]) or not np.isfinite(adr):continue
        if t+15>=n or not np.isfinite(ohlc[t+1,0]):mask[i]=7;continue
        width=np.log1p(.2*adr/ohlc[t-1,3]);ep=ohlc[t+1,0]+s*delta
        up=s*ep*np.exp(s*width);dn=s*ep*np.exp(-s*width)
        for j in range(t+1,t+16):
            o,h,l,cl=ohlc[j]
            if not np.isfinite(o):mask[i]=7;break
            opening=s*o-delta
            if opening>=up:mask[i]=1;break
            if opening<=dn:mask[i]=2;break
            if j==t+15:mask[i]=4;break
            best=(h if s==1 else -l)-delta;worst=(l if s==1 else -h)-delta
            if best>=up or worst<=dn:
                mask[i]=int(best>=up)+2*int(worst<=dn);break
    return mask

def scores(v,mask,test,ctrl):
    p=v[[f"{test}_15_{i}" for i in range(3)]].to_numpy(float)
    q=v[[f"{ctrl}_15_{i}" for i in range(3)]].to_numpy(float)
    ok=(mask>0)&np.isfinite(p).all(axis=1)&np.isfinite(q).all(axis=1)
    p=p[ok];q=q[ok];m=mask[ok]
    if not len(m):return 0,0,pd.DataFrame(columns=["resolved","worst","best"])
    assert np.allclose(p.sum(axis=1),1) and np.allclose(q.sum(axis=1),1)
    delta=(q*q-p*p).sum(axis=1)[:,None]+2*(p-q)
    bits=(m[:,None]&(1<<np.arange(3)))!=0
    unique=bits.sum(axis=1)==1
    d=pd.DataFrame(dict(date_id=v.date_id.to_numpy()[ok],resolved=np.where(unique,delta[np.arange(len(m)),bits.argmax(axis=1)],np.nan),
        worst=np.min(np.where(bits,delta,np.inf),axis=1),best=np.max(np.where(bits,delta,-np.inf),axis=1))).groupby("date_id").mean()
    return len(m),int(unique.sum()),d

def run():
    seal=c.load(HERE/"DESIGN.json")
    assert all(digest(HERE/k)==v for k,v in seal["files"].items())
    parent=HERE.parent/"07_hazard";fp=parent/"FORECAST_LOCK.json"
    lock=c.load(fp);call=parent/"CALLS_USTech.parquet"
    assert digest(call) in json.dumps(lock)
    z,source=ns.bars("NQ");last=int(z.index[-1]);first=int(z.index[0])
    mat=np.full((last-first+1,4),np.nan);mat[z.index.to_numpy()-first,:]=z[["open","high","low","close"]].to_numpy()
    d=rulers("USTech");d=d[d.open_minute.ge(first-1440)&d.open_minute.le(last)].copy().reset_index(drop=True)
    width=np.full(len(d),np.nan)
    for i,day in enumerate(d.itertuples()):
        a=day.open_minute-first;b=day.close_minute-first
        if a<0 or b>len(mat) or b<=a:continue
        if np.isfinite(mat[a:b]).all():width[i]=mat[a:b,1].max()-mat[a:b,2].min()
    d["native_width"]=width;d["native_adr"]=d.native_width.shift(1).rolling(14,min_periods=14).mean()
    d["guard"]=d.session.map(guarded);d["di"]=d.index
    q=pd.read_parquet(call);q=q[q.year.ge(2018)&(q.decision<=last-15)&q.issued].copy()
    q=q.merge(d[["date_id","di","guard","admitted","open_minute","native_adr"]],on="date_id",validate="many_to_one")
    assert q.admitted.all() and np.array_equal(q.decision,q.open_minute+q.t)
    q=q[~q.guard].reset_index(drop=True)
    rows=[];vectors=[];coverage=[];agreements=[]
    cf=pd.read_parquet(c.bound(WAVE,"FORWARD_USTech_5.parquet"),columns=["date_id","t","side","eq15"]) if (WAVE/"DELIVERY.json").exists() else None
    q=q.merge(cf,on=["date_id","t","side"],validate="one_to_one")
    for kind,delta in (("matched_pad",.375),("trade_price",0.)):
        m=outcomes(mat,(q.decision-first).to_numpy(int),q.side.to_numpy(int),d.native_adr.to_numpy(),q.di.to_numpy(int),delta)
        for phase,z1 in q.groupby("offset"):
            mask=m[z1.index];both=np.isin(mask,[1,2,4])&z1.eq15.isin([1,2,4]).to_numpy()
            agreements.append(dict(basis=kind,offset=phase,known_both=int(both.sum()),same=int((z1.eq15.to_numpy()[both]==mask[both]).sum())))
            for (yr,g) in z1.groupby("year"):
                my=m[g.index];coverage.append(dict(basis=kind,offset=phase,year=yr,issued=len(g),admitted_scale=g.native_adr.notna().sum(),scorable=int((my>0).sum()),resolved=int(np.isin(my,[1,2,4]).sum()),ambiguous=int(np.isin(my,[3,7]).sum())))
            for test,ctrl in MODELS:
                n,res,vec=scores(z1,mask,test,ctrl)
                if n:
                    for k in ("resolved","worst","best"):
                        rows.append(dict(basis=kind,offset=phase,test=test,control=ctrl,assignment=k,scorable=n,resolved=res))
                        vectors.append(vec[k])
    all_scores=[]
    for k in ("resolved","worst","best"):
        ix=[i for i,r in enumerate(rows) if r["assignment"]==k]
        all_scores.append(c.interval_table([rows[i] for i in ix],[vectors[i] for i in ix],"forward"))
    table("NATIVE_TIMING_SCORES.csv",pd.concat(all_scores,ignore_index=True));table("COVERAGE.csv",pd.DataFrame(coverage));table("CFD_CLASS_AGREEMENT.csv",pd.DataFrame(agreements))
    save("RESULT.json",dict(utc=c.utc(),source=source,parent_lock_sha256=digest(fp),calls_sha256=digest(call),admitted_off_roll_calls=len(q),
       with_native_adr=int(q.native_adr.notna().sum()),family_size_per_assignment=len(all_scores[0]),latest_raw_price_minute=last))
if __name__=="__main__":register() if sys.argv[1]=="register" else run()
