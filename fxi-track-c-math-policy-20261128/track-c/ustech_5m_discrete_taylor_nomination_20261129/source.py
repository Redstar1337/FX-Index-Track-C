"""Date-fenced raw source, causal feature construction and separately released labels."""
from common import *
from datetime import date,datetime,timedelta,timezone
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd

sys.path.insert(0,str(NATIVE))
from fx_index import cfd_quotes as cf
from fx_index import track_b_features as bfeat
sys.path.insert(0,str(DEEP))
import project_features as archive

LAST=date(2021,12,20)
LOW=date(2012,12,1)
COLUMNS=["bid_open","bid_high","bid_low","bid_close","ask_open","ask_high","ask_low","ask_close","bid_vol"]
SOURCE17="a78f230f0280b68b25800a880c6b2e2e01b849860f05f8ca714610da0353f635"
R2_HASH="8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a"


def sources():
    pin(BASE17/"SOURCE_USTech.json",SOURCE17)
    m=read(BASE17/"SOURCE_USTech.json")["files"]
    for n in ["PREFIX_USTech.parquet","CALENDAR_USTech.csv"]:
        pin(BASE17/n,m[n])
    pin(R2/"DELIVERY.json",R2_HASH)
    for n in ["SESSIONS_USTech.parquet","leg_sources.py"]:
        pin(R2/n,read(R2/"DELIVERY.json")["files"][n])
    pin(DEEP/"project_features.py","9e3f9b3fd0801c53e1263782b220602e5cae6569e0c9805b8ba7e0ad084f6a6a")
    ref="482443ddc5774150d9b35dc48a8c557ed8c19cdc"
    pins={}
    for src in ["fx_index/track_b_features.py","fx_index/cfd_quotes.py"]:
        bb=subprocess.check_output(["git","-C",str(NATIVE),"show",f"{ref}:{src}"])
        local=(NATIVE/src).read_bytes()
        assert bb.replace(b"\r\n",b"\n")==local.replace(b"\r\n",b"\n")
        pins[src]=sha256(local).hexdigest()
    return {"native_commit":ref,"native_files":pins,"source17":SOURCE17,"r2":R2_HASH,"snapshot":SNAP,
            "archive_module":sha(DEEP/"project_features.py"),"project_partition":archive.manifest()["04_development_tapes/USTech-5m/COMPLETE.json"]}


def roster():
    cal=pd.read_csv(BASE17/"CALENDAR_USTech.csv")
    cal=cal[cal.clock_supported]
    s=pd.read_parquet(R2/"SESSIONS_USTech.parquet",columns=["date_id","session","year","admitted","adr"])
    g=cal.merge(s,on=["date_id","session","year"],validate="one_to_one")
    assert len(g)==len(cal) and g.admitted.all() and g.session.max()==LAST.isoformat()
    assert (g.ny_end==g.ny_start+390).all()
    return g


class Snapshot:
    def __init__(self):
        f=pin(RAW/"SNAPSHOT.json",SNAP)
        meta=read(f)
        assert meta["symbol"]=="USATECHIDXUSD"
        self.rows={r["path"]:r for r in meta["files"]}
        self.inputs={}

    def day(self,d):
        if not LOW<=d<=LAST:
            raise ValueError(f"Date outside the study: {d}")
        result=np.full((1440,9),np.nan)
        roles=[f"{d.year}/{d.month-1:02d}/{d.day:02d}/{s}_candles_min_1.bi5" for s in ("BID","ASK")]
        if not all(k in self.rows for k in roles):
            self.inputs[d.isoformat()]=[self.rows.get(k,{}).get("sha256") for k in roles]
            return result
        bid,ask=[cf._read_side(RAW,self.rows[k]) for k in roles]
        self.inputs[d.isoformat()]=[self.rows[k]["sha256"] for k in roles]
        keep=(bid["volume"]>0)&(ask["volume"]>0)&(ask["open"]>=bid["open"])&(ask["close"]>=bid["close"])
        for i,arr in enumerate([bid,ask]):
            for j,field in enumerate(["open","high","low","close"]):
                result[keep,4*i+j]=arr[field][keep].astype(float)/1000
        result[keep,8]=bid["volume"][keep].astype(float)
        return result


def midnight(d):
    return int(datetime(d.year,d.month,d.day,tzinfo=timezone.utc).timestamp()//60)


def main_lines(closes,clock):
    adjacent=np.r_[False,np.diff(clock)==5]
    main=bfeat.local_dema(closes,adjacent,12)-bfeat.local_dema(closes,adjacent,24)
    signal=bfeat.local_dema(main,adjacent,9)
    return main,signal,main-signal


def shared_fixture():
    from importlib.util import module_from_spec,spec_from_file_location
    checker=pin(FIXTURE/"check_export.py","6678890b4ce29cef3e945026decfb7e470a3fdb715be47dae5122c1311200158")
    reference=pin(FIXTURE/"CLOSES_AND_EXPECTED.csv","9c60815af99e0e0a6e58abf07f7949f2f596aca540018bce543a307d71fe3518")
    spec=spec_from_file_location("shared_macd_checker",checker)
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    rows=mod.read(reference)
    clocks=pd.to_datetime([r["completed_at_utc"] for r in rows],utc=True).asi8//(60*10**9)
    main,signal,gap=main_lines(np.array([float(r["bid_close"]) for r in rows]),clocks)
    result=[{"completed_at_utc":r["completed_at_utc"],"main":m,"signal":s,"gap":g} for r,m,s,g in zip(rows,main,signal,gap,strict=True)]
    good=mod.check(result,rows,[("main","main"),("signal","signal"),("gap","gap")])
    bad=mod.check(result,rows,[("gap","main")])
    assert not good["failures"] and bad["failures"]["gap as main"]["count"]==119
    return {"correct_all_fields":good,"deliberate_substitution":bad,"shared_csv_sha256":sha(reference),"checker_sha256":sha(checker)}


def wma(x,n):
    w=np.arange(1.,n+1)
    return np.r_[np.full(n-1,np.nan),np.convolve(x,w[::-1],mode="valid")/w.sum()]


def native_fields(data):
    t,op,high,low,cl,vol=data.T
    t=t.astype(np.int64)
    adjacent=np.r_[False,np.diff(t)==5]
    age=bfeat.age_of_path(adjacent)
    main,_,_=main_lines(cl,t)
    prev=bfeat.lag(cl)
    tr=np.where(adjacent,np.maximum(high,prev)-np.minimum(low,prev),np.nan)
    tr20=bfeat.rolling(tr,20)
    ms=bfeat.divide(bfeat.slope(main),tr20).astype(np.float32)
    hma=wma(2*wma(cl,10)-wma(cl,20),4)
    hd=np.where(age>=24,hma-bfeat.lag(hma),np.nan)
    denom=bfeat.rolling(vol,20,"sum")
    vw=np.where(age>=20,cl-bfeat.divide(bfeat.rolling(cl*vol,20,"sum"),denom),np.nan)
    ret=np.where(adjacent,np.log(cl/prev),np.nan)
    w=np.lib.stride_tricks.sliding_window_view(ret,21)
    u=w[:,:-1]-w[:,:-1].mean(axis=1,keepdims=True)
    v=w[:,1:]-w[:,1:].mean(axis=1,keepdims=True)
    den=np.sqrt((u*u).sum(axis=1)*(v*v).sum(axis=1))
    corr=np.r_[np.full(20,np.nan),bfeat.divide((u*v).sum(axis=1),den)]
    return pd.DataFrame({"slope_recon":ms,"hma_delta":hd,"vw_delta":vw,"autocorr":corr},index=t)


def yearly_features(year,reg,snap):
    rows={r.session:r for r in reg[reg.year==year].itertuples(index=False)}
    first=date(year-1,12,1)
    last=min(date(year,12,31),LAST)
    pieces,states=[],[]
    for stamp in pd.date_range(first,last):
        d=stamp.date(); s=d.isoformat()
        day=snap.day(d); base=midnight(d)
        blocks=day.reshape(288,5,9)
        use=np.isfinite(blocks[:,:,0]).all(axis=1)
        if use.any():
            g=blocks[use]
            pieces.append(np.column_stack([base+np.flatnonzero(use)*5+5,g[:,0,0],g[:,:,1].max(axis=1),g[:,:,2].min(axis=1),
                                           g[:,-1,3],g[:,:,8].sum(axis=1)]))
        if s in rows:
            row=rows[s]
            start=row.ny_start-base
            core=day[start:start+390]
            ok=(core[:,4]>core[:,0])
            bh=np.maximum.accumulate(np.where(ok,core[:,1],np.nan))
            bl=np.minimum.accumulate(np.where(ok,core[:,2],np.nan))
            offs=np.arange(5,356,5)
            ran=(bh[offs-1]-bl[offs-1])/row.adr if row.adr>0 else np.full(len(offs),np.nan)
            states.append(pd.DataFrame({"date":s,"date_id":row.date_id,"year":year,"t":row.ny_start+offs,
                "offset":offs,"consumed":ran,"session_end":row.ny_end,"adr":row.adr}))
    f=pd.concat(states,ignore_index=True)
    native=native_fields(np.concatenate(pieces))
    f=f.join(native,on="t",validate="one_to_one")
    borrowed,seen=archive.lookup("USTech",5,f.t.to_numpy(np.int64),1,fields=("macd_slope","rads_level"))
    f[["macd_slope","rads_level"]]=borrowed.to_numpy()
    x=f.slope_recon.to_numpy();y=f.macd_slope.to_numpy()
    assert np.array_equal(np.isfinite(x),np.isfinite(y)),(year,"native mask")
    ok=np.isfinite(x)
    gap=np.abs(x[ok]-y[ok])
    assert not np.any((x[ok]>0)!=(y[ok]>0)) and gap.max()<3e-7,(year,gap.max())
    old=pd.read_parquet(BASE17/"PREFIX_USTech.parquet",filters=[("frame","==",5),("year","==",year)],
                 columns=["date_id","t","feature_supported","elapsed_sin","elapsed_cos","spread_bps","volatility30","last_source_start_minute"])
    f=f.merge(old,on=["date_id","t"],validate="one_to_one",how="left")
    assert f.feature_supported.notna().all() and f.last_source_start_minute.eq(f.t-1).all()
    f["log_vol"]=np.log1p(f.volatility30)
    for name,column,thresh,eq in zip(BITS,["macd_slope","hma_delta","consumed","rads_level","vw_delta","autocorr"],
                                    [0.,0.,.5,0.,0.,0.],[False,False,True,False,False,False],strict=True):
        val=f[column].to_numpy()
        f[name]=np.where(np.isfinite(val),(val>=thresh if eq else val>thresh).astype(float),np.nan)
    f["eligible"]=f.feature_supported&f[BITS].notna().all(axis=1)
    f["side"]=np.sign(f.hma_delta).fillna(0).astype(np.int8)
    return f,dict(year=year,scheduled=len(f),eligible=int(f.eligible.sum()),native_mapped=int(seen.sum()),native_slope_checked=int(ok.sum()),
                  max_abs_native_slope_error=float(gap.max()),slope_bit_errors=0,
                  **{f"missing_{k}":int(f[k].isna().sum()) for k in BITS})


def prepare():
    verify("DESIGN_LOCK.json")
    bindings=sources()
    guard=shared_fixture()
    corpus=roster();snap=Snapshot();frames=[];support=[]
    for year in range(2013,2022):
        f,info=yearly_features(year,corpus,snap);frames.append(f);support.append(info)
    panel=pd.concat(frames,ignore_index=True).sort_values("t").reset_index(drop=True)
    assert not panel.t.duplicated().any() and panel.groupby("date").size().eq(71).all()
    assert panel.date.nunique()==len(corpus) and panel[panel.year>=2018].date.nunique()==975
    pqout("PREFIX.parquet",panel);csvout("FEATURE_SUPPORT.csv",pd.DataFrame(support))
    jout("ASOF_DAY_BINDINGS.json",snap.inputs);pin(RAW/"SNAPSHOT.json",SNAP)
    seal("PREFIX_LOCK.json",["DESIGN_LOCK.json","source.py","PREFIX.parquet","FEATURE_SUPPORT.csv","ASOF_DAY_BINDINGS.json"],
         sources=bindings,shared_macd_fixture=guard,scheduled=len(panel),scope=[panel.date.min(),panel.date.max()],
         economic_or_event_outcomes_constructed=0)
    print("Prefix",len(panel),"eligible",int(panel.eligible.sum()),"forward",int(panel.loc[panel.year>=2018,"eligible"].sum()),flush=True)


def mark_window(candle,offset):
    # The right endpoint supplies only its opening. Inner/outer envelope is based on paired marginal extrema.
    q=candle[offset+1:offset+32]
    live=q[:,4]>q[:,0]
    midpoint=(q[:,0]+q[:,4])/2
    q0=midpoint[0] if live[0] else np.nan
    q1=midpoint[-1] if live[-1] else np.nan
    if not np.isfinite(q0):
        return 0,1,q0,q1
    lo_bar=q0*(1-.0025);hi_bar=q0*(1+.0025)
    prior=q[:-1]
    bo,bh,bl,bc,ao,ah,al,ac=prior[:,:8].T
    op=(bo+ao)/2;cl=(bc+ac)/2
    qh=(bh+al)/2;ql=(bl+ah)/2
    guaranteed_min=np.minimum.reduce([qh,ql,op,cl,al]);guaranteed_max=np.maximum.reduce([qh,ql,op,cl,bh])
    outer_min=(bl+al)/2;outer_max=(bh+ah)/2
    final=bool(live[-1] and (q1<=lo_bar or q1>=hi_bar))
    certain=bool(final or (live[:-1]&((guaranteed_min<=lo_bar)|(guaranteed_max>=hi_bar))).any())
    possible=bool(certain or not live.all() or (live[:-1]&((outer_min<=lo_bar)|(outer_max>=hi_bar))).any())
    return int(certain),int(possible),q0,q1


def label(phase):
    verify("PREFIX_LOCK.json")
    if phase=="train":
        verify("METHOD_LOCK.json")
        allowed=range(2013,2017)
    elif phase=="forward":
        verify("FORECAST_LOCK.json")
        allowed=range(2018,2022)
    else:
        raise ValueError(phase)
    snap=Snapshot()
    grid=roster()
    out=[]
    for row in grid[grid.year.isin(allowed)].itertuples(index=False):
        d=date.fromisoformat(row.session)
        day=snap.day(d)
        start=row.ny_start-midnight(d)
        core=day[start:start+390]
        for offset in range(5,356,5):
            lo,hi,entry,end=mark_window(core,offset)
            out.append((row.session,row.date_id,row.year,row.ny_start+offset,lo,hi,entry,end))
    data=pd.DataFrame(out,columns=["date","date_id","year","t","ylo","yhi","mid_entry","mid_exit"])
    assert len(data) and (data.ylo<=data.yhi).all() and not data.t.duplicated().any()
    name=f"{phase.upper()}_LABELS.parquet"
    pqout(name,data)
    pin(RAW/"SNAPSHOT.json",SNAP)
    seal(phase.upper()+"_LABEL_LOCK.json",["source.py",name,"PREFIX_LOCK.json","METHOD_LOCK.json" if phase=="train" else "FORECAST_LOCK.json"],
         dates=[data.date.min(),data.date.max()],scheduled=len(data),resolved=int(data.ylo.eq(data.yhi).sum()),
         sources_in_asof_index=same_sources(snap.inputs),only_declared_years=list(allowed))
    print(phase,len(data),"resolved",int(data.ylo.eq(data.yhi).sum()),flush=True)


def same_sources(now):
    earlier=read(ROOT/"ASOF_DAY_BINDINGS.json")
    assert all(earlier[k]==v for k,v in now.items())
    return True


if __name__=="__main__":
    if sys.argv[1:]==["prefix"]:
        prepare()
    elif len(sys.argv)==2:
        label(sys.argv[1])
    else:
        raise SystemExit("Use prefix, train or forward")
