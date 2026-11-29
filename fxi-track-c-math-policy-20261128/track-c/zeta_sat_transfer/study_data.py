"""Causal inputs and independently staged historical targets for the transfer experiment."""

from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import os
import sys
for setting in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[setting]="1"

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PANEL=HERE.parent/"multi_market_ew"
sys.path.insert(0,str(PANEL))
from bind_inputs import FX, SYMBOLS, digest, load, put, save
from panel_market import MIN, Tape, calendar, save_frame

GAMMA=np.array([14.134725141735,21.022039638772,25.010857580146])
FREQUENCIES={"zero":GAMMA,"shift":GAMMA+np.pi,"fourier":np.pi*np.array([4,6,8]),"decay":np.array([0.])}
BASE=["slot1","slot2","slot3","spread_rel","mom1","mom3","mom12","location","vshort","vmid","vlong","activity"]
SCALE=["hurst_slope","scale_15"]
GATE=["curve","h_above","h_below"]
CUES=[f"cue{i}" for i in range(8)]
BITS=[f"bit{i}" for i in range(6)]


def check_parent():
    r=load(HERE/"REGISTRATION.json")
    assert digest(HERE/"PROTOCOL.md")==r["protocol_sha256"]
    assert digest(PANEL/"DELIVERY.json")==r["prior_delivery_sha256"]
    assert all(digest(PANEL/n)==h for n,h in r["source_files"].items())


def mid(tape,kind):
    u=tape.unit
    return (np.rint(tape.x["bid_"+kind]*u)+np.rint(tape.x["ask_"+kind]*u))/(2*u)


def safe_indices(tape,grid):
    shape=grid.shape
    ix=tape.index.get_indexer(grid.ravel()).reshape(shape)
    j=np.maximum(ix,0)
    return j,(ix>=0)&tape.valid[j]


def common(tape,roster):
    t=roster.decision_ms.to_numpy()
    ix,ok=safe_indices(tape,t[:,None]-np.arange(60,0,-1)*MIN)
    opening,closing=mid(tape,"open"),mid(tape,"close")
    intra=1e4*np.log(closing[ix]/opening[ix])
    last=closing[ix[:,-1]]
    b=np.maximum(np.sqrt(.25*np.sum(intra**2,axis=1)),1e4/(tape.unit*last))
    short=np.sqrt(np.sum(intra[:,-15:]**2,axis=1))
    good=roster.eligible.to_numpy()&ok.all(axis=1)
    spread=1e4*(tape.x["ask_close"][ix[:,-1]]-tape.x["bid_close"][ix[:,-1]])/last
    cost=spread+1. if tape.market in FX else (4.97/5 if tape.market=="USA500" else 2.72/2)*1e4/last
    df=roster.copy()
    df["base_ok"]=good
    for key,val in {"b":b,"m0":last,"spread_rel":spread/b,"activity":np.log(np.maximum(.03,short/b)),
                    "cost":cost}.items():
        df[key]=np.where(good,val,np.nan)
    return df


def session_bars(tape,roster,frame):
    fx=tape.market in FX
    zone=ZoneInfo("Europe/London" if fx else "America/New_York")
    session_start=time(8,0) if fx else time(9,30)
    length=540 if fx else 390
    days=pd.to_datetime(roster.loc[roster.eligible,"decision_ms"],unit="ms",utc=True).dt.tz_convert(zone).dt.date.unique()
    start=np.array([int(datetime.combine(d,session_start,zone).timestamp())*1000 for d in days])
    ends=(start[:,None]+np.arange(frame,length+1,frame)*MIN).ravel()
    session=np.repeat(np.arange(len(days)),length//frame)
    ix,ok=safe_indices(tape,ends[:,None]-np.arange(frame,0,-1)*MIN)
    good=ok.all(axis=1)
    o=mid(tape,"open")[ix[:,0]]
    closes=mid(tape,"close")[ix]
    c=closes[:,-1]
    r=1e4*np.log(c/o)
    hi=np.maximum(o,closes.max(axis=1))
    lo=np.minimum(o,closes.min(axis=1))
    return pd.Index(ends),session,good,r,hi,lo,c


def ratio_bins(x,q):
    return np.where(x>q,2,np.where(x < -q,0,1)).astype(int)


def make_frame(tape,roster,base,frame):
    ends,sess,valid,ret,hi,lo,close=session_bars(tape,roster,frame)
    t=roster.decision_ms.to_numpy()
    loc=ends.get_indexer(t)
    ix=loc[:,None]-np.arange(64)
    pos=np.maximum(ix,0)
    good=(ix>=0)&valid[pos]
    r=np.where(good,ret[pos],0.)
    b=np.where(base.base_ok,base.b,1.)
    features={}
    norm=b*np.sqrt(frame/15)
    u=r/norm[:,None]
    for n in (1,3,12):
        count=good[:,:n].sum(axis=1)
        features[f"mom{n}"]=u[:,:n].sum(axis=1)/np.sqrt(np.maximum(count,1))
    for n,name in ((4,"vshort"),(16,"vmid"),(64,"vlong")):
        energy=(u[:,:n]**2).sum(axis=1)/np.maximum(1,good[:,:n].sum(axis=1))
        features[name]=.5*np.log(np.maximum(.03**2,energy))
    amps={}
    counts={}
    for n in (1,2,4):
        rr=np.lib.stride_tricks.sliding_window_view(r,n,axis=1)
        gg=np.lib.stride_tricks.sliding_window_view(good,n,axis=1).all(axis=-1)
        ss=sess[pos]
        gg &= ss[:,:65-n]==ss[:,n-1:]
        counts[n]=gg.sum(axis=1)
        amps[n]=np.sqrt(np.sum(np.where(gg,rr.sum(axis=-1)**2,0.),axis=1)/np.maximum(counts[n],1))
    a1,a2,a4=(np.maximum(amps[n],norm*.03) for n in (1,2,4))
    h=np.clip(np.log(a4/a1)/np.log(4),-1,2)
    features.update(hurst_slope=h,scale_15=np.log(a1/b)+h*np.log(15/frame),
                    curve=np.abs(np.log(a2)-.5*(np.log(a1)+np.log(a4))),
                    h_above=np.maximum(h-.5,0),h_below=np.maximum(.5-h,0))
    recent_hi=np.where(good[:,:12],hi[pos[:,:12]],-np.inf).max(axis=1)
    recent_lo=np.where(good[:,:12],lo[pos[:,:12]],np.inf).min(axis=1)
    last_c=close[pos[:,0]]
    width=recent_hi-recent_lo
    with np.errstate(invalid="ignore",divide="ignore"):
        location=np.divide(2*(last_c-recent_lo),width,out=np.ones_like(width),where=width>0)-1
    features["location"]=location
    prior_hi=hi[pos[:,1:5]].max(axis=1)
    prior_lo=lo[pos[:,1:5]].min(axis=1)
    quiet=.25*b*np.sqrt(frame/5)
    b1,b2=ratio_bins(r[:,0],quiet),ratio_bins(r[:,1],quiet)
    cues=[(hi[pos[:,0]]>prior_hi)&(last_c<prior_hi),(lo[pos[:,0]]<prior_lo)&(last_c>prior_lo),
          (b1==2)&(b2==2),(b1==0)&(b2==0),base.activity.to_numpy()<np.log(.65),
          base.activity.to_numpy()>np.log(1.5),(location>.6)&(base.spread_rel.to_numpy()<.25),
          (location<-.6)&(base.spread_rel.to_numpy()<.25)]
    bits=[r[:,0]>0,r[:,1]>0,features["mom3"]>0,location>0,base.activity.to_numpy()>0,features["vshort"]>features["vlong"]]
    features.update({n:v.astype(int) for n,v in zip(CUES,cues)})
    features.update({n:v.astype(int) for n,v in zip(BITS,bits)})
    features.update(prev1=b1,prev2=b2)
    lags=np.arange(1,65)
    weights=lags**-.5
    total=np.sqrt(np.maximum((good*weights**2).sum(axis=1),1e-10))
    for name,freq in FREQUENCIES.items():
        z=(u*weights)@np.exp(-1j*np.outer(np.log(lags),freq))/total[:,None]
        for j in range(len(freq)):
            features[f"{name}_re{j}"]=z[:,j].real
            features[f"{name}_im{j}"]=z[:,j].imag
            features[f"{name}_amp{j}"]=abs(z[:,j])**2
    # The immediately preceding four bars used by failure cues must also be witnessed.
    supported=base.base_ok.to_numpy()&(loc>=0)&good[:,:5].all(axis=1)&(good.sum(axis=1)>=48)&(counts[4]>=8)
    df=base.copy()
    df["market"],df["frame"],df["supported"]=tape.market,frame,supported
    df["observed_native_lags"]=good.sum(axis=1)
    for slot in (1,2,3):
        df[f"slot{slot}"]=(df.slot==slot).astype(int)
    for name,values in features.items():
        df[name]=np.where(supported,values,np.nan)
    return df


def inputs(market):
    check_parent()
    tape=Tape(market)
    roster=calendar(market)
    base=common(tape,roster)
    parts=[make_frame(tape,roster,base,f) for f in (5,15)]
    intersection=parts[0].supported.to_numpy()&parts[1].supported.to_numpy()
    for part in parts:
        part["joint"]=intersection
    df=pd.concat(parts,ignore_index=True)
    path=HERE/f"INPUTS_{market}.parquet"
    save_frame(path,df)
    save(HERE/f"INPUT_SEAL_{market}.json",{"file":path.name,"sha256":digest(path),"tape":tape.receipt,
         "forward_joint":int(df[(df.frame==5)&(df.year>=2018)].joint.sum()),"data_code":digest(Path(__file__))})
    print(market,"inputs",len(df),"common forward clocks",int(df[(df.year>=2018)&(df.frame==5)].joint.sum()))


def outcomes(market,stage):
    check_parent()
    is_prior=stage=="prior_v2"
    assert is_prior or stage=="forward"
    if stage=="forward":
        proof=load(HERE/"FORWARD_SEAL.json")
        assert all(digest(HERE/n)==h for n,h in proof["files"].items())
    f=pd.read_parquet(HERE/f"INPUTS_{market}.parquet")
    f=f[(f.frame==5)&f.eligible&(f.year.lt(2018) if is_prior else f.year.ge(2018))].reset_index(drop=True)
    tape=Tape(market)
    t=f.decision_ms.to_numpy()
    ix,valid=safe_indices(tape,t[:,None]+np.arange(45)*MIN)
    prior_ix,prior_ok=safe_indices(tape,t-MIN)
    cm=mid(tape,"close")
    last=cm[prior_ix]
    assert not (t+47*MIN>=int(pd.Timestamp("2018-01-01" if is_prior else "2022-01-01",tz="UTC").timestamp())*1000).any()
    cmove=1e4*np.log(cm[ix]/last[:,None])
    minute=np.diff(cmove,axis=1,prepend=0.)
    valid &= prior_ok[:,None]
    b=f.b.to_numpy()
    data={"market":market,"decision_ms":t,"year":f.year,"b":b}
    for n in (5,10,15,45):
        ok=valid[:,:n].all(axis=1)
        data[f"complete{n}"]=ok
        data[f"max{n}"]=np.where(ok,abs(cmove[:,:n]).max(axis=1),np.nan)
        data[f"range{n}"]=np.where(ok,np.maximum(0,cmove[:,:n].max(axis=1))-np.minimum(0,cmove[:,:n].min(axis=1)),np.nan)
    data["rv15"]=np.where(data["complete15"],(minute[:,:15]**2).sum(axis=1),np.nan)
    data["up"]=np.where(valid[:,14],cmove[:,14]>0,np.nan)
    data["endpoint15"]=np.where(valid[:,14],cmove[:,14],np.nan)
    prefix=np.cumprod(valid[:,:15],axis=1).sum(axis=1)
    crossing=(abs(cmove[:,:15])>=b[:,None])&(np.arange(15)<prefix[:,None])
    k=np.where(crossing.any(axis=1),crossing.argmax(axis=1)+1,0)
    cside=np.where(k>0,np.sign(cmove[np.arange(len(t)),np.maximum(k-1,0)]),0)
    data.update(prefix=prefix,k=np.where(np.isfinite(b),k,-1),hit_side=np.where(np.isfinite(b),cside,np.nan),
                event_defined=np.isfinite(b))
    for step in (5,15):
        end=cmove[:,[step-1,2*step-1,3*step-1]]
        ok=valid[:,[step-1,2*step-1,3*step-1]]
        known=ok.copy();known[:,1:] &= ok[:,:-1]
        trits=ratio_bins(np.diff(end,axis=1,prepend=0.),.25*b[:,None]*np.sqrt(step/5))
        for j in range(3):
            data[f"digit{step}_{j}"]=np.where(known[:,j]&np.isfinite(b),trits[:,j],-1)
        data[f"path{step}"]=np.where(known.all(axis=1)&np.isfinite(b),trits@np.array([9,3,1]),-1)
    be,ae,ke,et=tape.opens(t+MIN)
    bx,ax,kx,xt=tape.opens(t+16*MIN)
    m0=(be+ae)/2; mx=(bx+ax)/2
    data.update(entry_seen=ke,exit_seen=kx,entry_bid=be,entry_ask=ae,exit_bid=bx,exit_ask=ax,
                entry_ms=et,exit_ms=xt,gross=1e4*(mx/m0-1))
    for s,n in ((1,"long"),(-1,"short")):
        if market in FX:
            e,x=(ae,bx) if s==1 else (be,ax)
            payoff=1e4*(s*(x-e)-.00005*(e+x))/e
        else:
            point,friction=(5,4.97) if market=="USA500" else (2,2.72)
            payoff=1e4*(s*(mx-m0)*point-friction)/((m0+s*.375)*point)
        data[n]=payoff
    df=pd.DataFrame(data)
    p=HERE/f"{stage.upper()}_{market}.parquet"
    save_frame(p,df)
    save(HERE/f"{stage.upper()}_SEAL_{market}.json",{"file":p.name,"sha256":digest(p),
         "last_maturity_ms":int(max(t)+47*MIN),"max_future_label_clock":45,"input_code":digest(Path(__file__))})
    print(market,stage,len(df))


if __name__=="__main__":
    action,market=sys.argv[1:]
    if action=="inputs": inputs(market)
    elif action in ("prior_v2","forward"): outcomes(market,action)
    else: raise SystemExit("inputs/prior_v2/forward MARKET")
