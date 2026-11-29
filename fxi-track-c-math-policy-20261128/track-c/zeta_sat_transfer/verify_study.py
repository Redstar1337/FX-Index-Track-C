"""Independent arithmetic for clocks, projections, cash flows, probabilities and bootstrap decisions."""

from datetime import datetime,time
from zoneinfo import ZoneInfo
from itertools import product
from study_data import HERE,SYMBOLS,FX,MIN,Tape,digest,save,load
from experiment import features_for,actuals
import numpy as np
import pandas as pd
from scipy.special import zeta

P=np.array(list(product((0,1,2),repeat=3)))


def verify_quotes(tape,y):
    times=y.decision_ms.to_numpy()
    x=tape.data
    unit=tape.unit
    lookup=lambda tt:tape.index.get_indexer(tt.ravel()).reshape(tt.shape)
    p=lookup(times[:,None]-MIN*np.arange(60,0,-1))
    ok=(p>=0)&tape.valid[np.maximum(p,0)]
    q=np.maximum(p,0)
    mid=lambda kind: np.rint(x["ask_"+kind].to_numpy()*unit)+np.rint(x["bid_"+kind].to_numpy()*unit)
    o,c=mid("open"),mid("close")
    b=np.maximum(np.linalg.norm(1e4*np.log(c[q]/o[q]),axis=1)/2,2e4/c[q[:,-1]])
    np.testing.assert_allclose(b[ok.all(axis=1)],y.b[ok.all(axis=1)],rtol=1e-10)
    assert np.array_equal(ok.all(axis=1),np.isfinite(y.b))
    pos=lookup(times[:,None]+np.arange(45)*MIN)
    valid=(pos>=0)&tape.valid[np.maximum(pos,0)]
    last=lookup(times-MIN);valid&=((last>=0)&tape.valid[np.maximum(last,0)])[:,None]
    dest=c[np.maximum(pos,0)]
    denom=c[np.maximum(last,0)]
    ret=1e4*np.log(dest/denom[:,None])
    assert np.array_equal(valid[:,:15].all(axis=1),y.complete15)
    assert np.array_equal(valid.all(axis=1),y.complete45)
    for h in (5,10,15,45):
        m=valid[:,:h].all(axis=1)
        np.testing.assert_allclose(abs(ret[m,:h]).max(axis=1),y.loc[m,f"max{h}"],rtol=0,atol=7e-12)
    increments=1e4*np.log(dest[:,:15]/np.column_stack((denom,dest[:,:14])))
    m=y.complete15.to_numpy()
    np.testing.assert_allclose((increments[m]**2).sum(axis=1),y.rv15[m],rtol=1e-11,atol=1e-9)
    for i in range(len(times)):
        prefix=0;event=0;side=0
        for j in range(15):
            if not valid[i,j]:break
            prefix+=1
            if event==0 and abs(ret[i,j])>=y.b.iloc[i]:
                event=j+1;side=np.sign(ret[i,j])
        if np.isfinite(y.b.iloc[i]):
            assert (prefix,event,side)==(y.prefix.iloc[i],y.k.iloc[i],y.hit_side.iloc[i])
        else:
            assert y.k.iloc[i]==-1 and np.isnan(y.hit_side.iloc[i]) and not y.event_defined.iloc[i]
    for m,step in ((5,5),(15,15)):
        mm=y[f"complete{3*m}"].to_numpy()&np.isfinite(y.b)
        endpoint=dest[:,[step-1,2*step-1,3*step-1]]
        change=1e4*np.log(endpoint/np.column_stack((denom,endpoint[:,:2])))
        bound=.25*y.b.to_numpy()[:,None]*np.sqrt(step/5)
        tr=np.where(change>bound,2,np.where(change < -bound,0,1))
        assert np.array_equal((9*tr[:,0]+3*tr[:,1]+tr[:,2])[mm],y.loc[mm,f"path{step}"])
    for leg,offset in (("entry",1),("exit",16)):
        v=x.reindex(times+offset*MIN)
        witness=v.bid_open.notna()&(v.ask_open>=v.bid_open)
        witness &= v.same_ms_price_conflict.eq(False) if tape.market in FX else (v.ask_open>v.bid_open)&(v.bid_volume>0)&(v.ask_volume>0)
        assert np.array_equal(witness,y[leg+"_seen"])
        for side in ("bid","ask"):
            np.testing.assert_allclose(np.where(witness,v[side+"_open"],np.nan),y[leg+"_"+side],atol=0,rtol=0,equal_nan=True)
    for name,s in (("long",1),("short",-1)):
        if tape.market in FX:
            e,xx=(y.entry_ask,y.exit_bid) if s==1 else (y.entry_bid,y.exit_ask)
            cash=1e4*(s*(xx/e-1)-.00005*(1+xx/e))
        else:
            point=5 if tape.market=="USA500" else 2
            em=(y.entry_ask+y.entry_bid)/2;xm=(y.exit_ask+y.exit_bid)/2
            e=em+.375*s;xx=xm-.375*s
            cash=1e4*((xx-e)*s*point-1.22)/(e*point)
        np.testing.assert_allclose(cash,y[name],atol=4e-11,rtol=0,equal_nan=True)


def verify_spectrum(tape,f,frame):
    zone=ZoneInfo("Europe/London" if tape.market in FX else "America/New_York")
    start=time(8) if tape.market in FX else time(9,30)
    length=540 if tape.market in FX else 390
    all_f=features_for(tape.market,frame)
    dates=pd.to_datetime(all_f.loc[all_f.eligible,"decision_ms"],unit="ms",utc=True).dt.tz_convert(zone).dt.date.unique()
    starts=np.array([int(datetime.combine(d,start,zone).timestamp())*1000 for d in dates])
    ends=(starts[:,None]+np.arange(frame,length+1,frame)*MIN).ravel()
    x=tape.x;witnesses=0
    for a in f.iloc[::83].itertuples():
        stop=np.searchsorted(ends,a.decision_ms,side="right")
        ks=ends[stop-64:stop][::-1]
        assert ks[0]==a.decision_ms
        rec=[]
        for t in ks:
            ii=tape.index.get_indexer(np.arange(t-frame*MIN,t,MIN))
            if (ii<0).any() or not tape.valid[ii].all():rec.append(np.nan);continue
            v=(np.rint(x["bid_close"][ii[-1]]*tape.unit)+np.rint(x["ask_close"][ii[-1]]*tape.unit))
            base=(np.rint(x["bid_open"][ii[0]]*tape.unit)+np.rint(x["ask_open"][ii[0]]*tape.unit))
            rec.append(1e4*np.log(v/base)/(a.b*np.sqrt(frame/15)))
        valid=np.isfinite(rec);lags=np.arange(1,65,dtype=float)
        assert valid.sum()==a.observed_native_lags
        coeff=np.asarray(rec)[valid]/np.sqrt(lags[valid] * np.sum(1/lags[valid]))
        for j,g in enumerate((14.134725141735,21.022039638772,25.010857580146)):
            z=sum(coeff*np.exp(-1j*g*np.log(lags[valid])))
            np.testing.assert_allclose([z.real,z.imag,abs(z)**2],[getattr(a,f"zero_re{j}"),getattr(a,f"zero_im{j}"),getattr(a,f"zero_amp{j}")],atol=2e-9,rtol=1e-9)
        witnesses+=1
    return witnesses


def run():
    seal=load(HERE/"FORWARD_SEAL.json")
    for n,h in seal["files"].items():assert digest(HERE/n)==h
    for n,h in load(HERE/"MODEL_CODE_SEAL.json")["files"].items():assert digest(HERE/n)==h
    source=load(HERE/"SOURCE_MODEL.json")
    assert source["source_market"]=="EURUSD" and source["source_frame"]==5 and len(source["p"]["nulls"])==200
    contrasts=pd.read_csv(HERE/"CONTRASTS.csv")
    weeks=[];maps={};tallies={"supported_cell_clocks":0,"source_label_rows_checked":0,"spectral_prefixes":0,"predicted_actions_checked":0}
    for market in SYMBOLS:
        tape=Tape(market)
        target=actuals(market,"forward")
        verify_quotes(tape,target);tallies["source_label_rows_checked"]+=len(target)
        for frame in (5,15):
            data=features_for(market,frame);eligible=data[(data.year>=2018)&data.eligible];f=eligible[eligible.joint].reset_index(drop=True)
            y=target.set_index("decision_ms").loc[f.decision_ms].reset_index()
            predfile=np.load(HERE/f"PRED_{market}_{frame}.npz")
            pr={n:predfile[n] for n in predfile.files};predfile.close()
            tallies["spectral_prefixes"]+=verify_spectrum(tape,f,frame)
            tallies["supported_cell_clocks"]+=len(f)
            ww=pd.to_datetime(f.decision_ms,unit="ms",utc=True).dt.strftime("%G-%V")
            we=pd.to_datetime(eligible.decision_ms,unit="ms",utc=True).dt.strftime("%G-%V")
            weeks.extend(we)
            assert np.array_equal(pr["t"],f.decision_ms)
            for prefix,model in (("S",source),("L",load(HERE/f"LOCAL_{market}_{frame}.json"))):
                eg=np.asarray(model["w"]["edges"]);g=np.searchsorted(eg,f.activity)
                s=np.asarray(model["w"]["zeta"])[g]
                for k in (1,8,15):
                    p=(k+3.)**(-s)/zeta(s,4.)
                    np.testing.assert_allclose(pr[prefix+".w.zeta"][:,k-1],p,atol=2e-12,rtol=0)
                for key,cal in model["calibration"].items():
                    arr=pr[prefix+"."+key]
                    if key.startswith("d."):sig=2*arr-1
                    elif key.startswith("p."):sig=arr@((P-1).sum(axis=1)/3)
                    else:sig=arr[:,-3]-arr[:,-2]
                    edge=(cal["a"]+cal["w"][0]*np.clip((sig-cal["mu"][0])/cal["sd"][0],-8,8))*f.b.to_numpy()
                    ss=np.sign(edge)*(abs(edge)>f.cost.to_numpy())
                    assert np.array_equal(ss,pr["act."+prefix+"."+key])
                    tallies["predicted_actions_checked"]+=len(ss)
            subset=contrasts[(contrasts.market==market)&contrasts.frame.eq(frame)]
            for row in subset.itertuples():
                if row.metric=="net":
                    def action(k):
                        return np.zeros(len(y),int) if k=="cash" else pr["act."+k]
                    sa,sb=action(row.arm),action(row.control)
                    vals=[np.select([z==1,z==-1],[y.long,y.short],default=0.) for z in (sa,sb)]
                    v=np.where(sa==sb,0,vals[0]-vals[1])
                    d=pd.Series(np.ones(len(we))).groupby(we.to_numpy()).sum()
                else:
                    a,b=pr[row.arm],pr[row.control]
                    h=45 if row.metric=="path15" else 15
                    valid=y[f"complete{h}"].to_numpy()
                    if row.metric=="variance":
                        v=np.log(b[:,0]/a[:,0])+y.rv15.to_numpy()/f.b.to_numpy()**2*(1/b[:,0]-1/a[:,0])
                    elif row.metric=="band15":
                        real=y.max15.to_numpy()/f.b.to_numpy()
                        ls=lambda q:(real-q)*(.8-(real<q).astype(float))
                        v=ls(b[:,3])-ls(a[:,3])
                    else:
                        if row.metric.startswith("path"): yy=np.maximum(0,y[row.metric].to_numpy(int))
                        elif row.metric=="time":
                            yy=np.where(y.k>0,y.k-1,15);a,b=a[:,:16],b[:,:16]
                        elif row.metric=="joint15":
                            yy=np.where(y.k==0,2,np.where(y.hit_side>0,0,1));a,b=a[:,-3:],b[:,-3:]
                        else:
                            yy=y.up.fillna(0).to_numpy(int);a,b=np.c_[1-a,a],np.c_[1-b,b]
                        v=np.log(np.maximum(a[np.arange(len(yy)),yy],1e-13)/np.maximum(b[np.arange(len(yy)),yy],1e-13))
                    v=np.where(valid,v,np.nan)
                    d=pd.Series(valid.astype(float)).groupby(ww.to_numpy()).sum()
                n=pd.Series(np.nan_to_num(v,nan=0.)).groupby(ww.to_numpy()).sum()
                assert abs(n.sum()/d.sum()-row.gain)<1e-9
                maps[row.id]=(n,d)
    weeks=sorted(set(weeks))
    num=np.stack([maps[k][0].reindex(weeks,fill_value=0).to_numpy() for k in contrasts.id]).T
    den=np.stack([maps[k][1].reindex(weeks,fill_value=0).to_numpy() for k in contrasts.id]).T
    rg=np.random.default_rng(20261128)
    boot=[]
    for _ in range(2000):
        s=rg.choice(len(weeks),len(weeks),replace=True);boot.append(num[s].sum(axis=0)/den[s].sum(axis=0))
    boot=np.stack(boot);avg=num.sum(axis=0)/den.sum(axis=0);sd=boot.std(axis=0,ddof=1)
    for _,group in contrasts.groupby(["family","transfer"]):
        ii=group.id.to_numpy();ok=ii[sd[ii]>1e-12]
        crit=np.quantile(np.max(abs((boot[:,ok]-avg[ok])/sd[ok]),axis=1),.9875)
        np.testing.assert_allclose(avg[ii]-sd[ii]*crit,group.adjusted_low,atol=2e-9,rtol=1e-9)
        np.testing.assert_allclose(avg[ii]+sd[ii]*crit,group.adjusted_high,atol=2e-9,rtol=1e-9)
    save(HERE/"VERIFICATION.json",{"status":"PASS","source_model_unchanged_across_cells":True,"weekly_intervals_reproduced":len(contrasts),
         "shared_weeks":len(weeks),**tallies})
    print("verified",len(contrasts),tallies)


if __name__=="__main__":run()
