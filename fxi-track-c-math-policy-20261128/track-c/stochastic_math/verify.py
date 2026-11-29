"""Independent readback of native history, marks, decisions, and registered comparisons."""
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import t as student
import history as h

ANCHOR = pd.Timestamp("2018-01-01",tz="UTC").value // 1_000_000
TAU = np.array((.1,.5,.9))


def equal(left,right,atol=2e-9):
    np.testing.assert_allclose(left,right,rtol=2e-10,atol=atol,equal_nan=True)


def verify_marks(market,tape,frame,f):
    t=f.decision_ms.to_numpy()
    def extract(times, kind):
        ix=tape.index.get_indexer(times)
        i=np.maximum(ix,0)
        valid=(ix>=0)&tape.valid[i]
        bid=tape.x["bid_"+kind][i]
        ask=tape.x["ask_"+kind][i]
        return ((np.rint(bid*tape.unit)+np.rint(ask*tape.unit)).astype(np.int64),
                np.where(valid,bid,np.nan),np.where(valid,ask,np.nan),valid)
    x0,_,_,k0=extract(t-h.MIN,"close")
    x1,_,_,k1=extract(t+(frame-1)*h.MIN,"close")
    e,eb,ea,ek=extract(t+h.MIN,"open")
    x,xb,xa,xk=extract(t+(frame+1)*h.MIN,"open")
    if market not in h.FX:
        ek &= ea>eb
        xk &= xa>xb
    endpoint=np.where(k0&k1,np.log(x1/x0)*1e4,np.nan)
    equal(endpoint,f.endpoint)
    np.testing.assert_array_equal(np.where(k0&k1,1+np.sign(x1-x0),-1),f.direction)
    np.testing.assert_array_equal(ek,f.entry_seen)
    np.testing.assert_array_equal(xk,f.exit_seen)
    for actual,expected in zip(("entry_bid","entry_ask","exit_bid","exit_ask"),(np.where(ek,eb,np.nan),
                              np.where(ek,ea,np.nan), np.where(xk,xb,np.nan), np.where(xk,xa,np.nan))):
        equal(f[actual],expected)
    start,_,_,_=extract(t,"open")
    minute=t[:,None]+np.arange(frame)*h.MIN
    idx=tape.index.get_indexer(minute.ravel()).reshape(minute.shape)
    complete=((idx>=0)&tape.valid[idx.clip(0)]).all(axis=1)
    equal(f.event_magnitude,np.where(complete,np.abs(1e4*np.log(x1/start)),np.nan))
    em=(ea+eb)/2
    xm=(xa+xb)/2
    for sign,key in ((1,"long"),(-1,"short")):
        if market in h.FX:
            en,ex=(ea,xb) if sign==1 else (eb,xa)
            pnl=(sign*(ex/en-1)-.00005*(1+ex/en))*1e4
        else:
            multiplier,fee=(5,4.97) if market=="USA500" else (2,2.72)
            pnl=(sign*(xm-em)-fee/multiplier)*1e4/(em+sign*.375)
        equal(f[key],np.where(ek&xk,pnl,np.nan))


def history_check(market,tape,frame,inputs):
    tz=ZoneInfo("Europe/London" if market in h.FX else "America/New_York")
    opening=time(8) if market in h.FX else time(9,30)
    duration=540 if market in h.FX else 390
    days=pd.to_datetime(inputs.decision_ms,unit="ms",utc=True).dt.tz_convert(tz).dt.date.unique()
    ends=np.concatenate([int(datetime.combine(d,opening,tz).timestamp())*1000+np.arange(frame,duration+1,frame)*h.MIN for d in days])
    cand=inputs[inputs.common]
    marked=cand.iloc[np.unique(np.linspace(0,len(cand)-1,27,dtype=int))]
    for row in marked.itertuples():
        k=int(np.searchsorted(ends,row.decision_ms))
        assert ends[k]==row.decision_ms
        ee=ends[max(0,k-95):k+1]
        grid=ee[:,None]+np.arange(-frame,0)*h.MIN
        assert grid.max()<row.decision_ms
        pos=tape.index.get_indexer(grid.ravel()).reshape(grid.shape)
        idx=np.maximum(pos,0)
        ok=((pos>=0)&tape.valid[idx]).all(axis=1)
        def midpoint(kind, at):
            return np.rint(tape.x["bid_"+kind][at]*tape.unit) + np.rint(tape.x["ask_"+kind][at]*tape.unit)
        first=midpoint("open",idx[:,0])
        last=midpoint("close",idx[:,-1])
        # Match the source decimal midpoint conversion when an event is exactly on its threshold.
        rr=1e4*np.log((last/(2*tape.unit))/(first/(2*tape.unit)))
        rr[~ok]=np.nan
        recent=rr[-64:][::-1]
        vol=max(np.sqrt(np.nanmean(recent[:32]**2)),.03*row.s0,row.tick)
        equal(vol,row.vol)
        seed=1+int(np.floor(64*min(5,abs(recent[0])/vol)))
        n=seed
        path=[seed]
        odd=0
        for _ in range(12):
            odd+=n%2
            n=(3*n+1)//2 if n%2 else n//2
            path.append(n)
        equal(row.collatz_signed_endpoint,np.sign(recent[0])*np.log(path[-1]/seed))
        equal(row.collatz_expansion,np.log(max(path)/seed))
        equal(row.collatz_signed_odd,np.sign(recent[0])*odd/12)
        for label,mul in (("standard",1.),("rotated",np.sqrt(10))):
            counts=np.zeros((2,9),int)
            for ret in np.asarray(recent)[np.isfinite(recent)&(recent!=0)]:
                # Decimal scientific notation identifies the first significant digit directly.
                digit=int(format(abs(ret*mul),".12e")[0])
                counts[int(ret<0),digit-1]+=1
            for i,side in enumerate(("p","n")):
                assert list(counts[i])==[getattr(row,f"{label}_{side}{d}") for d in range(1,10)]
        n=int(row.n_contig)
        w=np.array([1,21.022039638772/14.134725141735,25.010857580146/14.134725141735])*2*np.pi/16
        tt=-np.arange(1,n+1)
        H=np.column_stack([np.cos(tt[:,None]*w),np.sin(tt[:,None]*w)])/np.sqrt(6)
        kernel=H@H.T+.5*np.eye(n)
        cross=H@np.r_[np.ones(3),np.zeros(3)]/np.sqrt(6)
        y=recent[:n]/vol
        mean=cross @ np.linalg.solve(kernel,y)
        var=(1-cross@np.linalg.solve(kernel,cross))*(6+y@np.linalg.solve(kernel,y))/(6+n)
        equal(row.zeta_mean,vol*mean)
        equal(row.zeta_scale,vol*np.sqrt(var))
        for q in h.LEVELS:
            tag=h.level_name(q)
            equal(getattr(row,"threshold"+tag),np.nanquantile(abs(recent[:32]),q/100))
            age=-1
            for back in range(min(64,len(rr))):
                j=len(rr)-1-back
                prev=rr[max(0,j-32):j]
                if not np.isfinite(rr[j]) or np.isfinite(prev).sum()<24:
                    break
                if abs(rr[j])>np.nanquantile(abs(prev),q/100):
                    age=back
                    break
            assert age==getattr(row,"age"+tag),(market,frame,row.decision_ms,q,age,getattr(row,"age"+tag))
    return len(marked)


def policy_check(market, f, future, fr):
    df=f[f.frame.eq(fr)]
    calls=pd.read_parquet(h.ROOT/f"CALL_{market}_{fr}.parquet")
    merged=calls.merge(df[["decision_ms","at_bid","at_ask"]],on="decision_ms",validate="one_to_one")
    m=merged.m0.to_numpy()
    columns=[c.split(".")[0] for c in merged if c.endswith(".action")]
    for arm in columns:
        mu=merged[arm+".q50"].to_numpy()
        sigma=(merged[arm+".q90"]-merged[arm+".q10"]).to_numpy()/(2*1.2815515655446004)
        implied = m*np.exp(mu/1e4 + sigma*sigma/2e8)
        long,short=(np.empty(len(m)),np.empty(len(m)))
        if market in h.FX:
            bid,ask=merged.at_bid.to_numpy(),merged.at_ask.to_numpy()
            exbid,exask=bid*implied/m,ask*implied/m
            long=(exbid-ask)-.00005*(ask+exbid)
            short=(bid-exask)-.00005*(bid+exask)
        else:
            mult,fee=(5,4.97) if market=="USA500" else (2,2.72)
            long=(implied-m)*mult-fee
            short=(m-implied)*mult-fee
        true=np.where(long>0,1,np.where(short>0,-1,0))
        np.testing.assert_array_equal(true,merged[arm+".action"])
    return len(merged)*len(columns)


def independent_stats(m, fr, f, calls, rows, influences):
    x=f.merge(calls[calls.year.ge(2018)].drop(columns=["year","slot"]),on="decision_ms",how="left",validate="one_to_one")
    b=x.s0.to_numpy()
    blocks=((x.decision_ms.to_numpy()-ANCHOR)//(28*h.DAY)).astype(int)
    known=x.endpoint.notna().to_numpy()
    y=x.endpoint.to_numpy()
    cls=np.maximum(0,x.direction.to_numpy(int))
    for r in rows.itertuples():
        if r.metric=="net":
            def cash(arm):
                a=x[arm+".action"].fillna(0).to_numpy() if arm!="cash" else np.zeros(len(x))
                g=np.select([a>0,a<0],[x.long,x.short],default=0.)
                return a,g
            aa,pa=cash(r.arm)
            ac,pc=cash(r.control)
            g=np.where(aa==ac,0,pa-pc)
            use=np.isfinite(g)
        elif r.metric=="event_brier":
            qa=r.arm.split("_",1)[1]
            a=x["event_"+qa+"_wigner"].to_numpy()
            c=x["event_"+qa+"_"+r.control.split("_")[0]].to_numpy()
            obs=x.event_magnitude.to_numpy()
            ev=(obs>x["threshold"+qa]).to_numpy(int)
            g=(c-a)*(c+a-2*ev)
            use=np.isfinite(a)&np.isfinite(obs)
        elif r.metric=="brier":
            a=x[[r.arm+"."+k for k in ("down","tie","up")]].to_numpy()
            c=x[[r.control+"."+k for k in ("down","tie","up")]].to_numpy()
            g=(c*c-a*a).sum(axis=1)-2*(c-a)[np.arange(len(x)),cls]
            use=known&np.isfinite(b)
        else:
            g=np.zeros(len(x))
            for k,tau in zip(("q10","q50","q90"),TAU):
                def weighted(arm):
                    e=y-x[arm+"."+k].to_numpy()
                    return np.where(e>=0,tau*e,(tau-1)*e)
                g+=(weighted(r.control)-weighted(r.arm))/(3*b)
            use=known&np.isfinite(b)
        avg=np.mean(g[use])
        equal(avg,r.gain)
        assert int(use.sum())==r.paired
        idx=np.unique(blocks[use])
        influence=np.zeros(52)
        for k in idx:
            ii=use&(blocks==k)
            influence[k]=len(g[ii])*(np.mean(g[ii])-avg)/use.sum()*math.sqrt(len(idx)/(len(idx)-1))
        equal(np.linalg.norm(influence),r.se)
        for year in range(2018,2022):
            equal(np.mean(g[use&x.year.eq(year).to_numpy()]),rows.loc[r.Index,str(year)])
        influences[r.Index]=influence


def main():
    h.verify_seal("IMPLEMENTATION.json")
    h.verify_seal("FORECAST_SEAL.json")
    t=datetime.fromisoformat(h.load(h.ROOT/"FORECAST_SEAL.json")["utc"]).timestamp()
    assert all(t<(h.ROOT/f"FORWARD_{m}.parquet").stat().st_mtime for m in h.MARKETS)
    cmp=pd.read_csv(h.ROOT/"CONTRASTS.csv")
    inf=np.zeros((len(cmp),52))
    prefixes=marks=actions=0
    for m in h.MARKETS:
        tape=h.Tape(m)
        inputs=h.read_dataset("INPUT",m)
        dst=h.read_dataset("FORWARD",m)
        for fr in h.FRAMES:
            df=inputs[inputs.frame.eq(fr)]
            y=dst[dst.frame.eq(fr)].copy()
            verify_marks(m,tape,fr,y)
            marks+=len(y)
            prefixes+=history_check(m,tape,fr,df)
            actions+=policy_check(m,inputs,dst,fr)
            calls=pd.read_parquet(h.ROOT/f"CALL_{m}_{fr}.parquet")
            independent_stats(m,fr,y,calls,cmp[cmp.market.eq(m)&cmp.frame.eq(fr)],inf)
        print("Reconstructed",m,flush=True)
    scale=np.linalg.norm(inf,axis=1)
    standardized=np.divide(inf,scale[:,None],out=np.zeros_like(inf),where=scale[:,None]>1e-15)
    gen=np.random.default_rng(28081)
    ms=[np.max(abs(gen.choice([-1,1],size=(512,52))@standardized.T),axis=1) for _ in range(16)]
    crit=np.quantile(np.concatenate(ms),.95,method="higher")
    equal(crit,h.load(h.ROOT/"RESULTS.json")["critical"])
    equal(cmp.gain-crit*scale,cmp.joint_low)
    equal(cmp.gain+crit*scale,cmp.joint_high)
    reg=pd.read_csv(h.ROOT/"REGISTRY.csv")
    for r in reg.itertuples():
        c=cmp[cmp.market.eq(r.market)&cmp.frame.eq(r.frame)&cmp.metric.eq(r.metric)&cmp.idea.eq(r.idea)]
        allowed=c.support.all()
        stable=(c.gain.gt(0)&c.missing_bound.gt(0)&c.positive_years.ge(3)).all()
        tier=("unsupported_or_incomplete" if not allowed else "lead" if stable and c.joint_low.gt(0).all()
              else "watch" if stable and c.iloc[0].point_low>0 else "not_selected")
        assert tier==r.tier
    h.save(h.ROOT/"VERIFICATION.json",dict(status="PASS",raw_forward_cell_clock_marks=marks,
        independently_rebuilt_native_prefixes=prefixes,rehearsal_and_forward_decisions=actions,
        independent_simultaneous_intervals=len(cmp),registry_dispositions_checked=len(reg),
        forecast_seal_before_all_new_forward_files=True))
    print("PASS",marks,prefixes,actions,len(cmp),len(reg))


if __name__=="__main__":
    main()
