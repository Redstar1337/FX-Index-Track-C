"""Independent forward evidence: source quotes, clock/stop path replays and paired intervals."""
from datetime import datetime
import numpy as np
import pandas as pd
from numba import njit
import leg_sources as s


def close_equal(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-9,atol=4e-8,equal_nan=True)


def opens(tape,mins):
    raw=np.asarray(mins,dtype=float)
    safe=np.where(np.isfinite(raw),raw,-1).astype(np.int64)
    ix=tape.index.get_indexer(safe*s.MIN);j=ix.clip(0)
    bo=tape.x["bid_open"][j];ao=tape.x["ask_open"][j]
    ok=(ix>=0)&tape.valid[j]
    if tape.market not in s.FX:ok &= ao>bo
    return np.where(ok,bo,np.nan),np.where(ok,ao,np.nan)


def marks(m,tape,y):
    active=y[y.status.isin([1,2])].copy()
    paid=active[active.status.eq(1)].copy()
    sign=paid.side.to_numpy()
    b,a=opens(tape,paid.open_minute+paid.entry_i);bx,ax=opens(tape,paid.open_minute+paid.release_i)
    em=(a+b)/2;xm=(ax+bx)/2
    if m in s.FX:
        e=np.where(sign==1,a,b);ex=np.where(sign==1,bx,ax)
        fee=.00005*(e+ex);extra=.00001
    else:
        mult=5 if m=="USA500" else 2
        e=em+sign*.375;ex=xm-sign*.375;fee=np.full(len(e),1.22/mult);extra=.125
    gross=sign*(xm-em)/e*1e4
    execgross=(sign*(ex-e)/e)*1e4
    net=execgross-fee/e*1e4
    close_equal(e,paid.entry_px);close_equal(ex,paid.exit_px);close_equal(net,paid.net)
    stressed=(sign*(ex-e)-2*extra-fee)*1e4/(e+sign*extra)
    close_equal(stressed,paid.stress)
    close_equal((net/1e4)*e/paid.risk_px,paid.net_r)
    pp=paid[["pid","route_id"]].copy()
    pp["mid_gross"]=gross;pp["execution_cost"]=gross-execgross;pp["fees"]=fee/e*1e4;pp["net"]=net
    return pp


def independently_replay_calendar(orders,parents,y,daily):
    full=y.set_index(["pid","route_id"])
    taken=[]
    for day,g in orders.groupby("date_id",sort=False):
        end=-1
        for row in g.sort_values("decision").itertuples(index=False):
            if row.decision<=end:continue
            rr=full.loc[(row.pid,row.route_id)]
            known=np.isfinite(rr.net)
            end=int(rr.open_minute+rr.release_i) if known else int(parents.loc[row.pid,"close_minute"]-1)
            taken.append(row.pid)
    assert set(taken)==set(orders.loc[orders.selected,"pid"])
    actual=orders[orders.pid.isin(taken)]
    ds=actual.groupby("date_id").value.sum().reindex(daily.date_id,fill_value=0)
    close_equal(ds,daily.value)
    miss=actual.groupby("date_id").value.apply(lambda values:int(values.isna().sum())).reindex(daily.date_id,fill_value=0)
    np.testing.assert_array_equal(miss,daily.missing)
    return len(taken)


def scalar_side(m,raw,direction):
    sign=1 if direction==0 else -1
    bo,bh,bl,bc,ao,ah,al,ac=raw.T
    if m in s.FX:
        if sign==1:return np.column_stack([bo,bc,bl,bl,bh,bh,ao])
        return np.column_stack([-ao,-ac,-ah,-ah,-al,-al,-bo])
    o=(bo+ao)/2;c=(bc+ac)/2
    hmin=np.maximum.reduce([o,c,bh,(bh+al)/2,(bl+ah)/2])
    lmax=np.minimum.reduce([o,c,al,(bh+al)/2,(bl+ah)/2])
    phi=(bh+ah)/2;plo=(bl+al)/2;pad=.375
    if sign==1:return np.stack([o-pad,c-pad,plo-pad,lmax-pad,hmin-pad,phi-pad,o+pad],axis=1)
    return np.stack([-o-pad,-c-pad,-phi-pad,-hmin-pad,-lmax-pad,-plo-pad,-o+pad],axis=1)


def check_one(row,x,scale):
    sign=int(row.side);ss=sign*row.stop_px
    t=int(row.action_decision_i);n=len(x)-1
    if t<0 or t+1>=n:return
    e=t+1
    invalid=(np.isfinite(x[t,0]) and x[t,2]<=ss) or (np.isfinite(x[e,0]) and x[e,0]<=ss)
    if invalid:
        assert row.status==0 and row.net==0
        return
    if not np.isfinite(x[t,0]+x[e,0]):
        assert row.status==3
        return
    state=2;released=n
    for j in range(e,n+1):
        if np.isnan(x[j,0]):break
        if j==n or x[j,0]<=ss:state=1;released=j;break
        if x[j,2]<=ss:
            if np.isfinite(x[j+1,0]):state=1;released=j+1
            break
    assert state==row.status and released==row.release_i
    if not np.isfinite(scale):return
    delta=.25*scale;entry=x[e,6]
    certain=True;found=False;possible=False;clean_lo=False;clean_hi=False;first=False
    origin=x[e,0];prev=origin;travel=0.;best_adverse=0.;worst_adverse=0.
    for j in range(e,n+1):
        if np.isnan(x[j,0]):
            possible=True
            if j<n and not first and best_adverse<=.5*delta:clean_hi=True
            break
        if x[j,0]<=ss:break
        if x[j,0]-entry>=delta:
            possible=True
            if certain:found=True
        if j==n:break
        if x[j,5]-entry>=delta:possible=True
        if x[j,2]<=ss:certain=False
        if certain and x[j,4]-entry>=delta:found=True
        if x[j,3]<=ss:break
        best_adverse=max(best_adverse,entry-x[j,3]);worst_adverse=max(worst_adverse,entry-x[j,2])
        travel+=abs(x[j,1]-prev);prev=x[j,1]
        if not first and prev-entry>=delta:
            first=True
            efficiency=(prev-origin)/max(travel,1e-12)
            clean_lo=certain and efficiency>=.5 and worst_adverse<=delta/2
            clean_hi=efficiency>=.5 and best_adverse<=delta/2
    assert bool(row.mfe_lo>=delta)==found and bool(row.mfe_hi>=delta)==possible
    assert bool(row.clean_lo_025)==clean_lo and bool(row.clean_hi_025)==clean_hi


def main():
    s.verify("FORWARD_LOCK.json")
    frozen=datetime.fromisoformat(s.load(s.ROOT/"FORWARD_LOCK.json")["utc"]).timestamp()
    days=pd.read_parquet(s.ROOT/"DAILY_BOOKS.parquet")
    comp=pd.read_csv(s.ROOT/"PRIMARY_CONTRASTS.csv")
    coeff=np.zeros((len(comp),52));costs=[];paid_n=book_n=probes=0
    for m in s.MARKETS:
        tape=s.Tape(m)
        for fr in s.FRAMES:
            p=s.ROOT/f"FORWARD_{m}_{fr}.parquet"
            assert p.stat().st_mtime>frozen
            y=pd.read_parquet(p)
            money=marks(m,tape,y);paid_n+=len(money)
            parents=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet").set_index("pid")
            cell=days[days.market.eq(m)&days.frame.eq(fr)]
            for arm in ("structure","price","hash"):
                book=pd.read_parquet(s.ROOT/f"BOOK_{m}_{fr}_{arm}.parquet")
                d=cell[cell.policy.eq(arm)].reset_index(drop=True)
                book_n+=independently_replay_calendar(book,parents,y,d)
                chosen=book[book.selected&book.status.eq(1)][["pid","route_id"]].merge(money,on=["pid","route_id"],validate="one_to_one")
                costs.append(dict(market=m,frame=fr,policy=arm,priced=len(chosen),sessions=len(d),
                    gross_mid_per_session=chosen.mid_gross.sum()/len(d),spread_slip_per_session=chosen.execution_cost.sum()/len(d),
                    fees_per_session=chosen.fees.sum()/len(d),known_net_per_session=chosen.net.sum()/len(d)))
            for r in comp[comp.market.eq(m)&comp.frame.eq(fr)].itertuples():
                a=cell[cell.policy.eq("structure")].set_index("date_id")
                b=cell[cell.policy.eq(r.control)].set_index("date_id").loc[a.index]
                v=a.value-b.value;close_equal(v.mean(),r.gain)
                block=(v.index.to_numpy()-np.datetime64("2018-01-01").astype(int))//28
                ids=np.unique(block)
                for k in ids:
                    coeff[r.Index,k]=((v.to_numpy()[block==k]-v.mean()).sum()/len(v))*np.sqrt(len(ids)/(len(ids)-1))
            choices=y[y.action_decision_i.ge(0)].iloc[np.unique(np.linspace(0,y.action_decision_i.ge(0).sum()-1,65,dtype=int))]
            # Add rare unknowns, possible-only stops, and certified/uncertain clean outcomes.
            parts=[choices]+[b.head(3) for _,b in y[y.action_decision_i.ge(0)].groupby(["status","reason"],dropna=False)]
            choices=pd.concat(parts).drop_duplicates(["pid","route_id"])
            for day,group in choices.groupby("date_id"):
                first=group.iloc[0];start=int(first.open_minute);end=int(parents.loc[first.pid,"close_minute"])
                t=np.arange(start,end)*s.MIN
                pos=tape.index.get_indexer(t);ix=pos.clip(0)
                raw=np.stack([tape.x[side+"_"+k][ix] for side in ("bid","ask") for k in ("open","high","low","close")],axis=1)
                ok=(pos>=0)&tape.valid[ix]
                if m not in s.FX:ok &= raw[:,4]>raw[:,0]
                raw[~ok]=np.nan
                for row in group.itertuples(index=False):
                    scale=row.adr if np.isfinite(row.adr) else row.bid_only
                    check_one(row,scalar_side(m,raw,0 if row.side==1 else 1),scale);probes+=1
        print("Quote/math checks",m,flush=True)
    se=np.linalg.norm(coeff,axis=1);z=np.divide(coeff,se[:,None],out=np.zeros_like(coeff),where=se[:,None]>1e-14)
    draws=np.random.default_rng(29162).choice([-1,1],size=(8192,52))
    crit=np.quantile(np.max(abs(draws@z.T),axis=1),.95,method="higher")
    close_equal(comp.joint_low,comp.gain-crit*se);close_equal(comp.joint_high,comp.gain+crit*se)
    s.save_csv(s.ROOT/"COST_READBACK.csv",pd.DataFrame(costs))
    s.save(s.ROOT/"VERIFICATION.json",dict(status="PASS",reconstructed_priced_route_payoffs=paid_n,
        independent_one_position_instructions=book_n,minute_level_path_probes=probes,
        principal_intervals=len(comp),primary_critical=float(crit),forward_labels_postdate_forecast_lock=True))
    print("PASS",paid_n,book_n,probes,len(comp))


if __name__=="__main__":
    main()
