"""Independent calendar, action, original-route, raw cash and feature-prefix checks."""
from collections import defaultdict
import sys
import common as c
import numpy as np
import pandas as pd
from audit_forward import scalar_side
from bar_data import feature_day,FEATURES
from leg_watch import watch


def raw_check(row,x,adr,rate,fee,stress):
    t=int(row.t);sign=int(row.side);stop=sign*row.stop_px;entry=t+1;flat=len(x)-1
    if (np.isfinite(x[t,0]) and x[t,2]<=stop) or (np.isfinite(x[entry,0]) and x[entry,0]<=stop):
        assert row.status==0 and row.net==0
        return
    if not np.isfinite(x[t,0]+x[entry,0]):
        assert row.status==3 and np.isnan(row.net)
        return
    se=x[entry,6];exit_i=None
    for j in range(entry,flat+1):
        if not np.isfinite(x[j,0]):break
        if j==flat or x[j,0]<=stop:exit_i=j;break
        if x[j,2]<=stop:
            if np.isfinite(x[j+1,0]):exit_i=j+1
            break
    assert row.status==(1 if exit_i is not None else 2)
    if exit_i is not None:
        sx=x[exit_i,0]
        gain=(sx-se-rate*sign*(se+sx)-2*fee)*10000/(sign*se)
        stressed=(sx-se-2*stress-rate*sign*(se+sx)-2*fee)*10000/(sign*(se+stress))
        np.testing.assert_allclose([row.net,row.stress,row.entry_px,row.exit_px,row.exit_i],
                                   [gain,stressed,sign*se,sign*sx,exit_i],rtol=1e-9,atol=1e-9)
    if not np.isfinite(adr):return
    for tag in (20,25,30):
        delta=tag/100*adr;origin=x[entry,0];previous=origin;travel=0.;worst=0.;least=0.
        certain=True;lo=hi=0
        for j in range(entry,flat):
            if not np.isfinite(x[j,0]):
                hi=int(least<=delta/2);break
            if x[j,0]<=stop or x[j,3]<=stop:break
            certain &= x[j,2]>stop
            worst=max(worst,se-x[j,2]);least=max(least,se-x[j,3])
            close=x[j,1];travel+=abs(close-previous);previous=close
            if close-se>=delta:
                eff=(close-origin)/max(travel,1e-12)
                lo=int(certain and eff>=.5 and worst<=delta/2);hi=int(eff>=.5 and least<=delta/2)
                break
        assert (lo,hi)==(getattr(row,f"lo{tag}"),getattr(row,f"hi{tag}")),(t,tag,lo,hi)


def audit(m,phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    prior=phase!="forward";prefix="PRIOR" if prior else "FORWARD"
    dr=c.roster(m);days=dr[dr.year<=2017] if prior else dr[dr.year>=2018]
    lookup=days.set_index("date_id")
    tape=c.old.Tape(m);inc,_,rate,fee=c.old.numbers(m);stress=inc if m in c.old.FX else .125
    total=dict(original_break_routes=0,reconstructed_native_sides=0,padded_prefixes=0,raw_path_probes=0,
               matched_daily_side_counts=0,independent_arbitrations=0,booked_selections_checked=0)
    traces=[]
    for fr in c.FRAMES:
        f=pd.read_parquet(c.ROOT/f"FEATURES_{m}_{fr}.parquet")
        f=f[f.date_id.isin(days.date_id)]
        labels=pd.read_parquet(c.ROOT/f"{prefix}_{m}_{fr}.parquet")
        lab=labels.merge(f[c.KEY+["seen","adr","old_same_break","original_stop_signed"]],on=c.KEY,validate="one_to_one")
        assert len(lab)==len(f)
        total["reconstructed_native_sides"]+=len(lab)
        old=pd.read_parquet(c.bound(f"{prefix}_{m}_{fr}.parquet"))
        old=old[old.route_id==0].copy()
        old["t"]=old.action_decision_i.astype(int)
        b=lab[lab.old_same_break].merge(old,on=c.KEY,suffixes=("_new","_old"),validate="one_to_one")
        assert len(b)==len(old)==lab.old_same_break.sum()
        for new,oldname in (("net_new","net_old"),("status_new","status_old"),("exit_i","release_i"),("entry_px_new","entry_px_old"),
                            ("stop_px_new","stop_px_old"),("stress_new","stress_old")):
            np.testing.assert_allclose(b[new],b[oldname],atol=1e-11,rtol=1e-11,equal_nan=True)
        total["original_break_routes"]+=len(b)
        atlas=pd.read_parquet(c.bound(f"{prefix}_ATLAS_{m}.parquet"))
        aa=atlas[(atlas.frame==fr)&(atlas.ruler=="primary")].set_index(["date_id","side"])
        for tag in (20,25,30):
            yy=lab.groupby(["date_id","side"])[f"lo{tag}"].sum()
            np.testing.assert_array_equal(yy.reindex(aa.index),aa[f"clean_def0{tag}"])
            yy=lab[lab.status.isin([1,2])].groupby(["date_id","side"])[f"hi{tag}"].sum()
            np.testing.assert_array_equal(yy.reindex(aa.index,fill_value=0),aa[f"clean_poss0{tag}"])
            total["matched_daily_side_counts"]+=2*len(aa)
        calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
        calls=calls[calls.date_id.isin(days.date_id)]
        base=c.load(c.ROOT/f"FIT_{m}.json")["rate"]
        for name in ("price","full"):
            ev=calls[[f"{name}_net_long",f"{name}_net_short"]].to_numpy()
            prob=calls[[f"{name}_p_long",f"{name}_p_short"]].to_numpy()
            a=np.where((ev>0)&(prob>base),ev,-np.inf)
            act=np.where(a[:,0]>a[:,1],1,np.where(a[:,1]>a[:,0],-1,0))
            np.testing.assert_array_equal(calls[name],act)
            total["independent_arbitrations"]+=len(act)
        scope="gate" if prior else "forward"
        orders=pd.read_parquet(c.ROOT/f"ORDERS_{scope}_{m}_{fr}.parquet")
        for _,g in orders.groupby("date_id"):
            remaining=g
            selected=[]
            while len(remaining):
                r=remaining.iloc[0];selected.append(int(r.t));remaining=remaining[remaining.t>r.exit_i]
            assert selected==g.loc[g.selected,"t"].tolist()
        total["booked_selections_checked"]+=int(orders.selected.sum())
        # Deliberate coverage of missing entry, uncertain exit, cancellation and clean passages across sides.
        sample=lab[lab.seen].groupby(["status","side"],sort=False).sample(n=1,random_state=197)
        positive=lab[lab.lo25.eq(1)].sample(min(28,int(lab.lo25.eq(1).sum())),random_state=197)
        sample=pd.concat([sample,positive,lab[lab.seen].sample(42,random_state=191)],ignore_index=True).drop_duplicates(c.KEY)
        features=f.set_index(c.KEY)
        for date,g in sample.groupby("date_id"):
            day=lookup.loc[date];a,ex=c.old.market_day(tape,int(day.open_minute),int(day.close_minute))
            for rr in g.itertuples():
                t=int(rr.t);di=0 if rr.side==1 else 1
                x=scalar_side(m,a,di);raw_check(rr,x,day.adr,rate,fee,stress)
                np.testing.assert_allclose(rr.side*rr.stop_px,x[t-fr:t,2].min()-inc)
                total["raw_path_probes"]+=1
                if total["raw_path_probes"]%5==1:
                    masked=a.copy();masked[t:]=np.nan
                    mx=ex.copy();mx[:,t:]=np.nan
                    bars=c.old.native(masked,fr)
                    values=feature_day(masked,mx,bars,fr,day.adr,inc,rate,fee)
                    val=values[(t//fr-1)*2+di]
                    z=features.loc[(date,t,rr.side)]
                    np.testing.assert_allclose(val[3:],list(z[FEATURES[1:-1]])+[z.original_stop_signed],
                                               rtol=1.5e-6,atol=2e-7,equal_nan=True)
                    w,_=watch(bars,mx,fr,inc,rate,fee)
                    assert bool(np.any((w[:,0]==t)&(w[:,8]==rr.side)))==bool(rr.old_same_break)
                    total["padded_prefixes"]+=1
                if len(traces)<12 or rr.status>=2 and not any(r["status"]==rr.status and r["frame"]==fr for r in traces):
                    traces.append(dict(market=m,frame=fr,session=day.session,t=t,utc=str(pd.to_datetime(int(day.open_minute)+t,unit="m",utc=True)),
                           side=rr.side,stop=rr.stop_px,entry=rr.entry_px,exit_price=rr.exit_px,status=int(rr.status),
                           reason=int(rr.reason),clean_25=rr.lo25,net_bps=rr.net))
    c.save_csv(c.ROOT/f"RAW_TRACES_{phase}_{m}.csv",pd.DataFrame(traces))
    c.save(c.ROOT/f"AUDIT_{phase}_{m}.json",dict(status="PASS",phase=phase,market=m,**total,source_max=tape.receipt["latest_decoded_normalized_minute"]))
    print(m,phase,total,flush=True)


if __name__=="__main__":audit(*sys.argv[1:])
