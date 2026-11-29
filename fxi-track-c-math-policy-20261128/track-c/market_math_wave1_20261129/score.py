"""Mark frozen calls, keep unresolved branches, and compare on matched calendar days."""
import sys
import common as c
import numpy as np
import pandas as pd
from forecast import KEY


def proper_delta(rows,series,info,f,p,q,mask,divide=1):
    mask=np.asarray(mask).astype(int);p=np.asarray(p);q=np.asarray(q)
    valid=np.isfinite(p).all(axis=1)&np.isfinite(q).all(axis=1)&(mask>0)
    if not np.any(valid):return
    f=f.loc[valid];p=p[valid];q=q[valid];mask=mask[valid]
    options=(mask[:,None]&(1<<np.arange(p.shape[1])))!=0
    assert options.any(axis=1).all() and np.allclose(p.sum(axis=1),1,atol=1e-6) and np.allclose(q.sum(axis=1),1,atol=1e-6)
    s1=(1+(p*p).sum(axis=1)[:,None]-2*p)/divide
    s0=(1+(q*q).sum(axis=1)[:,None]-2*q)/divide
    effect=s0-s1
    lo=np.min(np.where(options,effect,np.inf),axis=1);hi=np.max(np.where(options,effect,-np.inf),axis=1)
    decided=options.sum(axis=1)==1
    lab=options.argmax(axis=1);ix=np.arange(len(p))
    v=pd.DataFrame({"date_id":f.date_id.to_numpy(),"gain":np.where(decided,effect[ix,lab],np.nan),
                    "test":np.where(decided,s1[ix,lab],np.nan),"control":np.where(decided,s0[ix,lab],np.nan),"lo":lo,"hi":hi})
    daily=v.groupby("date_id").mean()
    rows.append({**info,"scored_rows":len(p),"resolved":int(decided.sum()),"uncertain":int((~decided).sum()),
                 "test_loss":daily.test.mean(),"control_loss":daily.control.mean(),"all_label_lower":daily.lo.mean(),
                 "all_label_upper":daily.hi.mean()})
    series.append(daily.gain)


def p3(f,name):return f[[f"{name}{i}" for i in range(3)]].to_numpy()


def cash_book(f,actions,days):
    selected=f[f.side.eq(actions)&f.side.ne(0)].sort_values(["date_id","t"]).copy()
    free=-1;last=-1;take=np.zeros(len(selected),bool)
    flat=(days.flatten_minute-days.open_minute).to_dict()
    for i,(day,t,net,end) in enumerate(selected[["date_id","t","net","exit_i"]].itertuples(index=False,name=None)):
        if day!=last:last=day;free=-1
        if t>free:
            take[i]=True;free=int(end) if np.isfinite(net) else int(flat[day])
    selected["booked"]=take
    book=selected[take]
    daily=days[["year"]].copy()
    g=book.groupby("date_id");daily["known"]=g.net.sum();daily["stress"]=g.stress.sum()
    daily["orders"]=g.size();daily["unknown"]=g.net.apply(lambda s:s.isna().sum());daily=daily.fillna(0)
    return selected,daily


def side_choice(values):
    v=np.asarray(values).reshape(-1,2)
    return np.where(v[:,0]>np.maximum(0,v[:,1]),1,np.where(v[:,1]>np.maximum(0,v[:,0]),-1,0))


def coin(minute):
    a=minute.astype(np.uint64)+np.uint64(291129);a=(a^(a>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    a=(a^(a>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return np.where(((a^(a>>np.uint64(31)))&np.uint64(1))==0,1,-1)


def cell(m,fr,phase,ro,ve):
    c.verify(f"ISSUED_{m}.json")
    days=c.days(m);days=days[days.admitted & c.periods(days,phase)].set_index("date_id")
    calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
    calls=calls[calls.date_id.isin(days.index)]
    lab=pd.read_parquet(c.ROOT/f"{'FORWARD' if phase=='forward' else 'PRIOR'}_{m}_{fr}.parquet")
    f=calls.merge(lab.drop(columns="year"),on=KEY,validate="one_to_one").sort_values(["date_id","t","side"],ascending=[True,True,False]).reset_index(drop=True)
    assert len(calls)==len(f) and (f.side.to_numpy()[::2]==1).all()
    old=pd.read_parquet(c.bound(c.EARLY,f"CALLS_{m}_{fr}.parquet"))
    left=f.iloc[::2][["date_id","t"]].merge(old,on=["date_id","t"],validate="one_to_one")
    np.testing.assert_array_equal(left[["date_id","t"]],f.iloc[::2][["date_id","t"]])
    row=dict(market=m,frame=fr,phase=phase)
    def comp(family,test,control,mask,p,q,tab=f,scale=1):
        proper_delta(ro[family],ve[family],dict(**row,test=test,control=control),tab,p,q,mask,scale)
    pair=p3(f,"full").reshape(-1,2,3);sym=np.repeat(pair.mean(axis=1),2,axis=0)
    for test,control in [("full","price"),("full","geom"),("full","symmetric")]:
        comp("direction",test,control,f.eqmask,p3(f,test),sym if control=="symmetric" else p3(f,control))
    for test,control in (("brown","freq"),("brown","geom"),("drift","brown")):
        comp("diffusion",test,control,f.eqmask,p3(f,test),p3(f,control))
    for ctrl in ("rb","r10","r20","rslot"):
        p=f.r14.to_numpy();q=f[ctrl].to_numpy()
        comp("range","r14",ctrl,f.range25,np.column_stack([p,1-p]),np.column_stack([q,1-q]),scale=2)
    term=f.terminal_bps.to_numpy();mask=np.where(~np.isfinite(term),7,np.where(term>0,1,np.where(term<0,2,4)))
    for test,control in (("signed","unsigned"),("sequence","signed")):
        comp("memory",test,control,mask,p3(f,test),p3(f,control))
        v=(f[control+"_mag"]-f.terminal_abs).abs()-(f[test+"_mag"]-f.terminal_abs).abs()
        ro["magnitude"].append(dict(**row,test=test,control=control))
        ve["magnitude"].append(v.groupby(f.date_id).mean())
    for k in ("eqmask","range25"):
        assert f[k].notna().all()
    labels=f.eqmask.to_numpy().reshape(-1,2)
    known=np.isin(labels,[1,2,4]).all(axis=1)
    discord=known&((labels==1).sum(axis=1)==1)
    first=labels[:,0]==1
    rank=[]
    for name,sc in (("full",pair[:,:,0]),("price",p3(f,"price").reshape(-1,2,3)[:,:,0]),
                    ("frozen_old_full",left[["full_p_long","full_p_short"]].to_numpy()),
                    ("frozen_old_price",left[["price_p_long","price_p_short"]].to_numpy()),
                    ("wider_old_stop",left[["risk_long","risk_short"]].to_numpy())):
        diff=sc[:,0]-sc[:,1];ok=discord&np.isfinite(diff);sign=np.sign(diff[ok])*np.where(first[ok],1,-1)
        rank.append(dict(**row,method=name,paired_clocks=len(known),paired_decided=int(sum(known)),discordant=int(sum(ok)),
            correct=int((sign>0).sum()),wrong=int((sign<0).sum()),ties=int((sign==0).sum()),accuracy=np.mean((sign+1)/2)))
    c.save_table(f"RANK_{phase}_{m}_{fr}.csv",pd.DataFrame(rank))
    full=side_choice(f.full_net);price=side_choice(f.price_net)
    minutes=left.t.to_numpy()+left.date_id.map(days.open_minute).to_numpy()
    actions={"full":full,"price":price,"coin":np.where(full==0,0,coin(minutes)),"old_frozen":left.full.to_numpy()}
    books={};daily={};metrics=[];annual=[]
    for name,a in actions.items():
        b,d=cash_book(f,np.repeat(a,2),days);books[name]=b[b.booked];daily[name]=d
        if name=="full":
            persist=[*KEY,"year","eqmask","entry_status","entry","exit","net","stress","gross_mid","gross_sided","reason","exit_i","booked","full_net","price_net"]
            c.save_table(f"INTENTS_{phase}_{m}_{fr}.parquet",b[persist])
        tr=books[name];priced=tr[tr.net.notna()]
        metrics.append(dict(**row,policy=name,eligible=len(days),own_intents=len(b),instructions=len(tr),priced=len(priced),
            unknown=int(tr.net.isna().sum()),priced_win_rate=priced.net.gt(0).mean(),known_net_per_day=d.known.mean(),
            stress_per_day=d.stress.mean(),mid_per_day=priced.gross_mid.sum()/len(d),sided_per_day=priced.gross_sided.sum()/len(d),
            exact_positive_days=int(((d.known>0)&(d.unknown==0)).sum()),exact_negative_days=int(((d.known<0)&(d.unknown==0)).sum()),
            cash_days=int((d.orders==0).sum()),unknown_days=int((d.unknown>0).sum()),net_bps_per_priced=priced.net.mean(),
            active_weeks=pd.to_datetime(priced.date_id,unit="D").dt.strftime("%G%V").nunique()))
        for yr,g in d.groupby("year"):
            annual.append(dict(**{k:v for k,v in row.items() if k!="phase"},phase=phase,policy=name,year=yr,sessions=len(g),known=g.known.mean(),unknown=g.unknown.sum()))
    history=pd.concat([x.assign(policy=k).reset_index() for k,x in daily.items()],ignore_index=True)
    c.save_table(f"DAILY_{phase}_{m}_{fr}.parquet",history)
    a=books["full"];ua=set(map(tuple,a.loc[a.net.isna(),KEY].to_numpy()))
    for name in ("cash","price","coin","old_frozen"):
        ub=set() if name=="cash" else set(map(tuple,books[name].loc[books[name].net.isna(),KEY].to_numpy()))
        compv=daily["full"].known-(0 if name=="cash" else daily[name].known)
        fam="economics" if name in ("cash","price") else "activity"
        ref=metrics[0]
        ro[fam].append(dict(**row,test="full",control=name,unknown_differences=len(ua^ub),priced=ref["priced"],weeks=ref["active_weeks"],stress=ref["stress_per_day"]))
        ve[fam].append(compv)
    bands=pd.cut(f.used14,[-np.inf,.5,.8,1,np.inf],labels=["<.5",".5-.8",".8-1","1+"],right=False)
    rr=f.loc[f.r14.notna(),["date_id","range25","r14","time_frac"]].copy()
    rr["used"]=bands.loc[rr.index];rr["quarter"]=(rr.time_frac*4).astype(int).clip(0,3)
    groups=[]
    for (bucket,slot),g in rr.groupby(["used","quarter"],observed=True):
        y=g[g.range25.isin([1,2])];groups.append(dict(**row,used=bucket,quarter=slot,rows=len(g),graded=len(y),
            distinct_days=g.date_id.nunique(),observed=y.range25.eq(1).mean(),forecast=y.r14.mean()))
    c.save_table(f"RANGE_STATES_{phase}_{m}_{fr}.csv",pd.DataFrame(groups))
    c.save_table(f"BOOKS_{phase}_{m}_{fr}.csv",pd.DataFrame(metrics));c.save_table(f"YEARS_{phase}_{m}_{fr}.csv",pd.DataFrame(annual))


def run(phase):
    if phase=="forward":c.verify("FORECAST_LOCK.json")
    names=("direction","diffusion","range","memory","magnitude","economics","activity")
    ro={k:[] for k in names};ve={k:[] for k in names}
    for m in c.MARKETS:
        for fr in c.FRAMES:cell(m,fr,phase,ro,ve)
    for name in names:
        tab=c.interval_table(ro[name],ve[name],phase);c.save_table(f"{name.upper()}_{phase}.csv",tab)
        if name=="economics":
            result={}
            for (m,fr),g in tab.groupby(["market","frame"]):
                ok=(g.priced.ge(20)&g.weeks.ge(10)&g.unknown_differences.eq(0)&g.low.gt(0)).all()
                if phase=="forward":ok=ok and g.stress.gt(0).all() and g.positive_years.ge(3).all()
                result[f"{m}_{fr}"]=bool(ok)
            c.save(c.ROOT/f"DECISION_{phase}.json",{"cells":result,"family":len(tab)})
            print(phase,result,flush=True)

if __name__=="__main__":run(sys.argv[1])
