"""Independent live episode, oscillator, paired quote, and statistical readback."""
import sys
from types import SimpleNamespace

import repeat_data as d
import numpy as np
import pandas as pd
from repeat_fit import TRAIN,FAMS


def bars_and_quotes(tape, row):
    start = int(row.open_minute)-96*int(row.frame)
    utc = np.arange(start,int(row.close_minute))*60_000
    ids = tape.index.get_indexer(utc)
    ix = np.maximum(ids,0)
    okay = (ids>=0)&tape.valid[ix]
    if tape.market not in d.wave.source.FX:
        okay &= tape.x["bid_open"][ix]<tape.x["ask_open"][ix]
    qu = tape.data.reindex(utc)[[f"{s}_{k}" for s in ("bid","ask") for k in ("open","high","low","close")]].to_numpy()
    qu[~okay] = np.nan
    width = int(row.frame)
    b = qu[:len(qu)//width*width,:4].reshape(-1,width,4)
    ohlc = np.column_stack([b[:,0,0],b[:,:,1].max(axis=1),b[:,:,2].min(axis=1),b[:,-1,3]])
    ohlc[~np.isfinite(b).all(axis=(1,2))] = np.nan
    return ohlc,qu[96*width:]


def zero_lag(bars, end):
    p = pd.Series(bars[:end+1,3])
    finite = p.notna()
    runs = finite.ne(finite.shift()).cumsum()
    value = np.full(len(p),np.nan)
    ages = np.zeros(len(p),dtype=int)
    for _,g in p[finite].groupby(runs[finite]):
        ema12 = g.ewm(span=12,adjust=False).mean()
        ema24 = g.ewm(span=24,adjust=False).mean()
        value[g.index] = (2*ema12-ema12.ewm(span=12,adjust=False).mean())-(
            2*ema24-ema24.ewm(span=24,adjust=False).mean())
        ages[g.index] = np.arange(1,len(g)+1)
    return value,ages


def rebuild_episode(row, bars):
    f,t1,t2 = int(row.frame),int(row.k1),int(row.k2)
    theory = row.direction*(bars[96:t2+97,3]-row.level)/row.adr14
    k = np.arange(len(theory))
    limit = .10 if row.mode=="overshoot" else .04
    cap = .10 if row.mode=="overshoot" else 0.
    gap = k[~np.isfinite(theory)]
    last_gap = int(gap.max()) if len(gap) else -1
    cancelled = k[theory>limit]
    reset = max(last_gap,int(cancelled.max()) if len(cancelled) else -1)
    close = np.flatnonzero((theory[1:]>=-.04)&(theory[1:]<=cap)&(theory[:-1]<-.04))+1
    close = close[(close>reset)&(close>=last_gap+4)]
    first = int(close[0])
    assert first==t1 and first+3<t2 and last_gap+1==row.segment_k
    latest = (theory>=-.04)&np.isfinite(theory)
    for pos in close[1:]:
        if pos-first<=3:
            continue
        intermediate = theory[first+1:pos]
        released = intermediate<-.04 if row.mode=="interior" else intermediate<=-.08
        all_release = np.flatnonzero(released)
        if not len(all_release):
            continue
        release = first+1+int(all_release[0])
        if row.mode!="interior" and release>=pos-3:
            continue
        last_zone = np.flatnonzero(latest[:pos])[-1]
        if (pos-last_zone)*f>=30:
            break
    assert pos==t2 and release==row.release_k and last_zone==row.last_zone_k
    x = bars[:t2+97,3]
    osc,ages = zero_lag(bars,t2+96)
    i,j = t1+96,t2+96
    actual = row.direction*np.array([x[i]-x[i-3],x[j]-x[j-3],osc[i]-osc[i-3],osc[j]-osc[j-3]])/row.adr14
    np.testing.assert_allclose(actual,[row.p1,row.p2,row.m1,row.m2],atol=1e-11)
    assert (ages[i-3]>=72)==row.warm and row.warm_run==ages[i-3] and row.second_run==ages[j-3]
    assert bool(row.flag)==bool(actual[3]>0 and actual[3]>actual[2] and actual[1]<actual[0])
    assert row.known_at<=row.open_minute<row.first_minute<row.decision_minute


def paid(qu, row):
    t = int(row.t2)
    sd = -int(row.direction)
    fx = row.market in d.wave.source.FX
    bid,bhi,blo,bc,ask,ahi,alo,ac = qu.T
    if fx:
        x = np.array((bid,blo,blo,bhi,bhi,ask) if sd==1 else (-ask,-ahi,-ahi,-alo,-alo,-bid)).T
    else:
        o,c = (bid+ask)/2,(bc+ac)/2
        lows = np.minimum.reduce([o,c,(bhi+alo)/2,(blo+ahi)/2,alo])
        highs = np.maximum.reduce([o,c,(bhi+alo)/2,(blo+ahi)/2,bhi])
        lo,hi = (blo+alo)/2,(bhi+ahi)/2
        x = np.array((o-.375,lo-.375,lows-.375,highs-.375,hi-.375,o+.375) if sd==1 else
                     (-o-.375,-hi-.375,-highs-.375,-lows-.375,-lo-.375,-o+.375)).T
    start,stop = t+1,min(t+60,len(x)-1)
    fill = x[start,5]
    if np.isnan(fill):
        return (7,np.nan,np.nan)
    width = np.log1p(.20*row.adr14/((bid[t-1]+ask[t-1])/2))
    target,fail = fill*np.exp(sd*width),fill*np.exp(-sd*width)
    classes = set()
    observed = np.nan
    for k in range(start,stop+1):
        op,l,ll,hh,h,_ = x[k]
        if not np.isfinite(op):
            classes.update((1,2,4))
            break
        if op>=target or op<=fail or k==stop:
            classes.add(1 if op>=target else 2 if op<=fail else 4)
            break
        if h>=target:
            classes.add(1)
        if l<=fail:
            classes.add(2)
        if hh>=target or ll<=fail:
            break
    for k in range(start,stop+1):
        op,l,ll,hh,h,_ = x[k]
        if not np.isfinite(op):
            break
        if op>=target or op<=fail or k==stop:
            observed=op
            break
        if h>=target or l<=fail:
            observed=x[k+1,0]
            break
    fee = 0. if fx else .122 if row.market=="USA500" else .305
    rate = .00005 if fx else 0.
    def cash(p,q):
        return 1e4*(q-p-2*fee-rate*(abs(p)+abs(q)))/abs(p)
    tick = .00001 if fx else .125
    return sum(classes),cash(fill,observed),cash(fill+tick,observed-tick)


def raw_traces(m):
    data = d.load(d.ROOT/f"PAIRS_{m}.parquet")
    table = d.load(d.ROOT/f"MARKS_forward_{m}.parquet").set_index("eid")
    complete = d.load(d.ROOT/f"EPISODES_{m}.parquet").set_index("eid")
    after = data[data.year.ge(2018)]
    tape = d.wave.source.Tape(m)
    rows = []
    for _,g in after.groupby(["view","frame","mode","flag"],sort=False):
        for r in g.iloc[np.unique((np.linspace(.15,.85,3)*(len(g)-1)).astype(int))].itertuples(index=False):
            bars,qu = bars_and_quotes(tape,r)
            rebuild_episode(r,bars)
            if pd.notna(r.shift_eid):
                alt = complete.loc[int(r.shift_eid)]
                assert abs(alt.t1-r.t1)<=30 and alt.t2==r.t2
                for field in ("pre1","pre2"):
                    assert abs(alt[field]-getattr(r,field))<=.04+1e-10
                rebuild_episode(SimpleNamespace(**alt.to_dict()),bars)
            if r.donor_id>=0:
                v = complete.loc[int(r.donor_id)]
                assert v.week_id<r.week_id and v.first_minute<r.first_minute and v.mature_minute<TRAIN
                assert (v["view"],v.frame,v["mode"],v.direction,v.week_level,v.warm)==(
                    r.view,r.frame,r.mode,r.direction,r.week_level,r.warm)
                dist = np.linalg.norm(np.array([r.pre1-v.pre1,r.p1-v.p1,r.rv1-v.rv1,r.time1-v.time1])/
                                      np.array([.10,.10,.10,.20]))
                np.testing.assert_allclose([dist,v.m1],[r.donor_distance,r.donor_m1],atol=1e-12)
            marks = paid(qu,r)
            np.testing.assert_allclose(marks,table.loc[r.eid,["eqmask","net","stress"]].to_numpy("float64"),atol=1e-8)
            rows.append(dict(market=r.market,view=r.view,frame=r.frame,mode=r.mode,eid=r.eid,level=r.level,
                             first=r.first_minute,second=r.decision_minute,known=r.known_at,
                             before_first_run=r.warm_run,rearm_minute=int(r.open_minute+(r.release_k+1)*r.frame),
                             p1=r.p1,p2=r.p2,m1=r.m1,m2=r.m2,flag=r.flag,donor=r.donor_id,
                             shift_match=r.shift_eid,eq=marks[0],net=marks[1],stress=marks[2]))
    assert data.loc[data.donor_id.ge(0),"donor_week"].lt(data.loc[data.donor_id.ge(0),"week_id"]).all()
    return rows


def verify_intervals():
    x = pd.read_csv(d.ROOT/"PRIMARY_INTERVALS.csv")
    blocks = (np.datetime64("2021-12-31")-np.datetime64("2018-01-01")).astype(int)//28+1
    influence = [[],[],[]]
    for m,g in x.groupby("market",sort=False):
        raw = d.load(d.ROOT/f"SCORED_local_{m}.parquet")
        for r in g.itertuples(index=False):
            z = raw[raw["view"].eq(r.view)&raw["frame"].eq(r.frame)&raw["mode"].eq(r.mode)]
            c = [f"{r.family}_{r.challenger}_{i}" for i in range(3)]
            b = [f"{r.family}_{r.benchmark}_{i}" for i in range(3)]
            f = z.dropna(subset=c+b)
            a,o = f[c].to_numpy("float64"),f[b].to_numpy("float64")
            cases = ((f.eqmask.to_numpy("int8")[:,None]>>np.arange(3))&1).astype(bool)
            v = np.column_stack([((o-actual)**2-(a-actual)**2).sum(axis=1) for actual in np.eye(3)])
            exact = np.where(cases.sum(axis=1)==1,v[np.arange(len(v)),cases.argmax(axis=1)],np.nan)
            vals = (exact,np.where(cases,v,np.inf).min(axis=1),np.where(cases,v,-np.inf).max(axis=1))
            for i,(name,part) in enumerate(zip(("exact","worst","best"),vals,strict=True)):
                keep = np.isfinite(part)
                date,j,n = np.unique(f.date_id.to_numpy()[keep],return_counts=True,return_inverse=True)
                av = np.bincount(j,weights=part[keep])/n
                loc = (date-np.datetime64("2018-01-01").astype(int))//28
                nbin = len(np.unique(loc))
                dz = np.bincount(loc,weights=av-av.mean(),minlength=blocks)/len(av)*np.sqrt(nbin/(nbin-1))
                influence[i].append(dz)
                np.testing.assert_allclose([av.mean(),np.linalg.norm(dz)],
                                           [getattr(r,name+"_gain"),getattr(r,name+"_se")],atol=1e-11)
    for i,(name,values) in enumerate(zip(("exact","worst","best"),influence,strict=True)):
        a = np.stack(values)
        sd = np.linalg.norm(a,axis=1)
        normalized = np.divide(a,sd[:,None],out=np.zeros_like(a),where=sd[:,None]>1e-15)
        signs = np.random.default_rng(291120+i).choice([-1.,1.],size=(8192,blocks))
        crit = np.quantile(np.abs(signs@normalized.T).max(axis=1),.95,method="higher")
        np.testing.assert_allclose(x[name+"_family_critical"],crit,atol=1e-11)
        for polarity,bound in ((-1,"low"),(1,"high")):
            np.testing.assert_allclose(x[name+"_gain"]+polarity*sd*crit,x[name+"_"+bound],atol=1e-11)
    return len(x)


def verify_econ():
    x = pd.read_csv(d.ROOT/"ECONOMICS.csv")
    checked = 0
    for (m,scope),g in x.groupby(["market","scope"],sort=False):
        f = d.load(d.ROOT/f"SCORED_{scope}_{m}.parquet").query("focal")
        for r in g.itertuples(index=False):
            z = f[f["view"].eq(r.view)&f["mode"].eq(r.mode)&f["frame"].eq(r.frame)].copy()
            name = r.family+"_flag"
            trial = z[name+"_action"] if r.challenger=="flag" else z.flag&z[name+"_0"].notna()
            if r.benchmark=="cash":
                control = pd.Series(False,index=z.index)
            elif r.benchmark=="rawflag":
                control = z.flag&z[name+"_0"].notna()
            elif r.benchmark=="matched_price":
                assert r.challenger=="flag"
                z["edge"] = z[r.family+"_price_0"].astype("float64")-z[r.family+"_price_1"].astype("float64")
                chosen = []
                for _,h in z.groupby(["direction","year"]):
                    n = int(trial.loc[h.index].sum())
                    chosen.extend(h.dropna(subset="edge").sort_values(["edge","eid"],ascending=[False,True]).index[:n])
                control = pd.Series(z.index.isin(chosen),index=z.index)
                assert int(control.sum())==int(trial.sum())
            else:
                control = z[f"{r.family}_{r.benchmark}_action"]
            assert int(trial.sum())==r.trial_orders and int(control.sum())==r.benchmark_orders
            diff = z.net.where(trial,0)-z.net.where(control,0)
            diff[trial==control] = 0
            assert int((trial!=control).sum())==r.changed and int(diff.isna().sum())==r.unknown
            np.testing.assert_allclose(diff.sum(),r.known_sum_bp,atol=1e-9)
            checked += 1
    return checked


def run():
    a = d.verify("FORECAST_LOCK.json")
    b = d.verify("SCORES.json")
    assert a["utc"]<b["utc"] and a["new_forward_labels_joined"]==0
    raw = [r for m in d.MARKETS for r in raw_traces(m)]
    inference = verify_intervals()
    economic = verify_econ()
    d.write("RAW_TRACES.csv",pd.DataFrame(raw))
    d.seal("VERIFICATION.json",["verify_repeat.py","RAW_TRACES.csv","SCORES.json"],
           raw_paid_and_prefix_traces=len(raw),primary_intervals=inference,economic_contrasts=economic,
           reserve="2022-01-01")
    print(len(raw),"source rows",inference,"primary intervals",economic,"economic contrasts",flush=True)


def deliver():
    d.verify("VERIFICATION.json")
    files = [p.relative_to(d.ROOT).as_posix() for p in d.ROOT.rglob("*") if p.is_file() and p.name!="DELIVERY.json"]
    assert "REPORT.md" in files and not any(p.endswith(".partial") for p in files)
    d.seal("DELIVERY.json",sorted(files),experiment=20,outcome="completed",reserve="2022-01-01")


if __name__=="__main__":
    if "--deliver" in sys.argv:
        deliver()
    else:
        run()
