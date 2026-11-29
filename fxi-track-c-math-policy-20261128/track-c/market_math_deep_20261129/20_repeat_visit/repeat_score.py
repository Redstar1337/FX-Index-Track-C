"""Read frozen repeat-visit distributions, paid changes and block uncertainty."""
import repeat_data as d
import numpy as np
import pandas as pd

from repeat_fit import ARMS,FAMS,SHIFT

PAIRS = (("flag","price"),("flag","latest"),("flag","paired"),("flag","swap"),
         ("paired","latest"),("directflag","latest"),("line_real","line_shift"))
PRIMARY = PAIRS[:5]
ALLOWED = np.array([1,2,4],dtype="int8")


def daily(a, dates):
    return pd.Series(a,copy=False).groupby(dates,sort=True).mean()


def annual(a):
    times = pd.to_datetime(a.index,unit="D").year
    return {f"y{y}":a[times==y].mean() for y in range(2018,2022)}


def probs(f,family,arm):
    return f[[f"{family}_{arm}_{k}" for k in range(3)]].to_numpy("float64")


def feasible(f):
    label = f.eqmask.to_numpy("int8")
    q = (label[:,None]&ALLOWED)!=0
    assert q.any(axis=1).all()
    return q


def cohort_list(f):
    return (
        ("all",f),("day",f[f.family.lt(2)]),("week",f[f.family.ge(2)]),
        ("warm",f[f.warm]),("cold",f[~f.warm]),("warm_session",f[f.warm_session]),("post_gap",f[f.post_gap]),
    )


def scores(f, meta, roster, metrics, cal, contrasts, intervals):
    for yr,g in [(0,f),*list(f.groupby("year"))]:
        row = {**meta,"year":int(yr)}
        mask = feasible(g)
        exact = mask.sum(axis=1)==1
        roster.append({
            **row,"episodes":len(g),"days":g.date_id.nunique(),"weeks":g.week_id.nunique(),
            "flagged":int(g.flag.sum()),"warm":int(g.warm.sum()),"warm_flagged":int((g.warm&g.flag).sum()),
            "warm_in_session":int(g.warm_session.sum()),"post_gap":int(g.post_gap.sum()),
            "day":int(g.family.lt(2).sum()),"week":int(g.family.ge(2).sum()),"close_through":int(g.through_close.sum()),
            "wick_overshoot":int(g.penetration_wick.sum()),"donor_matched":int(g.donor_id.ge(0).sum()),
            "shift_matched":int(g.shift_eid.notna().sum()),"resolved":int(exact.sum()),
            "away":int((mask[:,0]&exact).sum()),"through":int((mask[:,1]&exact).sum()),
            "neither":int((mask[:,2]&exact).sum()),"quoted_volume":int(g.vol_activity2.notna().sum()),
            "project_clocks":int(g.project_match.sum()),"context_clocks":int(g.context_match.sum()),
        })
    arms = (*ARMS,*SHIFT) if meta["scope"]=="local" else ARMS
    for cohort,g in cohort_list(f):
        if g.empty:
            continue
        bits = feasible(g)
        dates = g.date_id.to_numpy()
        known = bits.sum(axis=1)==1
        for family in FAMS:
            common = {arm:probs(g,family,arm) for arm in arms}
            base = {**meta,"cohort":cohort,"family":family}
            for arm,p in common.items():
                yes = np.isfinite(p).all(axis=1)
                if not yes.any():
                    continue
                assert np.allclose(p[yes].sum(axis=1),1.)
                raw = (p*p).sum(axis=1)+1-2*p[np.arange(len(g)),bits.argmax(axis=1)]
                v = daily(np.where(yes&known,raw,np.nan),dates).dropna()
                metrics.append({
                    **base,"arm":arm,"issued":int(yes.sum()),"resolved":int((yes&known).sum()),
                    "brier":v.mean(),"day_count":len(v),"flagged_calls":int((yes&g.flag.to_numpy()).sum()),**annual(v),
                })
                if cohort=="all":
                    for cls,name in enumerate(("away","through","neither")):
                        b = np.floor(p[yes,cls]*10).astype(int).clip(0,9)
                        for j in np.unique(b):
                            use = np.flatnonzero(yes)[b==j]
                            cal.append({
                                **base,"arm":arm,"class":name,"bin":int(j),"n":len(use),
                                "mean_p":p[use,cls].mean(),"rate_low":(known[use]&bits[use,cls]).mean(),
                                "rate_high":bits[use,cls].mean(),
                            })
            for trial,ctrl in PAIRS:
                if trial not in common:
                    continue
                a,b = common[trial],common[ctrl]
                keep = np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
                if not keep.any():
                    continue
                p,q = a[keep],b[keep]
                mask,stamp,res = bits[keep],dates[keep],known[keep]
                delta = (q*q-p*p).sum(axis=1)[:,None]+2*(p-q)
                exact = np.where(res,delta[np.arange(len(delta)),mask.argmax(axis=1)],np.nan)
                low = np.where(mask,delta,np.inf).min(axis=1)
                hi = np.where(mask,delta,-np.inf).max(axis=1)
                va,vl,vh = daily(exact,stamp).dropna(),daily(low,stamp),daily(hi,stamp)
                row = {**base,"challenger":trial,"benchmark":ctrl}
                contrasts.append({
                    **row,"n":int(keep.sum()),"resolved":int(res.sum()),"days":len(va),
                    "gain":va.mean(),"worst_gain":vl.mean(),"best_gain":vh.mean(),**annual(va),
                })
                if (meta["scope"]=="local" and meta["frame"]==5 and meta["mode"]=="interior"
                        and cohort=="all" and (trial,ctrl) in PRIMARY):
                    intervals.append((row,va,vl,vh))


def economic(f,meta,stats,profits):
    focal = f[f.focal].copy().reset_index(drop=True)
    for family in FAMS:
        q = probs(focal,family,"flag")
        p = probs(focal,family,"price")
        named = f"{family}_flag_action"
        if not (np.isfinite(q[:,0]).any() and np.isfinite(p[:,0]).any()):
            continue
        a = focal[named].to_numpy()
        counts = np.zeros(len(focal),dtype=bool)
        v = p[:,0]-p[:,1]
        for _,ss in focal.groupby(["direction","year"],sort=False):
            i = ss.index.to_numpy()
            eligible = i[np.isfinite(v[i])]
            want = int(a[i].sum())
            rank = np.lexsort((focal.eid.to_numpy()[eligible],-v[eligible]))
            counts[eligible[rank[:want]]] = True
        assert counts.sum()==a.sum()
        store = {
            "cash":np.zeros(len(focal),dtype=bool),"matched_price":counts,
            "rawflag":focal.flag.to_numpy()&np.isfinite(q[:,0]),
            **{arm:focal[f"{family}_{arm}_action"].to_numpy() for arm in ("price","latest","paired","swap")},
        }
        pairs = [(a,baseline,"flag",k) for k,baseline in store.items()]
        pairs += [(store["rawflag"],store["cash"],"rawflag","cash")]
        for trial,benchmark,name,control in pairs:
            changed = trial != benchmark
            cash = focal.net.to_numpy()
            inc = focal.stress.to_numpy()
            sgn = trial.astype(int)-benchmark.astype(int)
            net = np.where(changed,sgn*cash,0.)
            stress = np.where(changed,sgn*inc,0.)
            known = np.isfinite(net)
            unpaid = int((changed&~known).sum())
            subtotal = float(np.nansum(net))
            v = daily(np.nan_to_num(net,nan=0.),focal.date_id.to_numpy())
            row = {**meta,"family":family,"challenger":name,"benchmark":control}
            stats.append({
                **row,"focal":len(focal),"trial_orders":int(trial.sum()),"benchmark_orders":int(benchmark.sum()),
                "trial_unknown":int((trial&~np.isfinite(cash)).sum()),
                "added":int((trial&~benchmark).sum()),"removed":int((benchmark&~trial).sum()),
                "changed":int(changed.sum()),"priced_changed":int((changed&known).sum()),"unknown":unpaid,
                "known_sum_bp":subtotal,"stress_known_sum_bp":np.nansum(stress),
                "gain_bp_per_focal":subtotal/len(focal),"gain_bp_per_priced_change":net[changed&known].mean()
                if (changed&known).any() else np.nan,
                "unknown_mean_to_erase":-subtotal/unpaid if unpaid else np.nan,**annual(v),
            })
            if meta["scope"]=="local" and meta["frame"]==5 and meta["mode"]=="interior":
                profits.append((row,v))


def primary_ci(x):
    labels,exact,low,high = zip(*x,strict=True)
    p = pd.DataFrame(labels)
    for i,(kind,arr) in enumerate(zip(("exact","worst","best"),(exact,low,high),strict=True)):
        v = d.wave.interval_table(labels,list(arr),"forward",seed=291120+i)
        p = pd.concat((p,v.drop(columns=list(labels[0])).add_prefix(kind+"_")),axis=1)
    p["positive"] = (p.exact_low>0)&(p.worst_low>0)&(p.exact_positive_years>=3)
    return p


def run():
    d.verify("REGISTRATION.json")
    lock = d.verify("FORECAST_LOCK.json")
    assert lock["new_forward_labels_joined"]==0
    support, metrics, cal, deltas, primary, economic_rows, econ_interval, marks, outputs = ([] for _ in range(9))
    for m in d.MARKETS:
        receipt = f"MARKS_forward_{m}.json"
        marks.append(receipt)
        assert lock["utc"]<d.verify(receipt)["utc"]
        raw = d.load(d.ROOT/f"MARKS_forward_{m}.parquet")
        for scope,call in [("local",f"CALLS_{m}.parquet")]+([("transfer","TRANSFER_USA500.parquet")] if m=="USA500" else []):
            a = d.load(d.ROOT/call).merge(raw,on=d.KEY,validate="one_to_one",how="left",indicator=True)
            assert a._merge.eq("both").all()
            name = f"SCORED_{scope}_{m}.parquet"
            outputs.append(name)
            d.write(name,a.drop(columns="_merge"))
            for (view,frame,mode),f in a.groupby(["view","frame","mode"],sort=False):
                meta = dict(market=m,view=view,frame=frame,mode=mode,scope=scope)
                scores(f,meta,support,metrics,cal,deltas,primary)
                economic(f,meta,economic_rows,econ_interval)
            print(m, scope,len(a),"scored episodes",flush=True)
    p = primary_ci(primary)
    summary = pd.DataFrame(support)
    decisions = []
    for (view,fam),g in p.groupby(["view","family"]):
        a = summary[(summary.view==view)&summary.frame.eq(5)&summary.mode.eq("interior")&
                    summary.scope.eq("local")&summary.year.eq(0)]
        needed = g[g.challenger.eq("flag")&g.benchmark.isin(["price","latest","swap"])]
        count = int(a.flagged.iloc[0])
        decisions.append(dict(view=view,family=fam,flagged=count,
                              retained=len(needed)==3 and needed.positive.all() and count>=30))
    rows, series = zip(*econ_interval,strict=True)
    funds = d.wave.interval_table(rows,list(series),"forward",seed=291126)
    tables = {
        "SUPPORT.csv":summary,"SCORECARD.csv":pd.DataFrame(metrics),"CALIBRATION.csv":pd.DataFrame(cal),
        "CONTRASTS.csv":pd.DataFrame(deltas),"PRIMARY_INTERVALS.csv":p,
        "ECONOMICS.csv":pd.DataFrame(economic_rows),"ECONOMIC_INTERVALS.csv":funds,
        "DISPOSITION.csv":pd.DataFrame(decisions),
    }
    for name,value in tables.items():
        d.write(name,value)
    d.seal("SCORES.json",["FORECAST_LOCK.json",*marks,*tables,*outputs],primary=len(p),
           flag_retained=sum(bool(x["retained"]) for x in decisions),reused_development=True)


if __name__=="__main__":
    run()
