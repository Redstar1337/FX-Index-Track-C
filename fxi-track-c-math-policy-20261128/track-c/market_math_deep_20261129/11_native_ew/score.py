"""Score common masks, paired decisions and the left-bound sensitivity."""

import pre as p
import study as s
import numpy as np
import pandas as pd

PAIRS=(("anchor","price"),("all_state","anchor"),("native","all_state"),("native","ordinary"),
       ("native","shifted"))
BOOK_PAIRS=(("all_state","anchor"),("native","anchor"),("native","ordinary"),("native","shifted"))
BIT=np.array([1,2,4],dtype=np.uint8)


def probabilities(frame,method,key):
    a=frame[[f"{method}_{key}_{i}" for i in range(3)]].to_numpy(float)
    return a/a.sum(axis=1,keepdims=True)


def daily(date, values):
    return pd.Series(values).groupby(np.asarray(date)).mean()


def groups(frame):
    yield "ALL",0,frame
    for (name,width),rows in frame.groupby(["market","frame"]):
        yield name,int(width),rows


def pair_scores(frame,meta,rows,series):
    masks=frame["mask"].to_numpy(int)
    options=(masks[:,None]&BIT)>0
    assumed=options.argmax(axis=1)
    date=frame.date_id.to_numpy()
    for method in s.METHODS:
        prob={name:probabilities(frame,method,name) for name in s.FEATURES}
        for test,control in PAIRS:
            a,b=prob[test],prob[control]
            eligible=options.any(axis=1)&np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
            known=eligible&(options.sum(axis=1)==1)
            if not eligible.any():
                continue
            l=(b*b-a*a).sum(axis=1,keepdims=True)+2*(a-b)
            stamps={"resolved":daily(date[known],l[np.flatnonzero(known),assumed[known]]),
                    "adverse":daily(date[eligible],np.min(np.where(options[eligible],l[eligible],np.inf),axis=1)),
                    "best":daily(date[eligible],np.max(np.where(options[eligible],l[eligible],-np.inf),axis=1))}
            for name,d in stamps.items():
                if len(d):
                    rows.append({**meta,"method":method,"test":test,"control":control,"label_treatment":name,
                                 "known_sides":int(known.sum()),"paid_sides":int(eligible.sum())})
                    series.append(d)


def score_detail(f,stamp):
    out=[]
    target=s.encode(f["mask"].to_numpy(int))
    for method in s.METHODS:
        for name in s.FEATURES:
            prob=probabilities(f,method,name)
            q=(target>=0)&np.isfinite(prob).all(axis=1)
            v=target[q]
            a=prob[q]
            b=(a*a).sum(axis=1)+1-2*a[np.arange(len(a)),v]
            ll=-np.log(np.maximum(a[np.arange(len(a)),v],1e-8))
            out.append({**stamp,"method":method,"model":name,"resolved_sides":len(v),
                        "resolved_days":int(f.loc[q,"date_id"].nunique()),"brier":daily(f.loc[q,"date_id"],b).mean(),
                        "log_loss":daily(f.loc[q,"date_id"],ll).mean()})
    return out


def coverage(roster,parts,call):
    rows=[]
    for (market,frame,year),g in roster.groupby(["market","frame","year"]):
        tagged=g.key.to_list()
        states=[parts["primary"][k] for k in tagged if k in parts["primary"]]
        active=[x["state"] for x in states if x["status"]=="ok"]
        left=[parts["left36"][k] for k in tagged if k in parts["left36"]]
        measured=call[call.key.isin(tagged)]
        rows.append({"market":market,"frame":frame,"year":year,"phase":g.phase.iloc[0],"eligible":len(g),
                     "prefix_missing":int((~g.prefix_ready).sum()),"evaluated":len(states),
                     "engine_ok":len(active),"engine_timeouts":sum(x["status"]=="timeout" for x in states),
                     "engine_errors":sum(x["status"]=="error" for x in states),
                     "selected_intervals":sum(x["selected_interval"] is not None for x in active),
                     "family_nominations":sum(x["primary"] is not None for x in active),
                     "right_supported_selected":sum(bool(x["selected_interval"] is not None and x["frames"]
                        and x["frames"][0]["b_right_supported"]) for x in active),
                     "active_developing_c":sum(bool(x["active_c"]) for x in active),
                     "other_root_guides":sum(bool(x["other_guides"]) for x in active),
                     "left36_planned":int(g.longer_attempted.sum()),"left36_jobs":len(left),
                     "left36_ok":sum(x["status"]=="ok" for x in left),
                     "forecast_clocks":measured.loc[measured.supported_target,"key"].nunique(),
                     "forecast_fallback_scale_clocks":measured.loc[measured.supported_target&~measured.adr_supported,"key"].nunique(),
                     "paid_sides":int(measured["mask"].gt(0).sum()),
                     "resolved_sides":int((s.encode(measured["mask"].to_numpy())>=0).sum())})
    return pd.DataFrame(rows)


def actions(f,roster):
    thresholds=p.read_json("TRAINING.json")["cutoffs"]
    book=roster[roster.phase.ne("fit")].copy()
    all_rows=book[["key","market","frame","year","date_id","phase","decision"]].copy()
    chosen_px=f.pivot(index="key",columns="side",values="net")
    all_rows=all_rows.join(chosen_px.rename(columns={1:"net_long",-1:"net_short"}),on="key")
    active=f.groupby("key").native_guides.max()
    all_rows=all_rows.join(active.rename("native_guides"),on="key")
    all_rows["arrived"]=all_rows.key.isin(f.loc[f.supported_target,"key"])
    for name in s.FEATURES:
        edge=f.assign(edge=s.margins(f,name)).pivot(index="key",columns="side",values="edge")
        long,short=edge[1],edge[-1]
        side=pd.Series(np.select([long.gt(short),short.gt(long)],[1,-1],default=0),index=edge.index)
        end=edge.max(axis=1)
        all_rows=all_rows.join(side.rename(f"forced_{name}"),on="key")
        t=thresholds[name]["threshold"]
        selected=side.where(end.gt(t),0) if t is not None else side*0
        all_rows=all_rows.join(selected.rename(f"cutoff_{name}"),on="key")
    for col in (x for x in all_rows if x.startswith(("forced_","cutoff_"))):
        all_rows[col]=all_rows[col].fillna(0).astype("int8")
    return all_rows


def cash_for(f,a):
    return np.select([a.eq(1),a.eq(-1)],[f.net_long,f.net_short],default=0.)


def book_scores(f):
    detail=[]
    pairs=[]
    influences=[]
    for market,frame,block in groups(f):
        for phase,pop in block.groupby("phase"):
            for mode in ("forced","cutoff"):
                for name in s.FEATURES:
                    a=pop[f"{mode}_{name}"]
                    cash=cash_for(pop,a)
                    for year,q in [("all",np.ones(len(pop),bool))]+[(str(y),pop.year.eq(y).to_numpy())
                                                                   for y in sorted(pop.year.unique())]:
                        orders=q&a.ne(0).to_numpy()
                        priced=orders&np.isfinite(cash)
                        detail.append({"phase":phase,"market":market,"frame":frame,"year":year,"policy":mode,
                                       "model":name,"eligible_clocks":int(q.sum()),"forecast_clocks":int((q&pop.arrived).sum()),
                                       "orders":int(orders.sum()),"settled":int(priced.sum()),
                                       "unpriced":int((orders&~priced).sum()),
                                       "known_net_per_eligible":float(np.nansum(cash[q])/q.sum()),
                                       "net_per_settled":float(cash[priced].mean()) if priced.any() else np.nan})
                if phase=="gate":
                    continue
                for test, control in BOOK_PAIRS:
                    a,b=pop[f"{mode}_{test}"],pop[f"{mode}_{control}"]
                    cash,baseline=cash_for(pop,a),cash_for(pop,b)
                    d=np.where(a.eq(b),0.,cash-baseline)
                    unknown=~np.isfinite(d)
                    same_basis=pop.arrived
                    native_age=pop.native_guides.gt(0)
                    v=daily(pop.date_id,np.nan_to_num(d,nan=0.))
                    pairs.append({"market":market,"frame":frame,"policy":mode,"test":test,"control":control,
                                  "eligible":len(pop),"forecast_clocks":int(same_basis.sum()),
                                  "market_changes":int(a.ne(b).sum()),"changes_with_native_guides":int((a.ne(b)&native_age).sum()),
                                  "cash_unknown":int(unknown.sum()),"same_side_paired_zero":int(a.eq(b).sum()),
                                  "known_difference_subtotal_bp":float(np.nansum(d)),
                                  "known_net_delta_bp_per_eligible":float(np.nansum(d)/len(pop))})
                    influences.append(v)
    return (pd.DataFrame(detail),p.wave.interval_table(pairs,influences,"forward"))


def longer_trace(calls,labels,parts):
    a=calls[calls.window.eq("primary")].merge(labels,on=s.KEY,validate="one_to_one")
    b=calls[calls.window.eq("left36")]
    mat=a.merge(b,on=s.KEY,validate="one_to_one",suffixes=("_24","_36"))
    records=[]
    state_rows=[]
    for k,base in parts["left36"].items():
        prev=parts["primary"][k]
        a_ok=prev["status"]=="ok"
        b_ok=base["status"]=="ok"
        row={"key":k,"phase":base["phase"],"primary_status":prev["status"],"left36_status":base["status"]}
        if a_ok and b_ok:
            x,y=prev["state"],base["state"]
            row.update(same_state=x["decision"]==y["decision"],
                       same_geometry=[i[1:] for i in map(s.wire,s.params(x)[0])]==[i[1:] for i in map(s.wire,s.params(y)[0])],
                       n_active_c_24=len(x["active_c"]),n_active_c_36=len(y["active_c"]))
        state_rows.append(row)
    for (year,market,fr),g in mat.groupby(["year_24","market_24","frame_24"]):
        y=s.encode(g["mask"].to_numpy())
        for kind in ("price","anchor","all_state","native"):
            x=g[[f"logistic_{kind}_{j}_24" for j in range(3)]].to_numpy(float)
            z=g[[f"logistic_{kind}_{j}_36" for j in range(3)]].to_numpy(float)
            good=(y>=0)&np.isfinite(x).all(axis=1)&np.isfinite(z).all(axis=1)
            one=np.eye(3)[y[good]]
            diff=((x[good]-one)**2).sum(axis=1)-((z[good]-one)**2).sum(axis=1)
            records.append({"year":year,"market":market,"frame":fr,"model":kind,"common_resolved":int(good.sum()),
                            "probability_shifts":int((np.abs(x[good]-z[good]).max(axis=1)>1e-7).sum()),
                            "gain_36_over_24":daily(g.loc[good,"date_id_24"],diff).mean()})
    return pd.DataFrame(records),pd.DataFrame(state_rows)


def main():
    p.verify("LABEL_LOCK.json")
    roster,engine=s.engine_inventory()
    call=p.read_frame("CALLS.parquet")
    q=p.read_frame("LABELS.parquet")
    f=call[call.window.eq("primary")].merge(q,on=s.KEY,validate="one_to_one")
    assert len(f)==len(q)
    paths=[]
    score=[]
    differences=[]
    sequences=[]
    for market,frame,group in groups(f):
        for band,population in (("all_states",group),("prior_active_c",group[group.native_guides.gt(0)])):
            stamp={"market":market,"frame":frame,"band":band}
            forward=population[population.phase.eq("forward")]
            if len(forward):
                pair_scores(forward,stamp,differences,sequences)
                score.extend(score_detail(forward,{**stamp,"year":"all"}))
            for year,rows in population.groupby("year"):
                score.extend(score_detail(rows,{**stamp,"year":str(year)}))
    left,left_state=longer_trace(call,q,engine)
    orders=actions(f,roster)
    econ,contrasts=book_scores(orders)
    tables={"SCORES.csv":pd.DataFrame(score),"PAIRED.csv":p.wave.interval_table(differences,sequences,"forward"),
            "COVERAGE.csv":coverage(roster,engine,f),"BOOK.parquet":orders,"ECONOMICS.csv":econ,
            "PAIRED_BOOK.csv":contrasts,"LEFT36_SCORES.csv":left,"LEFT36_STATES.csv":left_state}
    for name,data in tables.items():
        p.write_frame(name,data)
        paths.append(name)
    p.seal("SCORE_LOCK.json",["LABEL_LOCK.json",*paths],score_rows=len(score),paired_rows=len(differences))
    print("forecast summaries",len(score),"paired",len(differences),flush=True)


if __name__=="__main__":
    main()
