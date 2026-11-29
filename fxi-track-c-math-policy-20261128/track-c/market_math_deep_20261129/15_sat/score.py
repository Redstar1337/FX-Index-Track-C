"""Score identical market labels and paired policy payoffs."""

import finite as f
import study as s
import numpy as np
import pandas as pd

PAIR=(
    ("soft","logit_bits"),("soft","hgb_bits"),("soft","logit_clauses"),("soft","logit_full"),
    ("soft","unpenalized"),("soft","sparse"),("regional","soft"),("logit_full","logit_bits"),
    ("soft","prior"),
)+tuple(("soft",f"relation_null_{i}") for i in range(4))+tuple(("sparse",f"bank_null_{i}") for i in range(4))
CASH_PAIRS=(("soft","logit_bits"),("soft","hgb_bits"),("soft","logit_clauses"),("soft","logit_full"),
            ("soft","unpenalized"),("soft","sparse"),("regional","soft"))
BITS=np.array([1,2,4],dtype=np.uint8)


def models(group):
    return [name for name in s.METHODS if f"{name}_0" in group.columns]


def daily(dates,values):
    return pd.Series(values).groupby(np.asarray(dates)).mean()


def law(f,name):
    r=f[[f"{name}_{i}" for i in range(3)]].to_numpy(float)
    return r/r.sum(axis=1,keepdims=True)


def coverage(d,stamp):
    m=d["mask"].to_numpy()
    issued=d.issued.to_numpy()
    bits=d[list(s.BIT_NAMES)].to_numpy()
    stats={"eligible_sides":len(d),"scheduled_clocks":d.decision.nunique(),"scheduled_days":d.date_id.nunique(),
           "missing_close":int((~d.bar_visible).sum()),"visible_missing_adr":int((d.bar_visible&~d.scale_known).sum()),
           "issued_sides":int(issued.sum()),"known_paid_sides":int((m>0).sum()),
           "missing_fill_sides":int((issued&(m==0)).sum()),"resolved_sides":int(np.isin(m,BITS).sum()),
           "partly_labeled_sides":int(((m>0)&~np.isin(m,BITS)).sum()),
           "indicator_clock_matches":int((d.indicator_match&d.issued).sum())}
    return {**stamp,**stats,**{f"unknown_{name}":int(((bits[:,j]==2)&issued).sum())
                               for j,name in enumerate(s.BIT_NAMES)}}


def score_levels(data,tag,loss_rows,rel):
    exact=s.classes(data["mask"].to_numpy())
    for name in models(data):
        p=law(data,name)
        know=(exact>=0)&np.isfinite(p).all(axis=1)
        y=exact[know]
        z=p[know]
        date=data.loc[know,"date_id"]
        q=z[np.arange(len(y)),y]
        loss=-np.log(q.clip(1e-8,1))
        score=(z*z).sum(axis=1)+1-2*q
        loss_rows.append({**tag,"model":name,"resolved_sides":len(y),"resolved_days":date.nunique(),
                          "log_loss":daily(date,loss).mean(),"brier":daily(date,score).mean(),
                          "accuracy":daily(date,z.argmax(axis=1)==y).mean()})
        if tag["year"] not in ("all","2017") or not len(y):
            continue
        weights=s.reference.wave.weights(date)
        for c in range(3):
            b=np.minimum((10*z[:,c]).astype(int),9)
            for bin_ in np.unique(b):
                q=b==bin_
                w=weights[q]
                rel.append({**tag,"model":name,"outcome":c,"bin":int(bin_),"rows":int(q.sum()),
                            "weight":float(w.sum()),"predicted":np.average(z[q,c],weights=w),
                            "observed":np.average(y[q]==c,weights=w)})


def compare(data,tag,rows,series):
    labels=data["mask"].to_numpy()
    mask=(labels[:,None]&BITS)>0
    actual=mask.argmax(axis=1)
    p={x:law(data,x) for x in models(data)}
    dates=data.date_id.to_numpy()
    for first,control in PAIR:
        if first not in p or control not in p:
            continue
        a,b=p[first],p[control]
        fill=mask.any(axis=1)&np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
        good=fill&(mask.sum(axis=1)==1)
        if not fill.any():
            continue
        contrast={"log_loss":np.log(a.clip(1e-8,1))-np.log(b.clip(1e-8,1)),
                  "brier":(b*b-a*a).sum(axis=1)[:,None]+2*(a-b)}
        for metric,value in contrast.items():
            eligible=mask[fill]
            x=value[fill]
            for treatment,dd,vec in (
                ("resolved",dates[good],value[np.flatnonzero(good),actual[good]]),
                ("adverse",dates[fill],np.min(np.where(eligible,x,np.inf),axis=1)),
                ("favorable",dates[fill],np.max(np.where(eligible,x,-np.inf),axis=1)),
            ):
                rows.append({**tag,"test":first,"control":control,"metric":metric,"treatment":treatment,
                             "paid_sides":int(fill.sum()),"resolved_sides":int(good.sum())})
                series.append(daily(dd,vec))


def features_by_year(d,bag,tag):
    issued=d[d.issued]
    table=issued[list(s.BIT_NAMES)].to_numpy("int8")
    model=s.joblib.load(s.ROOT/f"MODEL_{tag['market']}.joblib")
    bank=model["bank"]
    rows=[]
    for j,name in enumerate(s.BIT_NAMES):
        act=table[:,j]==1
        observed=table[:,j]<2
        rows.append({**tag,"kind":"predicate","name":name,"issued":len(table),"observed":int(observed.sum()),
                     "activated":int(act.sum()), "activation_frequency":act.mean()})
    for j,cell in enumerate(bank):
        act,observed=cell["clause"].apply(table)
        archived=issued[f"exact_clause_{j}"].astype(bool).to_numpy()
        assert np.array_equal(act,archived)
        rows.append({**tag,"kind":"selected_clause","name":str(cell["id"]),"issued":len(table),
                     "observed":int(observed.sum()),"activated":int(act.sum()),"activation_frequency":act.mean()})
    bag.extend(rows)


def actions(frame,cutoffs):
    lead=frame.loc[frame.side.eq(1),["market","frame","date_id","year","phase","decision","issued"]].set_index("decision")
    assert lead.index.is_unique
    side_pair=frame.pivot(index="decision",columns="side",values=["net","stress"])
    side_pair.columns=[f"{kind}_{'short' if side==-1 else 'long'}" for kind,side in side_pair.columns]
    out=lead.join(side_pair)
    for name in models(frame):
        edges=frame.assign(score=s.margin(frame,name)).pivot(index="decision",columns="side",values="score")
        selected=np.select([edges[1]>edges[-1],edges[1]<edges[-1]],[1,-1],default=0)
        regular=pd.Series(selected,index=edges.index)
        cutoff=cutoffs[name]["threshold"]
        out[f"forced_{name}"]=regular
        out[f"cutoff_{name}"]=regular.where(edges.max(axis=1)>cutoff,0)
    return out.reset_index()


def cash_for(pick,frame,price):
    return np.select([pick.eq(1),pick.eq(-1)],[frame[f"{price}_long"],frame[f"{price}_short"]],default=0.)


def economics(frame,tag,coverage_details,pairs,series):
    uses=[k for k in s.METHODS if f"forced_{k}" in frame]
    for window in ("forced","cutoff"):
        for cost in ("net","stress"):
            payoff={}
            for name in uses:
                action=frame[f"{window}_{name}"]
                cash=cash_for(action,frame,cost)
                payoff[name]=cash
                priced=action.ne(0)&np.isfinite(cash)
                coverage_details.append({**tag,"window":window,"cost":cost,"model":name,
                    "eligible_clocks":len(frame),"forecast_clocks":int(frame.issued.sum()),"orders":int(action.ne(0).sum()),
                    "priced_orders":int(priced.sum()),"unpriced_orders":int((action.ne(0)&~priced).sum()),
                    "known_bps_per_eligible":float(np.nansum(cash)/len(frame)),
                    "bps_per_priced_order":float(cash[priced].mean()) if priced.any() else np.nan})
            if tag["year"]!="all" or tag["phase"]!="forward":
                continue
            for a,b in CASH_PAIRS:
                alt,orig=frame[f"{window}_{a}"],frame[f"{window}_{b}"]
                change=alt.ne(orig)
                value=np.where(change,payoff[a]-payoff[b],0.)
                missing=~np.isfinite(value)
                subtotal=float(np.nansum(value))
                pairs.append({**tag,"window":window,"cost":cost,"test":a,"control":b,"eligible_clocks":len(frame),
                             "changed_choices":int(change.sum()),"known_changed":int((change&~missing).sum()),
                             "changed_to_flat":int((orig.ne(0)&alt.eq(0)).sum()),
                             "changed_from_flat":int((orig.eq(0)&alt.ne(0)).sum()),
                             "same_side_zero_even_if_unpriced":int((~change).sum()),"unpriced_changed":int(missing.sum()),
                             "known_delta_bps_per_eligible":subtotal/len(frame),
                             "unknown_mean_to_erase_known":-subtotal/missing.sum() if missing.any() else np.nan})
                series.append(daily(frame.date_id,np.nan_to_num(value,nan=0.)))


def complete(m,role):
    tag="GATE_" if role=="gate" else ""
    forecast=s.read_frame(f"{tag}CALLS_{m}.parquet")
    outcome=s.read_frame(f"{tag}LABELS_{m}.parquet")
    v=forecast.merge(outcome,on=s.KEY,validate="one_to_one")
    assert len(v)==len(forecast)==len(outcome)
    assert v.issued.eq(np.isfinite(v.soft_0)).all()
    assert v.issued.eq(np.isfinite(v.logit_full_0)).all()
    return v.sort_values(["decision","side"]).reset_index(drop=True)


def main():
    s.verify("LABEL_LOCK.json")
    details,proof,rels,rules=[],[],[],[]
    probabilities,series=[],[]
    cash,cash_deltas,cash_series=[],[],[]
    books=[]
    for m in s.MARKETS:
        fit=s.load_json(s.ROOT/f"TRAINING_{m}.json")
        group=[]
        for phase in ("gate","forward"):
            d=complete(m,phase)
            selected=actions(d,fit["cutoffs"])
            group.append(selected)
            for fr,block in d.groupby("frame"):
                tag={"market":m,"frame":int(fr),"phase":phase}
                earnings=selected[selected.frame.eq(fr)]
                if phase=="forward":
                    compare(block,tag,probabilities,series)
                    summary={**tag,"year":"all"}
                    details.append(coverage(block,summary))
                    score_levels(block,summary,proof,rels)
                    economics(earnings,summary,cash,cash_deltas,cash_series)
                for year,local in block.groupby("year"):
                    packet={**tag,"year":str(year)}
                    details.append(coverage(local,packet))
                    score_levels(local,packet,proof,rels)
                    features_by_year(local,rules,packet)
                    economics(earnings[earnings.year.eq(year)],packet,cash,cash_deltas,cash_series)
        name=f"BOOK_{m}.parquet"
        s.put_frame(name,pd.concat(group,ignore_index=True))
        books.append(name)
        print("scored",m,flush=True)
    rel=pd.DataFrame(rels)
    rel["abs_weighted"]=(rel.predicted-rel.observed).abs()*rel.weight
    ece=rel.groupby(["market","frame","phase","year","model","outcome"],as_index=False).agg(
        count=("rows","sum"),weight=("weight","sum"),gap=("abs_weighted","sum"))
    ece["expected_calibration_error"]=ece.gap/ece.weight
    tables={"COVERAGE.csv":pd.DataFrame(details),"FORECAST_SCORES.csv":pd.DataFrame(proof),"RELIABILITY.csv":rel,
            "CALIBRATION.csv":ece,"ACTIVATIONS.csv":pd.DataFrame(rules),
            "PAIRED_FORECAST.csv":s.reference.wave.interval_table(probabilities,series,"forward"),
            "ECONOMICS.csv":pd.DataFrame(cash),
            "PAIRED_ECONOMICS.csv":s.reference.wave.interval_table(cash_deltas,cash_series,"forward")}
    for name,val in tables.items():
        s.put_frame(name,val)
    s.seal("SCORE_LOCK.json",["LABEL_LOCK.json",*books,*tables],paired_probability_rows=len(probabilities),
           paired_economics_rows=len(cash_deltas),resamples=8192)


if __name__=="__main__":
    main()
