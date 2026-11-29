"""Score fixed larger budgets on coherent tight H60 labels."""

import capacity as c
import numpy as np
import pandas as pd

TIGHT_KEYS=c.KEY[:4]
BITS=np.array([1,2,4],dtype=np.uint8)


def daily(dates,x):
    return pd.Series(x).groupby(np.asarray(dates)).mean()


def possible_after_60(masks):
    """Enumerate first event bin and side, retaining only compatible paths."""
    feasible=np.zeros((len(masks),3),bool)
    for when in range(3):
        for side in (0,1):
            trajectory=np.where(np.arange(3)<when,4,BITS[side])
            feasible[:,side]|=((masks&trajectory)>0).all(axis=1)
    feasible[:,2]=((masks&4)>0).all(axis=1)
    return feasible


def outcome(market):
    c.verify("FORECAST_LOCK.json")
    name=f"LABELS_{market}.parquet"
    old=pd.read_parquet(c.original_file(name),use_threads=False,filters=[("geometry","==",3)])
    matrix=old.pivot(index=TIGHT_KEYS,columns="deadline",values="mask").reset_index()
    return matrix.rename(columns={d:f"mask_{d}" for d in (15,30,60)})


def law(frame,arm,budget):
    p=frame[c.columns(arm,budget)].to_numpy(float)
    return p/p.sum(axis=1,keepdims=True)


def loss(p):
    return (p*p).sum(axis=1)[:,None]+1-2*p


def aggregate(market,rows,forecast,baseline,summaries,coverage,within,result_a,series_a,result_r,series_r,
              result_change,series_change):
    admissible=possible_after_60(rows[["mask_15","mask_30","mask_60"]].to_numpy(np.uint8))
    paid=rows.mask_60.gt(0).to_numpy()
    assert np.array_equal(paid,admissible.any(axis=1))
    assert not (paid&~rows.scenario).any()
    old_allowed=(rows.mask_60.to_numpy()[:,None]&BITS)>0
    assert not (admissible&~old_allowed).any()
    known=admissible.sum(axis=1)==1
    only=admissible.argmax(axis=1)
    dates=rows.date_id.to_numpy()
    tag={"market":market,"phase":forecast}
    blocks={
        n:{arm:law(rows,arm,n) for arm in c.ARMS} for n in c.BUDGETS
    }
    ls={n:{arm:loss(p) for arm,p in by.items()} for n,by in blocks.items()}
    years=[*np.unique(rows.year),"all"]
    labels_n=admissible.sum(axis=1)
    delta={n:g["direct"]-g["residual"] for n,g in ls.items()}
    for year in years:
        keep=np.ones(len(rows),dtype=bool) if year=="all" else rows.year.eq(int(year)).to_numpy()
        y=keep&known
        covered=keep&paid
        coverage.append({**tag,"year":year,"eligible":int(keep.sum()),"issued":int((keep&rows.scenario).sum()),
                         "missing_entry":int((keep&rows.scenario&~paid).sum()),"paid":int(covered.sum()),
                         "resolved":int(y.sum()),"ambiguous":int((covered&(labels_n>1)).sum()),
                         "h60_mask_narrowed":int((covered&(admissible!=old_allowed).any(axis=1)).sum()),
                         "paid_dates":len(np.unique(dates[covered]))})
        for n,pair in blocks.items():
            a=delta[n]
            a_res=daily(dates[y],a[np.flatnonzero(y),only[y]])
            a_min=daily(dates[covered],np.min(np.where(admissible[covered],a[covered],np.inf),axis=1))
            a_max=daily(dates[covered],np.max(np.where(admissible[covered],a[covered],-np.inf),axis=1))
            label={**tag,"year":year,"rounds":n}
            baseline.append({**label,"resolved_gain":a_res.mean(),"adverse_gain":a_min.mean(),
                             "favorable_gain":a_max.mean(),"paid":int(covered.sum()),"resolved":int(y.sum())})
            for arm,prob in pair.items():
                p=prob[np.flatnonzero(y),only[y]]
                value=ls[n][arm][np.flatnonzero(y),only[y]]
                summaries.append({**label,"arm":arm,"brier":daily(dates[y],value).mean(),
                                  "log_loss":daily(dates[y],-np.log(p.clip(1e-8,1))).mean(),
                                  "resolved":int(y.sum())})
                if n>40 and year=="all":
                    pure=ls[40][arm]-ls[n][arm]
                    within.append({**tag,"rounds":n,"arm":arm,"resolved_gain_vs_40":daily(
                        dates[y],pure[np.flatnonzero(y),only[y]]).mean(),"adverse_gain_vs_40":daily(
                        dates[covered],np.min(np.where(admissible[covered],pure[covered],np.inf),axis=1)).mean()})
            if n==40 or year!="all" or forecast!="forward":
                continue
            compare={**tag,"rounds":n,"paid_sides":int(covered.sum()),"resolved_sides":int(y.sum())}
            result_a.append(compare)
            series_a.append(a_min)
            result_r.append(compare)
            series_r.append(a_res)
            effect=a-delta[40]
            result_change.append(compare)
            # Positive means capacity widens the residual's advantage at the same coherent label.
            series_change.append(daily(dates[covered],np.min(np.where(
                admissible[covered],effect[covered],np.inf),axis=1)))


def main():
    c.verify("FORECAST_LOCK.json")
    baseline,summaries,coverage,within=[],[],[],[]
    a,r,z=[],[],[]
    a_series,r_series,z_series=[],[],[]
    picked=[]
    for m in c.e.m.MARKETS:
        calls=c.read_frame(f"CALLS_{m}.parquet")
        assert calls.geometry.eq(3).all() and calls.deadline.eq(60).all()
        joined=calls.merge(outcome(m),on=TIGHT_KEYS,validate="one_to_one")
        assert len(joined)==len(calls)
        picked.append({"market":m,"source_label_sha256":c.digest(c.original_file(f"LABELS_{m}.parquet")),
                       "tight_H60_scenario_sides":len(joined),"through_2021_only":bool(joined.year.max()<=2021)})
        for phase,v in (("gate",joined[joined.year.eq(2017)]),("forward",joined[joined.year.ge(2018)])):
            aggregate(m,v,phase,baseline,summaries,coverage,within,a,a_series,r,r_series,z,z_series)
    assert len(a)==len(r)==len(z)==8
    table=c.e.m.upstream.interval_table
    files={"GAINS_BY_YEAR.csv":pd.DataFrame(baseline),"SCORECARD.csv":pd.DataFrame(summaries),
           "COVERAGE.csv":pd.DataFrame(coverage),"WITHIN_HEAD.csv":pd.DataFrame(within),
           "PRIMARY_ADVERSE.csv":table(a,a_series,"forward"),"PRIMARY_RESOLVED.csv":table(r,r_series,"forward"),
           "CAPACITY_EFFECT.csv":table(z,z_series,"forward")}
    for name,data in files.items():
        c.put_frame(name,data)
    c.put_json("LABEL_RECEIPT.json",picked)
    c.seal("SCORE_LOCK.json",["FORECAST_LOCK.json","LABEL_RECEIPT.json",*files],
           forecast_cells_per_family=8,resamples=8192,coherent_path_marginals=True)


if __name__=="__main__":
    main()
