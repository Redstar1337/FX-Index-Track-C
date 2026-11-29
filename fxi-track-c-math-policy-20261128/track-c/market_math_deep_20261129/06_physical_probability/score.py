"""Grade reference and native calls on common labels with ambiguity bounds."""

import experiment as e
import numpy as np
import pandas as pd

OUTCOMES = ("favorable", "adverse", "neither")
BITS = np.array([1,2,4])


def daily(dates, values):
    return pd.Series(values).groupby(np.asarray(dates)).mean()


def law(frame, name):
    p = frame[[f"{name}_{i}" for i in range(3)]].to_numpy(float)
    return p/p.sum(axis=1,keepdims=True)


def quantify(frame, tag, scores, reliability):
    admissible = (frame["mask"].to_numpy()[:,None]&BITS)>0
    decided = admissible.sum(axis=1)==1
    labeled = admissible.any(axis=1)
    label = admissible.argmax(axis=1)
    dates = frame.date_id.to_numpy()
    k = np.arange(len(frame))
    for name in e.CALL_MODELS:
        if not frame[f"{name}_0"].notna().any():
            continue
        p = law(frame,name)
        known = decided & np.isfinite(p).all(axis=1)
        payable = labeled & np.isfinite(p).all(axis=1)
        q = (p*p).sum(axis=1)[:,None]+1-2*p
        d = {"target":name,"graded":int(known.sum()),"paid":int(payable.sum()),
             "brier":daily(dates[known],q[k[known],label[known]]).mean(),
             "log_loss":daily(dates[known],-np.log(p[k[known],label[known]].clip(1e-8,1))).mean(),
             "brier_best":daily(dates[payable],np.min(np.where(admissible[payable],q[payable],np.inf),axis=1)).mean(),
             "brier_worst":daily(dates[payable],np.max(np.where(admissible[payable],q[payable],-np.inf),axis=1)).mean()}
        for c,outcome in enumerate(OUTCOMES):
            d["observed_"+outcome] = daily(dates[known],label[known]==c).mean()
            d["predicted_"+outcome] = daily(dates[known],p[known,c]).mean()
        scores.append({**tag,**d})
        if tag["year"] not in ("all","2017") or not known.any():
            continue
        w = e.m.upstream.weights(dates[known])
        for c,outcome in enumerate(OUTCOMES):
            pred = p[known,c]
            obs = label[known]==c
            buckets = np.minimum((10*pred).astype(int),9)
            for j in np.unique(buckets):
                chosen = buckets==j
                mass = w[chosen]
                reliability.append({**tag,"target":name,"outcome":outcome,"bin":int(j),
                                    "count":int(chosen.sum()),"weight":mass.sum(),
                                    "observed":np.average(obs[chosen],weights=mass),
                                    "predicted":np.average(pred[chosen],weights=mass)})


def comparison(frame, tag, rows, vectors):
    mask = frame["mask"].to_numpy()
    adm = (mask[:,None]&BITS)>0
    targets = adm.argmax(axis=1)
    names = [name for name in e.CALL_MODELS if frame[f"{name}_0"].notna().any()]
    probabilities = {name:law(frame,name) for name in names}
    for test, control in e.PAIRED:
        if test not in probabilities or control not in probabilities:
            continue
        a,b = probabilities[test],probabilities[control]
        valid = adm.any(axis=1) & np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if not valid.any():
            continue
        resolved = valid & (adm.sum(axis=1)==1)
        diff = (b*b-a*a).sum(axis=1)[:,None]+2*(a-b)
        z = {
            "resolved": daily(frame.date_id[resolved],diff[np.flatnonzero(resolved),targets[resolved]]),
            "adverse": daily(frame.date_id[valid],np.min(np.where(adm[valid],diff[valid],np.inf),axis=1)),
            "favorable": daily(frame.date_id[valid],np.max(np.where(adm[valid],diff[valid],-np.inf),axis=1)),
        }
        for treatment, v in z.items():
            if not len(v):
                continue
            rows.append({**tag,"test":test,"control":control,"treatment":treatment,
                         "resolved_rows":int(resolved.sum()),"paid_rows":int(valid.sum())})
            vectors.append(v)


def coherence(f,basis):
    result = []
    ordered = f.loc[f.scenario].sort_values(e.m.KEY)
    for group,data in ordered.groupby(["year","geometry"]):
        assert len(data)%3 == 0
        assert (data.deadline.to_numpy().reshape(-1,3)==np.array(e.m.FORECASTS)).all()
        for name in e.CALL_MODELS:
            a = data[[f"{name}_0",f"{name}_1"]].to_numpy(float).reshape(-1,3,2)
            active = np.isfinite(a).all(axis=(1,2))
            if not active.any():
                continue
            inconsistent = (np.diff(a[active],axis=1)<-1e-7).any(axis=(1,2))
            result.append({"basis":basis,"year":int(group[0]),"geometry":e.m.GEOMETRY[group[1]],"model":name,
                           "curves":int(active.sum()),"nonmonotone":int(inconsistent.sum())})
    return result


def wave_compare(basis,frame,outputs):
    if basis not in ("EURUSD","USTech") or not frame.year.ge(2018).any():
        return
    name = f"FORWARD_{basis}_5.parquet"
    archive = e.WAVE/name
    files = e.read_json(e.WAVE/"DELIVERY.json")["files"]
    assert e.sha(archive)==files[name]
    old = pd.read_parquet(archive,columns=e.m.KEY[:3]+["eq15","eq30","eqmask"],use_threads=False)
    p = frame.loc[frame.year.ge(2018)&frame.geometry.eq(1)&frame["mask"].gt(0),
                  e.m.KEY+["mask"]].merge(old,on=e.m.KEY[:3],validate="many_to_one")
    for h,col in ((15,"eq15"),(30,"eq30"),(60,"eqmask")):
        a = p[p.deadline.eq(h)]
        eq = a["mask"].to_numpy()==a[col].to_numpy()
        outputs.append({"market":basis,"horizon":h,"compared":len(a),"identical":int(eq.sum()),
                        "mismatches":int((~eq).sum())})
        assert eq.all(), (basis,h,p.loc[a.index[~eq]].head())


def main():
    e.verify("LABEL_LOCK.json")
    coverage,scores,reliability,ordered,readback = [],[],[],[],[]
    p_ref,v_ref,p_native,v_native = [],[],[],[]
    for basis in e.BASIS:
        f=e.read_table(f"CALLS_{basis}.parquet")
        y=e.read_table(f"LABELS_{basis}.parquet")
        np.testing.assert_array_equal(f[e.m.KEY],y[e.m.KEY])
        f["mask"]=y["mask"]
        assert not (f["mask"].gt(0)&~f.scenario).any()
        wave_compare(basis,f,readback)
        ordered.extend(coherence(f,basis))
        pair,vectors=(p_native,v_native) if basis.startswith("NQ") else (p_ref,v_ref)
        for (geom,horizon),data in f.groupby(["geometry","deadline"],sort=False):
            tag={"basis":basis,"geometry":e.m.GEOMETRY[geom],"deadline":int(horizon)}
            forward=data[data.year.ge(2018)]
            if len(forward):
                comparison(forward,tag,pair,vectors)
            for label,group in [("all",forward)]+[(str(n),x) for n,x in data.groupby("year")]:
                if group.empty:
                    continue
                stamp={**tag,"year":label}
                count = e.classes(group["mask"].to_numpy())
                paid = group["mask"].gt(0)
                coverage.append({**stamp,"eligible":len(group),"calendar_days":group.date_id.nunique(),
                                 "primary_adr_days":group.loc[group.primary_adr.gt(0),"date_id"].nunique()
                                 if not basis.startswith("NQ") else np.nan,
                                 "study_adr_days":group.loc[group.adr.gt(0),"date_id"].nunique(),
                                 "missing_decision_close":int((~group.seen).sum()),
                                 "usable_bar_missing_ruler":int((group.seen&~group.issued).sum()),
                                 "outside_tight_shape":int((group.issued&~group.scenario).sum()),
                                 "issued":int(group.scenario.sum()),"missing_fill":int((group.scenario&~paid).sum()),
                                 "paid":int(paid.sum()),"resolved":int((count>=0).sum()),
                                 "ambiguous":int((paid&(count<0)).sum()),
                                 "possible_both":int(group["mask"].eq(3).sum()),
                                 "archive_indicator_clock_matched":int((group.scenario&group.indicator_match).sum())})
                quantify(group,stamp,scores,reliability)
        print("scored",basis,flush=True)
    reliability = pd.DataFrame(reliability)
    reliability["weighted_gap"] = (reliability.predicted-reliability.observed).abs()*reliability.weight
    rel = reliability.groupby(["basis","geometry","deadline","year","target","outcome"],as_index=False).agg(
        count=("count","sum"),weight=("weight","sum"),abs_gap=("weighted_gap","sum"))
    rel["ece"] = rel.abs_gap/rel.weight
    output={"COVERAGE.csv":pd.DataFrame(coverage),"SCORES.csv":pd.DataFrame(scores),
            "CALIBRATION.csv":reliability,"CALIBRATION_SUMMARY.csv":rel,"COHERENCE.csv":pd.DataFrame(ordered),
            "WAVE_MASK_REPLAY.csv":pd.DataFrame(readback),
            "PAIRED_PHYSICAL.csv":e.m.upstream.interval_table(p_ref,v_ref,"forward"),
            "PAIRED_NATIVE.csv":e.m.upstream.interval_table(p_native,v_native,"forward")}
    for name,table in output.items():
        e.write_table(name,table)
    e.seal("SCORE_LOCK.json",["LABEL_LOCK.json",*output],forecast_contrasts=len(p_ref),
           native_contrasts=len(p_native),bootstrap_draws=8192)


if __name__ == "__main__":
    main()
