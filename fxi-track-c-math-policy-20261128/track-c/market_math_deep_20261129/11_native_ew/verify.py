"""Independently read back forecast, payoff and native prefix evidence."""

from hashlib import sha256
import sys

import pre as p
import native
import numpy as np
import pandas as pd
import study as s
from watch import crossing

STAGES=("INPUT_LOCK","NATIVE_LOCK","MODEL_DESIGN","FIT_LOCK","FORECAST_LOCK","LABEL_LOCK",
        "APPEND_INPUT_LOCK","APPEND_RESULT_LOCK","WATCH_LOCK","SCORE_LOCK")


def replay_native():
    audits=[]
    primary=native.read_lines("NATIVE_RESULTS.jsonl")
    obj=native.read_lines("APPEND_RESULTS.jsonl")
    all_result={(x["kind"],x["key"]):x for x in primary+obj}
    selected=[next(x for x in primary if x["kind"]=="primary" and x["phase"]=="fit" and x["status"]=="ok"),
              next(x for x in primary if x["kind"]=="primary" and x["key"].startswith("USTech")
                   and x["phase"]=="forward" and x["status"]=="ok" and x["state"]["active_c"]),
              next(x for x in primary if x["kind"]=="left36" and x["status"]=="ok"),
              next(x for x in obj if x["status"]=="ok")]
    keys={(x["kind"],x["key"]) for x in selected}
    all_inputs=native.read_lines("PREFIXES.jsonl")+native.read_lines("APPEND_PREFIXES.jsonl")
    assert len(all_result)==len(all_inputs)
    for q in all_inputs:
        key=(q["kind"],q["key"])
        target=all_result[key]
        minutes=[pd.Timestamp(x[0]) for x in q["bars"]]
        assert max(minutes)<pd.Timestamp("2022-01-01",tz="UTC")
        np.testing.assert_array_equal(np.diff([x.timestamp() for x in minutes]),
                                      np.repeat(int(q["key"].split("_")[1])*60,len(minutes)-1))
        assert sha256(p.canonical(q["bars"])).hexdigest()==q["input_sha256"]==target["input_sha256"]
        if target["status"]=="ok":
            assert target["state"]["cutoff_time"]==q["bars"][-1][0]
            assert target["state"]["cutoff_index"]==len(q["bars"])-1
    peer=native.Child()
    try:
        for job in all_inputs:
            key=(job["kind"],job["key"])
            if key not in keys:
                continue
            former=all_result[key]
            new=peer.run(job)
            assert new["status"]=="ok",new
            assert new["full_result_sha256"]==former["full_result_sha256"],key
            audits.append({"kind":key[0],"key":key[1],"full_result_sha256":new["full_result_sha256"],
                           "input_bars":len(job["bars"])})
    finally:
        peer.close()
    return audits


def independent_scores():
    forecast=p.read_frame("CALLS.parquet").query("window == 'primary' and phase == 'forward'").copy()
    table=forecast.merge(p.read_frame("LABELS.parquet"),on=s.KEY,validate="one_to_one")
    g=table[table.native_guides.gt(0)&table["mask"].isin([1,2,4])]
    y=np.eye(3)[g["mask"].map({1:0,2:1,4:2})]
    scores={}
    for model in ("native","ordinary","shifted"):
        probs=g[[f"logistic_{model}_{i}" for i in range(3)]].to_numpy(float)
        probs/=probs.sum(axis=1,keepdims=True)
        scores[model]=((probs-y)**2).sum(axis=1)
    refs=pd.read_csv(p.ROOT/"PAIRED.csv")
    proof=[]
    for control in ("ordinary","shifted"):
        gain=(g.assign(delta=scores[control]-scores["native"]).groupby("date_id").delta.mean().mean())
        z=refs[(refs.market=="ALL")&(refs.method=="logistic")&(refs.band=="prior_active_c")&(refs.test=="native")
               &(refs.control==control)&(refs.label_treatment=="resolved")]
        assert len(z)==1 and len(g)==z.known_sides.iloc[0]
        np.testing.assert_allclose(gain,z.gain.iloc[0],rtol=0,atol=1e-13)
        proof.append({"compared":control,"known_active_sides":len(g),"gain":float(gain)})
    assert np.array_equal(table[[f"hgb_native_{i}" for i in range(3)]].to_numpy(),
                          table[[f"hgb_all_state_{i}" for i in range(3)]].to_numpy(),equal_nan=True)
    return table,proof


def wave_mask_check(f):
    matches=[]
    wave=p.read_json("../../market_math_wave1_20261129/DELIVERY.json")["files"]
    primary=f[f.adr_supported&f["mask"].gt(0)]
    for (market,frame),data in primary.groupby(["market","frame"]):
        name=f"FORWARD_{market}_{frame}.parquet"
        loc=p.WAVE/name
        assert p.digest(loc)==wave[name]
        keys=["date_id","t","side"]
        template=p.read_frame(str(loc),columns=keys+["eq30"])
        check=data.merge(template,on=keys,validate="one_to_one")
        assert len(check)==len(data)
        np.testing.assert_array_equal(check["mask"],check.eq30)
        matches.append({"market":market,"frame":int(frame),"matches":len(check)})
    return matches


def book_check():
    book=p.read_frame("BOOK.parquet").query("phase == 'forward'")
    native_choice=book.forced_native.to_numpy()
    ordinary=book.forced_ordinary.to_numpy()
    proof=0.
    changed_count=0
    for n,c,long,short in zip(native_choice,ordinary,book.net_long,book.net_short,strict=True):
        if n==c:
            continue
        lookup={1:long,-1:short,0:0.}
        changed_count+=1
        proof+=lookup[n]-lookup[c]
    row=pd.read_csv(p.ROOT/"PAIRED_BOOK.csv").query(
        "market == 'ALL' and policy == 'forced' and test == 'native' and control == 'ordinary'"
    ).iloc[0]
    assert len(book)==int(row.eligible) and changed_count==row.market_changes
    np.testing.assert_allclose(proof/len(book),row.known_net_delta_bp_per_eligible,atol=1e-13,rtol=0)
    return {"changed":changed_count,"subtotal":float(proof),"evaluated_clocks":len(book)}


def fit_coverage():
    roster=p.read_frame("ROSTER.parquet").query("phase == 'fit'")
    y=p.read_frame("FIT_LABELS.parquet")
    states=p.read_frame("STATES.parquet").query("phase == 'fit' and window == 'primary'")
    d=roster.merge(y,on="key",how="left",validate="one_to_many")
    d=d.merge(states[["key","side","native_guides"]],on=s.KEY,how="left",validate="many_to_one")
    rows=[]
    for (market,frame,year),g in d.groupby(["market","frame","year"]):
        known=g["mask"].isin([1,2,4])
        rows.append({"market":market,"frame":int(frame),"year":int(year),"eligible":g.key.nunique(),
                     "native_ok_clocks":g.loc[g.prefix_ready,"key"].nunique(),
                     "paid_sides":int(g["mask"].gt(0).sum()),"resolved":int(known.sum()),
                     "resolved_clocks":g.loc[known,"key"].nunique(),
                     "resolved_active_clocks":g.loc[known&g.native_guides.gt(0),"key"].nunique()})
    return pd.DataFrame(rows)


def watch_check():
    assert crossing(100,112,96,98,110,1)==(0,True)
    assert crossing(111,112,96,98,110,1)==(1,False)
    assert crossing(97,112,96,98,110,1)==(-1,False)
    a=pd.read_csv(p.ROOT/"LEVEL_TOUCHES.csv")
    f=a[a.phase.eq("forward")].pivot(index=["key","guide"],columns="kind",
                                     values=["observation","limit_or_B_first"])
    common=(f["observation"]=="graded").all(axis=1)
    return {"common_still_ahead_forward_slots":int(common.sum()),
            "same_support_certain_touches":{level:int((f.loc[common,("limit_or_B_first",level)]==1).sum())
                                           for level in s.LEVELS}}


def main():
    for n in STAGES:
        p.verify(n+".json")
    roster=p.read_frame("ROSTER.parquet")
    assert not roster.duplicated(["market","decision"]).any()
    f,score_proof=independent_scores()
    result={"oracle_native":replay_native(),"independent_brier":score_proof,"known_book_steps":book_check(),
            "wave_paid_labels":wave_mask_check(f),"watch_readback":watch_check(),"reserve_decoded":False}
    fit=fit_coverage()
    assert fit.resolved.sum()==p.read_json("TRAINING.json")["fit_rows"]
    if sys.argv[1:]==["record"]:
        p.write_json("VERIFICATION.json",result)
        p.write_frame("FIT_COVERAGE.csv",fit)
    if (p.ROOT/"DELIVERY.json").exists():
        p.verify("DELIVERY.json")
    print(result)


if __name__=="__main__":
    main()
