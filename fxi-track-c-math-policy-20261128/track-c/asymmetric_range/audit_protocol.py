"""Read-only audit of fold custody, partial outcomes, marginal comparators, and shadow denominators."""

from asym_data import ROOT,FX,SYMBOLS,digest,fdata,labels,load,save,save_csv
import numpy as np
import pandas as pd


def main():
    supplement=load(ROOT/"SUPPLEMENT_SEAL.json")
    assert all(digest(ROOT/k)==v for k,v in supplement["files"].items())
    support=pd.read_parquet(ROOT/"REHEARSAL_SUPPORT.parquet")
    shadows=[];missing=[];folds=[];sensitivity=[];fallback=[]
    for m in SYMBOLS:
        y=labels(m,"forward").set_index("decision_ms")
        prev=labels(m,"prior").set_index("decision_ms")
        for fr in (5,15):
            f=fdata(m,fr);calendar=f[f.eligible].copy()
            info=load(ROOT/f"CELL_{m}_{fr}.json")
            for yr in range(2015,2019):
                stage=info["stages"][str(yr)]
                for block,limit,lo in (("train",yr-2,2013),("cal",yr-1,yr-1)):
                    days=np.sort(np.unique(calendar.loc[calendar.year.eq(limit),"decision_ms"].to_numpy()//86_400_000))
                    boundary=days[-10]*86_400_000
                    prior=calendar[calendar.supported&calendar.year.between(lo,limit)&(calendar.decision_ms+17*60000<boundary)]
                    qualified=prev.loc[prior.decision_ms];qualified=qualified[qualified.complete]
                    assert len(qualified)==stage[block+"_complete"]
                    last_label=int(max(qualified.index)+17*60000)
                    assert last_label==stage[block+"_last_label_ms"]
                    assert len(days[days*86_400_000>last_label])>=10
                    folds.append({"market":m,"frame":fr,"prediction_year":yr,"block":block,"qualified_rows":len(qualified),
                                  "omitted_boundary_sessions":int(sum(days*86_400_000>last_label))})
            e=calendar[calendar.year>=2018]
            yy=y.loc[e.decision_ms]
            for yr,ymask in [("all",np.ones(len(e),bool))]+[(str(year),e.year.eq(year).to_numpy()) for year in range(2018,2022)]:
                for side in ("long","short"):
                    for stratum,mask in (("all eligible",ymask),("forecast support",ymask&e.joint.to_numpy()),
                                         ("unavailable forecast inputs",ymask&~e.joint.to_numpy())):
                        sub=yy.loc[mask,side]
                        seen=sub.dropna()
                        shadows.append({"market":m,"frame":fr,"period":yr,"stratum":stratum,"side":side,"eligible":len(sub),
                          "paired_prices":len(seen),"unknown_payoff":len(sub)-len(seen),"net_positive":int((seen>0).sum()),
                          "net_positive_fraction":float((seen>0).mean()),"mean_net_bps":float(seen.mean())})
            for yr,g in f[f.year.ge(2018)].groupby("year"):
                state=np.select([~g.eligible,~g.base_ok,~g.supported,~g.joint],
                    ["calendar excluded","60-minute prefix missing","native history missing","companion frame history missing"],default="both views supported")
                for name,n in zip(*np.unique(state,return_counts=True)):
                    missing.append({"market":m,"frame":fr,"year":yr,"status":name,"clocks":int(n)})
            meta=load(ROOT/f"SUPPLEMENT_MODEL_{m}_{fr}.json")
            assert digest(ROOT/meta["file"])==meta["sha256"]
            with np.load(ROOT/meta["file"]) as sup, np.load(ROOT/f"PRED_{m}_{fr}.npz") as base:
                assert np.array_equal(sup["t"],base["decision_ms"])
                np.testing.assert_allclose(sup["stable_slot_tilt"],2*np.array(meta["slot_shares"])[base["slot"].astype(int)]-1)
                yr_orig=load(ROOT/f"CELL_{m}_{fr}.json")["stages"]["2018"]
                assert sum(meta["calibration_examples_by_slot"])==yr_orig["cal_complete"]
                for n,v in zip(meta["calibration_examples_by_slot"],meta["slot_shares"]):
                    if n<100:assert v==meta["full_calibration_share"]
                for arm in ("pooled","split"):
                    for task in ("first","terminal"):
                        np.testing.assert_allclose(sup[f"rep.{arm}.{task}"].sum(axis=1),1.,atol=1e-12)
                    np.testing.assert_allclose(sup["inclusive."+arm].sum(axis=1),1.,atol=1e-12)
                yy=y.loc[sup["t"]];full=yy.complete.to_numpy()
                u=yy.u.to_numpy()[full]/base["b"][full];d=yy.d.to_numpy()[full]/base["b"][full]
                loss=lambda v,p:np.maximum(.9*(v-p),-.1*(v-p))
                q=sup["pooled_raw"][full]
                gains=[(loss(v,q)-loss(v,base[k][full])).mean() for v,k in ((u,"raw_up"),(d,"raw_down"))]
                sensitivity.append({"market":m,"frame":fr,"raw_score_mean_gain":np.mean(gains),
                    "replica_action_changes":int(np.sum(sup["rep.split.action"]!=base["split.action"])),
                    "extra_identified_forward_crossings":int((~full&yy["first"].ge(0).to_numpy()).sum())})
            fallback.append({"market":m,"frame":fr,"sub_100_slots":int(sum(n<100 for n in meta["calibration_examples_by_slot"])),
                 "additional_identified_train_crossings":meta["additional_identified_first_crossing_train_rows"]})
    sens=pd.DataFrame(sensitivity);orig=pd.read_csv(ROOT/"REVIEW_SENSITIVITIES.csv")
    combined=sens.merge(orig,on=["market","frame"],validate="one_to_one")
    np.testing.assert_allclose(combined.raw_score_mean_gain,(combined.raw_up_gain_over_pooled+combined.raw_down_gain_over_pooled)/2,atol=1e-12)
    assert np.array_equal(combined.replica_action_changes,combined.replica_split_action_changes)
    save_csv(ROOT/"ALL_ELIGIBLE_SHADOW.csv",pd.DataFrame(shadows))
    save_csv(ROOT/"COVERAGE_REASONS.csv",pd.DataFrame(missing))
    save_csv(ROOT/"PURGED_FOLDS.csv",pd.DataFrame(folds))
    save_csv(ROOT/"REVIEW_FALLBACKS.csv",pd.DataFrame(fallback))
    save(ROOT/"SUPPLEMENT_VERIFICATION.json",{"status":"PASS","checked_core_and_calibration_blocks":len(folds),
         "states_in_sealed_2017_support":len(support),"replica_split_action_changes":int(sens.replica_action_changes.sum()),
         "raw_score_matched_gain_positive_cells":int((sens.raw_score_mean_gain>0).sum()),
         "extra_known_crossings_on_forward_gaps_in_cell_views":int(sens.extra_identified_forward_crossings.sum()),
         "nonzero_long_or_short_probe":"All-eligible shadow marks written per market, frame, year and side."})
    print("checked",len(folds),"purged blocks and",len(sens),"pre-settlement sensitivity cells")


if __name__=="__main__":main()
