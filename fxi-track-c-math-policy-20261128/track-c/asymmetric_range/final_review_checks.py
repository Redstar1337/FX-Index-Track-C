"""Check the final advisory findings against the sealed forecasts, scores and controls."""

from asym_data import ROOT,MENUS,SYMBOLS,digest,fdata,load,save,save_csv
import numpy as np
import pandas as pd


def main():
    reg=pd.read_csv(ROOT/"REGISTRY.csv");diff=pd.read_csv(ROOT/"CONTRASTS.csv")
    score=pd.read_csv(ROOT/"DIRECTION_SCORES.csv");econ=pd.read_csv(ROOT/"ECONOMICS.csv")
    pre=pd.read_csv(ROOT/"REHEARSAL_SCORES.csv");changes=pd.read_csv(ROOT/"ACTION_CHANGES.csv")
    lower=diff.joint_low>1e-12
    positive=diff[lower]
    band_controls=diff[diff.control.isin(["matched_equal","retained_equal"])]
    assert not (band_controls.joint_low>0).any()
    assert not diff[(diff.family=="economics")&diff.control.eq("cash")].point_low.gt(0).any()
    best={};rows=[]
    for m in SYMBOLS:
        for fr in (5,15):
            s=score[(score.market==m)&score.frame.eq(fr)&score.period.eq("all")&score.task.eq("terminal")]
            best.setdefault(s.loc[s.nll.idxmin(),"arm"],[]).append(f"{m}_{fr}")
            n=s.iloc[0][["lower_events","middle_events","upper_events"]].to_numpy(float)
            training=load(ROOT/f"CELL_{m}_{fr}.json")["models"]["price"]["counts"]["terminal"]
            exante=(np.array(training)+.5)/(sum(training)+1.5);freq=n/n.sum()
            earlier_nll=float(-freq@np.log(exante));oracle=float(-sum(v*np.log(v) for v in freq if v))
            with np.load(ROOT/f"PRED_{m}_{fr}.npz") as p:
                odd=(p["tilt"]-p["reflected_tilt"])/2;even=(p["tilt"]+p["reflected_tilt"])/2
                rows.append({"market":m,"frame":fr,"best_terminal_model":s.loc[s.nll.idxmin(),"arm"],
                  "local_prior_frequency_nll":earlier_nll,"hindsight_frequency_entropy":oracle,
                  "split_nll":s[s.arm=="split"].nll.iloc[0],
                  "split_and_pooled_terminal_identical":bool(np.array_equal(p["split.terminal"],p["pooled.terminal"])),
                  "rms_odd_tilt":float(np.sqrt(np.mean(odd**2))),"rms_even_tilt":float(np.sqrt(np.mean(even**2))),
                  "max_equal_width_error":float(np.max(abs(p["width"]*(1+p["tilt"])+p["width"]*(1-p["tilt"])-2*p["width"])))})
    split=econ[(econ.arm=="split")&econ.period.eq("all")]
    long=split[split.side=="long"];short=split[split.side=="short"]
    assert long.orders.sum()==422 and short.orders.sum()==364 and long.priced.sum()==421 and short.priced.sum()==364
    both=set(long.loc[long.orders>0,["market","frame"]].itertuples(index=False,name=None)) & set(short.loc[short.orders>0,["market","frame"]].itertuples(index=False,name=None))
    enough=pre[(pre.arm=="split")&pre.active_weeks.ge(4)]
    assert len(enough)==2 and enough.market.eq("GBPUSD").all() and enough.side.eq("long").all()
    assert sum(reg.tier=="watch")==4 and sum(reg.tier=="lead")==0
    assert all(reg.loc[reg.tier.eq("watch"),"frame"]==5)
    addon=load(ROOT/"SUPPLEMENT_SEAL.json")
    assert addon["files"]["PRE_SETTLEMENT_ADDENDUM.md"]==digest(ROOT/"PRE_SETTLEMENT_ADDENDUM.md")
    add_time=pd.Timestamp(addon["utc"]).timestamp()
    assert all((ROOT/f"FORWARD_{m}.parquet").stat().st_mtime>=add_time for m in SYMBOLS)
    g=changes[changes.control=="pooled"]
    save_csv(ROOT/"MECHANISM_READBACK.csv",pd.DataFrame(rows))
    verify={"status":"PASS","favorable_adjusted_individual_contrasts":len(positive),
         "favorable_adjusted_vs_equal_allocation":int((band_controls.joint_low>0).sum()),
         "favorable_adjusted_vs_direct":int((diff[diff.control=="direct"].joint_low>0).sum()),
         "economic_positive_points_vs_cash":int(diff[diff.control=="cash"].gain.gt(0).sum()),
         "positive_pointwise_lower_bounds_vs_cash":int(diff[diff.control=="cash"].point_low.gt(0).sum()),
         "terminal_best_cell_counts":{k:len(v) for k,v in best.items()},"natural_two_sided_cells":len(both),
         "forward_longs":int(long.orders.sum()),"forward_shorts":int(short.orders.sum()),"priced_longs":int(long.priced.sum()),
         "priced_shorts":int(short.priced.sum()),"split_pooled_action_changes":int(g.action_differs.sum()),
         "direct_reversals_among_those_changes":int(g.opposite_sides.sum()),"supplement_sealed_before_all_forward_files":True}
    save(ROOT/"REVIEW_VERIFICATION.json",verify)
    print(verify)


if __name__=="__main__":main()
