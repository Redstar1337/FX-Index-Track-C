"""Independently check selected tiers and annotate the actually exercised economic actions."""

import numpy as np
import pandas as pd
from study_data import HERE,save
from panel_market import save_csv


def main():
    c=pd.read_csv(HERE/"CONTRASTS.csv")
    years=pd.read_csv(HERE/"ANNUAL.csv")
    tiers=pd.read_csv(HERE/"POTENTIAL_REGISTRY.csv")
    null=pd.read_csv(HERE/"PARITY_NULL.csv")
    act=pd.read_csv(HERE/"ECONOMIC_ACTION_AUDIT.csv")
    score=pd.read_csv(HERE/"SCORECARD.csv")
    annual_wins=years.assign(win=years.gain.gt(0)).groupby("id").win.sum()
    assert np.array_equal(annual_wins.loc[c.id].to_numpy(),c.positive_years)
    result=[]
    for r in tiers.itertuples():
        tests=c[(c.market==r.market)&c.frame.eq(r.frame)&c.claim.eq(r.claim)]
        primary=tests[tests.control==r.principal_control].iloc[0]
        enough=tests.positive_years.min()>=3
        if r.metric=="net":enough &= not tests.unknown.any()
        if "parity" in r.claim:
            step=15 if r.metric=="path15" else 5
            n=null[(null.market==r.market)&null.frame.eq(r.frame)&null.step.eq(step)].iloc[0]
            enough &= n.actual_gain>n.null95
        selected="not_selected"
        if enough and tests.adjusted_low.min()>1e-12:selected="strong_complete_window"
        elif enough and tests.gain.min()>1e-12 and primary.point_low>1e-12:selected="watch"
        if selected!="not_selected" and "baseline" in r.claim:selected="benchmark_"+selected
        assert selected==r.tier
        duplicate=(r.market,r.frame,r.claim)==("EURUSD",5,"portable_har_baseline")
        q=r._asdict();q.pop("Index",None)
        q["duplicate_of"]="EURUSD_5_local_har_baseline" if duplicate else ""
        q["economic_scope"]="forecast metric"
        q["reviewed_disposition"]=selected
        if r.metric=="net":
            row=act[(act.market==r.market)&act.frame.eq(r.frame)&act.model.eq(primary.arm)].iloc[0]
            ref=score[(score.market==r.market)&score.frame.eq(r.frame)&score.model.eq(primary.arm)].iloc[0]
            assert row.issued_long==ref.long_orders==0 and row.issued_short==ref.short_orders
            q.update(economic_scope="observed short/flat only; two-sided value unresolved",
                     reviewed_disposition="no short/flat lead; long leg untested",
                     issued_longs=int(row.issued_long),issued_shorts=int(row.issued_short),
                     unpriced_orders=int(ref.unresolved),maximum_long_margin_bps=row.maximum_long_margin_bps)
        elif selected=="watch" and not r.transfer:q["reviewed_disposition"]="source-series watch only"
        elif r.claim=="local_har_band_baseline":q["reviewed_disposition"]="retain locally fitted chart-width benchmark"
        result.append(q)
    with np.load(HERE/"PRED_EURUSD_5.npz") as p:
        assert np.array_equal(p["L.v.base"],p["S.v.base"])
    source=act[act.model.str.startswith("S.")]
    local=act[act.model.str.startswith("L.")]
    assert len(source)==19*8 and source.issued_long.sum()==0 and local.issued_long.sum()>0
    save_csv(HERE/"REVIEWED_POTENTIAL.csv",pd.DataFrame(result))
    strong=tiers[tiers.tier.eq("benchmark_strong_complete_window")]
    book={"status":"PASS","registered_tiers_reconstructed":len(tiers),"short_flat_candidate_cell_tests":32,
          "transferred_policy_arm_cells":len(source),"source_long_orders":int(source.issued_long.sum()),
          "local_control_long_orders":int(local.issued_long.sum()),"best_observed_source_long_margin_bps":float(source.maximum_long_margin_bps.max()),
          "strong_benchmark_rows":len(strong),"distinct_strong_benchmark_results":len(strong)-1,
          "strong_benchmark_rows_without_positive_worst_case_gain":int((~strong.missing_outcome_bound_positive_all).sum()),
          "all_local_band_worst_case_gains_positive":bool(strong[strong.claim.eq("local_har_band_baseline")].missing_outcome_bound_positive_all.all())}
    save(HERE/"REVIEW_CLOSEOUT_CHECK.json",book)
    print(book)


if __name__=="__main__":main()
