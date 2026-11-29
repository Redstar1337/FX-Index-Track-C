"""Magnitude of possible missing-operand effects, computed before the endpoint join."""
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from records import ROOT,source,verify,seal


def run():
    verify("NOTIFICATION_LOCK.json")
    f=pd.read_parquet(ROOT/"DECISIONS.parquet").set_index("t")
    links=pd.read_parquet(ROOT/"MATCHES.parquet")
    parent=pd.read_csv(source("ALERTS.csv"))
    published=parent[(parent.period=="all")&(parent.method=="additive")].iloc[0]
    assert int(published.unknown)==13 and int(published.alert_unknown)==9 and int(published.nonalert_unknown)==4
    heads=f[f.grouped]
    w=(1/heads.groupby("date").grouped.transform("size"))/heads.date.nunique()
    weights=pd.concat([w,pd.Series((links.head_t.map(w)/links.groupby("head_t").control_t.transform("size")).to_numpy(),
                        index=links.control_t)])
    assert weights.index.is_unique and abs(weights.sum()-2)<1e-12
    used=f.loc[weights.index]
    unsupported=2*weights[~used.feature_supported].sum()
    n_hi=int(published.alert_unknown)
    n_lo=int(published.nonalert_unknown)
    supported_limit=weights[used.raw&used.feature_supported].nlargest(n_hi).sum()+weights[~used.raw&used.feature_supported].nlargest(n_lo).sum()
    # Compare a hypothetical favorable event configuration against the largest possible missing-label penalty.
    ctrl=f.simple.reindex(links.control_t.to_numpy()).to_numpy()
    # Unsupported controls contribute their upper residual bound +1 in the adverse calculation.
    control_if_zero=np.where(np.isfinite(ctrl),-ctrl,1.)
    cmean=pd.Series(control_if_zero).groupby(links.head_t.to_numpy()).mean()
    theoretical=(w*((1-heads.simple)-cmean.reindex(w.index))).sum()
    seal("PREGRADING_SUPPORT.json",["NOTIFICATION_LOCK.json","pregrade.py"],known_parent_unresolved_issued=int(published.unknown),
         known_parent_unresolved_on_raw_high=n_hi,known_parent_unresolved_off_raw_high=n_lo,
         unsupported_matched_control_slots=int((~used.feature_supported).sum()),
         maximum_two_bound_span_from_unsupported=float(unsupported),
         maximum_two_bound_span_from_supported_missing=float(supported_limit),
         maximum_possible_adverse_to_favorable_mean_span=float(unsupported+supported_limit),
         hypothetical_adverse_mean_with_heads_hit_and_controls_miss_after_full_missing_penalty=float(theoretical-supported_limit),
         interpretation="Upper cap on point-estimate range and a logical feasibility calculation. Sampling uncertainty and actual timing skill are unknown.",
         secondary_analysis_settlement_reads_before_this_check=0)
    print("Maximum possible missing-operand width",float(unsupported+supported_limit))


if __name__=="__main__":
    run()
