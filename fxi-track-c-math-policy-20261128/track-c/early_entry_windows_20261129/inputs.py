"""Freeze inherited dependencies, reconstruct lost source dates and score their repair leverage."""
from collections import Counter
import sys
import common as c
import numpy as np
import pandas as pd


def register():
    assert c.digest(c.OLD/"DELIVERY.json")==c.OLD_DIGEST
    source=c.old.load(c.bound("SOURCES.json"))
    for path,sha in source.items(): assert c.digest(path)==sha,path
    files=["DESIGN.md","common.py","inputs.py","bar_data.py"]
    deps=["leg_sources.py","leg_paths.py","leg_watch.py","leg_models.py","ledger.py","SOURCES.json"]
    for m in c.old.MARKETS:deps.append(f"SESSIONS_{m}.parquet")
    for m in c.MARKETS:
        for fr in c.FRAMES:
            deps += [f"PARENTS_{m}_{fr}.parquet",f"CALL_{m}_{fr}.parquet"]
        deps += [f"PRIOR_LEGS_{m}.parquet",f"PRIOR_ATLAS_{m}.parquet"]
    c.seal("INPUTS.json",files,previous_delivery=c.OLD_DIGEST,external_files=source,
           inherited={name:c.digest(c.bound(name)) for name in deps},new_forward_payoffs=0)


def gaps():
    c.verify("INPUTS.json")
    targets=[]; blockers=[]; reasons=[]
    for m in ("GBPUSD","USA500"):
        p=c.old.source_files(m)
        ref=pd.read_parquet(c.bound(f"SESSIONS_{m}.parquet")).set_index("session")
        if m=="GBPUSD":
            src=pd.read_parquet(p[2]).set_index("session")
            side=pd.read_parquet(p[3]).set_index("session")
            counted=src.calendar_status.ne("documented_closed")
            value=src.reconciled_range
        else:
            src=pd.read_parquet(p[0]).set_index("session")
            counted=src.state.eq("scheduled");value=src.cash_range_h1_m1_qualified
        dates=src.index[counted & (src.index<=c.old.LAST)].tolist()
        for i,date in enumerate(dates):
            if date not in ref.index or not ref.at[date,"admitted"]:continue
            prior=dates[max(0,i-14):i]
            missing=[d for d in prior if not np.isfinite(value.loc[d])]
            prefix=14-len(prior)
            available=not missing and not prefix
            assert available==np.isfinite(ref.at[date,"adr"]),(m,date)
            if available:np.testing.assert_allclose(np.mean(value.loc[prior]),ref.at[date,"adr"],atol=1e-12)
            yr=int(date[:4])
            targets.append(dict(market=m,date=date,year=yr,eligible=True,primary_available=available,
                missing_prior=len(missing),before_archive=prefix,bid_only_available=np.isfinite(ref.at[date,"bid_only"])))
            for d in missing:
                if m=="GBPUSD":
                    row=src.loc[d];b=side.loc[d]
                    if row.calendar_status=="exception_unverified":why="calendar_exception_unverified"
                    elif b.bid_h1_supported and not b.ask_h1_supported:why="bid_hour_available_ask_hour_unsupported"
                    elif not b.bid_h1_supported and not b.ask_h1_supported:why="neither_hour_side_supported"
                    else:why="paired_extrema_or_minute_coverage_unqualified"
                    gap=float(row.missing_minutes)
                else:
                    row=src.loc[d];why=row.range_state;gap=float(row.m1_missing_slots)
                blockers.append(dict(market=m,target=date,year=yr,prior_source_date=d,source_reason=why,
                    source_missing_minutes=gap,missing_count=len(missing),single_date_would_restore=(len(missing)==1 and not prefix)))
    t=pd.DataFrame(targets);b=pd.DataFrame(blockers)
    c.save_csv(c.ROOT/"ADR_COVERAGE.csv",t.groupby(["market","year"]).agg(eligible=("date","size"),
        primary_adr=("primary_available","sum"),bid_only=("bid_only_available","sum"),
        initial_history_short=("before_archive",lambda x:(x>0).sum()),
        one_predecessor_gap=("missing_prior",lambda x:(x==1).sum())).reset_index())
    c.save_frame(c.ROOT/"ADR_TARGET_DATES.parquet",t);c.save_frame(c.ROOT/"ADR_BLOCKERS.parquet",b)
    rank=b.groupby(["market","year","prior_source_date","source_reason"]).agg(affected_target_sessions=("target","size"),
        restored_by_one_verified_date=("single_date_would_restore","sum"),missing_minutes=("source_missing_minutes","first")).reset_index()
    c.save_csv(c.ROOT/"ADR_REPAIR_RANK.csv",rank.sort_values(["market","year","restored_by_one_verified_date","affected_target_sessions","prior_source_date"],
               ascending=[True,True,False,False,True]))
    c.save_csv(c.ROOT/"ADR_GAP_REASONS.csv",b.groupby(["market","year","source_reason"]).agg(links=("target","size"),
        distinct_target_dates=("target","nunique"),distinct_source_dates=("prior_source_date","nunique"),
        single_day_restorations=("single_date_would_restore","sum")).reset_index())
    print(t.groupby(["market","year"]).primary_available.sum().to_dict(),flush=True)


if __name__=="__main__":
    (register if sys.argv[1]=="register" else gaps)()
