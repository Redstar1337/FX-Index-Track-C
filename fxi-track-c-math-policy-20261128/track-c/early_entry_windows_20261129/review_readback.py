"""Post-review descriptive checks on already frozen payoffs, costs, and source support."""
import common as c
import numpy as np
import pandas as pd
from books import influence,intervals


def ratio_influence(dates,totals,counts):
    anchor=np.datetime64("2018-01-01","D").astype(int)
    size=(np.datetime64(c.old.LAST,"D").astype(int)-anchor)//28+1
    block=(np.asarray(dates)-anchor)//28
    count=np.bincount(block,weights=counts,minlength=size)
    n=count.sum();average=float(np.sum(totals)/n)
    summed=np.bincount(block,weights=totals,minlength=size)
    b=int((count>0).sum());assert b>1
    return average,(summed-average*count)/n*np.sqrt(b/(b-1))


def main():
    c.verify("FORWARD_LOCK.json")
    costs=[];partitions=[];rr=[];vec=[];delays=[]
    for m in c.MARKETS:
        days=c.roster(m,"forward").set_index("date_id")
        wait=pd.read_parquet(c.ROOT/f"DELAY_forward_{m}.parquet")
        for phase in ("gate","forward"):
            old=pd.read_csv(c.ROOT/f"DELAY_SUMMARY_{phase}_{m}.csv").drop(columns="overlap_shadow_starts")
            ov=pd.read_csv(c.ROOT/f"EXPOSURE_OVERLAP_{phase}.csv")
            delays.append(old.merge(ov,on=["market","frame","phase"],validate="one_to_one"))
        for fr in c.FRAMES:
            eco=pd.read_csv(c.ROOT/f"ECON_forward_{m}_{fr}.csv")
            for p in eco.query("accounting=='one_position' and policy=='full' and side=='both'").itertuples():
                fee=p.normal_fees;spread=p.spread_slippage
                for factor in (1.,1.5,2.):
                    costs.append(dict(market=m,frame=fr,period=p.period,scenario="scale_both_frictions",friction_multiple=factor,
                        eligible=p.sessions,known_net_bps_per_day=(p.gross_mid-factor*(fee+spread))/p.sessions,
                        priced=p.priced,unresolved=p.unresolved,normal_fee_total=fee,normal_spread_total=spread,
                        break_even_multiple=p.gross_mid/(fee+spread) if fee+spread>0 else np.nan))
                costs.append(dict(market=m,frame=fr,period=p.period,scenario="registered_extra_execution_pad",friction_multiple=np.nan,
                    eligible=p.sessions,known_net_bps_per_day=p.stress_total/p.sessions,priced=p.priced,unresolved=p.unresolved,
                    normal_fee_total=fee,normal_spread_total=spread,break_even_multiple=np.nan))
            b=pd.read_parquet(c.ROOT/f"DAILY_forward_{m}_{fr}.parquet")
            main_book=b[b.policy=="full"].set_index("date_id").sort_index()
            value=b[b.policy=="value_only"].set_index("date_id").sort_index()
            d=wait[wait.frame==fr]
            cooked=(d.groupby("date_id").delayed_net.sum()-d.groupby("date_id").immediate_net.sum()).reindex(days.index,fill_value=0)
            paired=d[(d.immediate_status==1)&(d.delayed_status==1)].copy()
            paired["delta"]=paired.delayed_net-paired.immediate_net
            sums=paired.groupby("date_id").delta.agg(["sum","count"]).reindex(days.index,fill_value=0)
            for key,series in (("delayed_minus_immediate_known_per_session",cooked),("full_minus_value_only_known_per_session",main_book.known-value.known)):
                mu,ii,_=influence(series.index,series.to_numpy(),"2018-01-01",c.old.LAST)
                rr.append(dict(market=m,frame=fr,measure=key,eligible_days=len(days),paired_priced_count=len(paired),gain=mu));vec.append(ii)
            mu,ii=ratio_influence(days.index,sums["sum"].to_numpy(),sums["count"].to_numpy())
            rr.append(dict(market=m,frame=fr,measure="delayed_minus_immediate_per_both_priced_trade",eligible_days=len(days),paired_priced_count=len(paired),gain=mu));vec.append(ii)
            y=pd.read_parquet(c.ROOT/f"FORWARD_{m}_{fr}.parquet",columns=["date_id","status","lo20","hi20","lo25","hi25","lo30","hi30"])
            for tag in (20,25,30):
                g=y.groupby("date_id")
                known=g[f"lo{tag}"].max().reindex(days.index).eq(1)
                maybe=g[f"hi{tag}"].max().reindex(days.index).eq(1)
                missing=g[f"hi{tag}"].count().reindex(days.index).lt(g.size().reindex(days.index))
                group=np.select([days.adr.isna(),known,maybe,missing],
                     ["unscaled","certified","possible_uncertified","native_data_gap_only"],"all_sided_clocks_ruled_out")
                for label in ("unscaled","certified","possible_uncertified","native_data_gap_only","all_sided_clocks_ruled_out"):
                    mask=(group==label);h=main_book.loc[days.index[mask]]
                    partitions.append(dict(market=m,frame=fr,tag=tag,group=label,days=len(h),active_days=int((h.orders>0).sum()),
                        known_bps_total=h.known.sum(),days_with_unknown_trade=int((h.unknown>0).sum())))
                assert sum(v["days"] for v in partitions if (v["market"],v["frame"],v["tag"])==(m,fr,tag))==len(days)
    t,_=intervals(rr,vec)
    c.save_csv(c.ROOT/"REVIEW_MATCHED_INTERVALS.csv",t)
    c.save_csv(c.ROOT/"FRICTION_READBACK.csv",pd.DataFrame(costs))
    c.save_csv(c.ROOT/"EXHAUSTIVE_DAY_SUPPORT.csv",pd.DataFrame(partitions))
    c.save_csv(c.ROOT/"DELAY_RECONCILED.csv",pd.concat(delays,ignore_index=True))


if __name__=="__main__":main()
