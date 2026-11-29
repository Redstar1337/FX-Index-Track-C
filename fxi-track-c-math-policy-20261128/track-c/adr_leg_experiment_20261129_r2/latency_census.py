"""Independent all-bar latency audit, restoring every cancelled side-clock to the census."""
import sys
import numpy as np
import pandas as pd
import leg_sources as s


def by_frame(b,ex,fr,inc):
    n=len(b)
    k=np.arange(n)
    end=(k+1)*fr
    can=end+1<ex.shape[1]-1
    k=k[can];end=end[can]
    ans=[]
    for side in range(2):
        x=ex[side]
        valid=np.isfinite(b[k,0])
        ss=x[:n*fr,2].reshape(n,fr).min(axis=1)[k]-inc
        seen=np.isfinite(x[end,0]);entry=np.isfinite(x[end+1,0])
        possible=valid & seen & (x[end,2]<=ss)
        definite=possible & (x[end,3]<=ss)
        # Cancellation precedence is the same as route() when more than one reason applies.
        opened=valid&~possible&entry&(x[end+1,0]<=ss)
        uncertain=valid&~possible&~opened&~(seen&entry)
        fill=valid & ~possible & ~opened & ~uncertain
        assert np.all(valid==(possible|opened|uncertain|fill))
        ans.append(dict(side=1 if side==0 else -1,scheduled=len(k),observed=int(valid.sum()),raw_missing_bar=int((~valid).sum()),
            definite_latency_cancel=int(definite.sum()),possible_only_latency_cancel=int((possible&~definite).sum()),
            opening_cancel=int(opened.sum()),unknown_delay_or_entry=int(uncertain.sum()),clear_fill=int(fill.sum())))
    return ans


def run(period):
    if period=="FORWARD":s.verify("FORWARD_LOCK.json")
    totals=[]
    for m in s.MARKETS:
        tape=s.Tape(m);grid=s.schedule(m)
        grid=grid[grid.admitted&(grid.year.ge(2018) if period=="FORWARD" else grid.year.lt(2018))]
        existing=pd.read_parquet(s.ROOT/f"{period}_ATLAS_{m}.parquet")
        existing=existing[existing.ruler.eq("primary")].set_index(["date_id","frame","side"])
        for row in grid.itertuples(index=False):
            a,ex=s.market_day(tape,row.open_minute,row.close_minute)
            for fr in s.FRAMES:
                for rec in by_frame(s.native(a,fr),ex,fr,s.numbers(m)[0]):
                    old=existing.loc[row.date_id,fr,rec["side"]]
                    assert (int(old.eligible),int(old.observed),int(old.missing_entry),int(old.clear_fill))==(
                        rec["scheduled"],rec["observed"],rec["unknown_delay_or_entry"],rec["clear_fill"])
                    rec.update(market=m,frame=fr,year=row.year,date_id=row.date_id)
                    totals.append(rec)
    df=pd.DataFrame(totals)
    s.save_frame(s.ROOT/f"{period}_ALLBAR_LATENCY.parquet",df)
    agg=df.groupby(["market","frame","year"])[["scheduled","observed","raw_missing_bar","definite_latency_cancel","possible_only_latency_cancel",
        "opening_cancel","unknown_delay_or_entry","clear_fill"]].sum().reset_index()
    s.save_csv(s.ROOT/f"{period}_LATENCY_COUNTS.csv",agg)
    if period=="FORWARD":
        bounds=[]
        for m in s.MARKETS:
            a=pd.read_parquet(s.ROOT/f"FORWARD_ATLAS_{m}.parquet")
            for (fr,ruler),gg in a.groupby(["frame","ruler"]):
                g=gg.groupby("date_id").agg({"scale":"first","clean_def025":"sum","clean_poss025":"sum"})
                suppressed=df[df.market.eq(m)&df.frame.eq(fr)].groupby("date_id").sum(numeric_only=True).reindex(g.index)
                sup=g.scale.notna()
                policy_upper=(g.clean_poss025>0)|(suppressed.raw_missing_bar>0)|(suppressed.unknown_delay_or_entry>0)|~sup
                alternative_upper=policy_upper|suppressed.possible_only_latency_cancel.gt(0)
                bounds.append(dict(market=m,frame=fr,ruler=ruler,eligible_days=len(g),scale_known=int(sup.sum()),
                    certified_clean_days=int((sup&g.clean_def025.gt(0)).sum()),policy_outer_upper_days=int(policy_upper.sum()),
                    alternative_latency_outer_upper_days=int(alternative_upper.sum()),
                    possible_only_latency_days=int(suppressed.possible_only_latency_cancel.gt(0).sum())))
        s.save_csv(s.ROOT/"ATLAS_CENSOR_BOUNDS.csv",pd.DataFrame(bounds))
    print(period,len(df),"source latency rows",int(df.possible_only_latency_cancel.sum()))


if __name__=="__main__":run(sys.argv[1])
