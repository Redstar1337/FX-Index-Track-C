"""Count actual positive, negative, cash, and unresolved trading days on the full calendar."""
import sys
import common as c
import pandas as pd


def main(phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    prefix="FORWARD" if phase=="forward" else "PRIOR"
    results=[]
    for m in c.MARKETS:
        for fr in c.FRAMES:
            books=pd.read_parquet(c.ROOT/f"DAILY_{phase}_{m}_{fr}.parquet")
            paths=pd.read_parquet(c.ROOT/f"{prefix}_{m}_{fr}.parquet",columns=["date_id","lo25"])
            broad=set(paths.loc[paths.lo25.eq(1),"date_id"])
            for pol,g in books.groupby("policy"):
                for label,mask in (("all",g.date_id.notna()),("broad_clean_day",g.date_id.isin(broad)),
                    ("no_certified_clean_on_scaled_day",g.adr.notna()&~g.date_id.isin(broad)),("unscaled",g.adr.isna())):
                    s=g[mask];exact=s[s.unknown==0]
                    npos=int((exact.known>0).sum());nneg=int((exact.known<0).sum());nflat=int((exact.known==0).sum())
                    assert npos+nneg+nflat+int((s.unknown>0).sum())==len(s)
                    results.append(dict(market=m,frame=fr,phase=phase,policy=pol,domain=label,eligible_in_group=len(s),
                        priced_trade_days=int((s.priced>0).sum()),days_with_orders=int((s.orders>0).sum()),zero_order_days=int((s.orders==0).sum()),
                        exact_net_positive=npos,exact_net_negative=nneg,exact_net_zero=nflat,
                        zero_net_with_instructions=int(((exact.known==0)&(exact.orders>0)).sum()),unknown_days=int((s.unknown>0).sum()),
                        witnessed_positive_rate=npos/len(s) if len(s) else None,known_net_per_eligible=s.known.mean(),
                        fifth_percentile_exact_session=exact.known.quantile(.05),worst_exact=exact.known.min(),best_exact=exact.known.max()))
    c.save_csv(c.ROOT/f"DAY_RESULT_{phase}.csv",pd.DataFrame(results))


if __name__=="__main__":main(sys.argv[1])
