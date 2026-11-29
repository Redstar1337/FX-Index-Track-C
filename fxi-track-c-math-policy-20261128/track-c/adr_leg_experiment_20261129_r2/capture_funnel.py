"""Reconcile ordinary selected trades with the stricter retrospective one-to-one capture definition."""
import numpy as np
import pandas as pd
import leg_sources as s


def main():
    original=pd.read_csv(s.ROOT/"SESSION_INCIDENCE.csv")
    rows=[];qualified=[]
    matches=pd.read_parquet(s.ROOT/"PHYSICAL_MATCHES.parquet")
    secondary=pd.read_csv(s.ROOT/"GBP_BID_ONLY_MATCHES.csv",dtype={"frame":str})
    for m in s.MARKETS:
        dates=s.schedule(m);dates=dates[dates.admitted&dates.year.ge(2018)]
        aa=pd.read_parquet(s.ROOT/f"FORWARD_ATLAS_{m}.parquet")
        for fr in s.FRAMES:
            book=pd.read_parquet(s.ROOT/f"BOOK_{m}_{fr}_structure.parquet")
            y=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet")
            for domain,scale in ([("primary","adr"),("bid_only","bid_only")] if m=="GBPUSD" else [("primary","adr")]):
                sup=dates[dates[scale].notna()]
                block=(sup.date_id.to_numpy()-np.datetime64("2018-01-01").astype(int))//28
                nblocks=len(np.unique(block))
                part=original[(original.market==m)&original.frame.eq(fr)&original.domain.eq(domain)].copy()
                part["distinct_supported_four_week_blocks"]=nblocks
                if nblocks<2:part[["pointwise_low","pointwise_high"]]=np.nan
                qualified.append(part)
                a=aa[aa.frame.eq(fr)&aa.ruler.eq(domain)&aa.date_id.isin(sup.date_id)]
                clean_dates=set(a.loc[a.clean_def025.gt(0),"date_id"])
                yy=y[y.date_id.isin(sup.date_id)].copy()
                trace_scale=yy.adr.fillna(yy.bid_only)
                np.testing.assert_allclose(yy[scale],trace_scale,rtol=1e-10,atol=1e-12)
                any_route=yy[yy.status.isin([1,2])&yy.clean_lo_025.eq(1)]
                b=book[book.date_id.isin(sup.date_id)]
                selected=b[b.selected];fills=selected[selected.status.isin([1,2])]
                close=fills[fills.clean_lo_025.eq(1)];paid=close[close.value.gt(0)]
                matched=(int(secondary[(secondary.frame==str(fr))&secondary.measure.eq("clean_paid")].dates.iloc[0])
                    if domain=="bid_only" else matches[matches.market.eq(m)&matches.frame.eq(fr)&matches.clean_paid].date_id.nunique())
                rows.append(dict(market=m,frame=fr,ruler=domain,scheduled=len(dates),adr_days=len(sup),
                    any_causal_bar_clean_day=len(clean_dates),break_watch_days=yy.date_id.nunique(),
                    any_registered_action_clean_day=any_route.date_id.nunique(),selected_filled_days=fills.date_id.nunique(),
                    selected_clean_fills=len(close),selected_clean_days=close.date_id.nunique(),
                    selected_clean_positive_fills=len(paid),selected_clean_positive_days=paid.date_id.nunique(),
                    same_retrospective_leg_clean_positive_days=matched))
    s.save_csv(s.ROOT/"QUALIFIED_INCIDENCE.csv",pd.concat(qualified,ignore_index=True))
    s.save_csv(s.ROOT/"CAPTURE_FUNNEL.csv",pd.DataFrame(rows))


if __name__=="__main__":main()
