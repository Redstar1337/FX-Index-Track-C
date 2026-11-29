"""Locate missed clean days on a common set of certified hindsight dates."""
import numpy as np
import pandas as pd
import leg_sources as s
from leg_attribution import match


def main():
    out=[]
    allmatches=pd.read_parquet(s.ROOT/"PHYSICAL_MATCHES.parquet")
    for m in s.MARKETS:
        atlas=pd.read_parquet(s.ROOT/f"FORWARD_ATLAS_{m}.parquet")
        for fr in s.FRAMES:
            yy=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet")
            book=pd.read_parquet(s.ROOT/f"BOOK_{m}_{fr}_structure.parquet")
            for dom,key in ([("primary","adr"),("bid_only","bid_only")] if m=="GBPUSD" else [("primary","adr")]):
                aa=atlas[atlas.frame.eq(fr)&atlas.ruler.eq(dom)&atlas.scale.notna()]
                broad=set(aa.loc[aa.clean_def025.gt(0),"date_id"])
                y=yy[yy[key].notna()];b=book[book[key].notna()].copy()
                poss_route=set(y.loc[y.status.isin([1,2])&y.clean_lo_025.eq(1),"date_id"])
                clean=b.status.isin([1,2])&b.clean_lo_025.eq(1)
                prescribed=set(b.loc[clean,"date_id"])
                actually=set(b.loc[clean&b.selected,"date_id"])
                positive=set(b.loc[clean&b.selected&b.value.gt(0),"date_id"])
                if dom=="primary":
                    matches=allmatches[allmatches.market.eq(m)&allmatches.frame.eq(fr)&allmatches.clean_paid]
                    same=set(matches.date_id)
                else:
                    np.testing.assert_allclose(b.adr.fillna(b.bid_only),b.bid_only)
                    waves=pd.read_parquet(s.ROOT/f"FORWARD_LEGS_{m}.parquet")
                    waves=waves[waves.ruler.eq(dom)&waves.confirmed.eq(1)&waves.size_px.ge(.25*waves.scale)]
                    roster={key:g.sort_values("start_i")[["start_i","end_i","side"]].to_numpy() for key,g in waves.groupby(["date_id","side"])}
                    b["adr"]=b.bid_only
                    matches=match(b,roster,"025","adr",True)
                    same={k[0] for k,w in matches.items() if w["clean_paid"]}
                assert same<=positive<=actually<=prescribed<=poss_route
                a=broad&poss_route;n=a&prescribed;t=n&actually;v=t&positive;z=v&same
                out.append(dict(market=m,frame=fr,ruler=dom,broad_days=len(broad),any_route_on_broad=len(a),
                    model_selected_shadow_on_broad=len(n),one_position_clean_on_broad=len(t),
                    positive_exit_on_broad=len(v),same_leg_positive_on_broad=len(z),
                    no_registered_clean_route=len(broad-a),model_did_not_select_clean=len(a-n),
                    blocked_by_prior_exposure=len(n-t),no_positive_eventual_exit=len(t-v),
                    outside_matched_physical_leg=len(v-z),other_clean_route_days=len(poss_route-broad)))
    s.save_csv(s.ROOT/"MISSED_DAY_ATTRIBUTION.csv",pd.DataFrame(out))


if __name__=="__main__":main()
