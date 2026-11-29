"""Unambiguous physical-leg census and independent timing of GBP Bid-only sensitivity."""
import numpy as np
import pandas as pd
import leg_sources as s
from leg_attribution import match
from leg_paths import excursion,clean_path


def main():
    census=[]
    for m in s.MARKETS:
        days=pd.read_parquet(s.ROOT/f"SESSIONS_{m}.parquet")
        days=days[days.admitted&days.year.ge(2018)]
        w=pd.read_parquet(s.ROOT/f"FORWARD_LEGS_{m}.parquet")
        for dom,col in ([("primary","adr"),("bid_only","bid_only")] if m=="GBPUSD" else [("primary","adr")]):
            a=w[w.ruler==dom]
            for yr,d in days.groupby("year"):
                for tag in (.1,.2,.25,.3,.5):
                    ww=a[(a.year==yr)&a.size_px.ge(tag*a.scale)]
                    for sign in (0,1,-1):
                        z=ww[ww.side.eq(sign)] if sign else ww
                        proven=z[z.confirmed.eq(1)]
                        census.append(dict(market=m,domain=dom,year=yr,side=sign,threshold=tag,eligible_sessions=len(d),
                            scale_known=int(d[col].notna().sum()),confirmed_legs=len(proven),confirmed_leg_days=proven.date_id.nunique(),
                            partial_legs=int(z.confirmed.eq(0).sum()),any_segment_days=z.date_id.nunique()))
    s.save_csv(s.ROOT/"PHYSICAL_CENSUS.csv",pd.DataFrame(census))
    m="GBPUSD";tape=s.Tape(m);calendar=s.schedule(m).set_index("date_id")
    waves=pd.read_parquet(s.ROOT/"FORWARD_LEGS_GBPUSD.parquet")
    waves=waves[waves.ruler.eq("bid_only")&waves.confirmed.eq(1)&waves.size_px.ge(.25*waves.scale)]
    roster={key:q.sort_values("start_i")[["start_i","end_i","side"]].to_numpy() for key,q in waves.groupby(["date_id","side"])}
    rows=[];sets={}
    for fr in s.FRAMES:
        b=pd.read_parquet(s.ROOT/f"BOOK_GBPUSD_{fr}_structure.parquet")
        b=b[b.selected&b.status.isin([1,2])&b.bid_only.notna()].reset_index(drop=True).copy()
        # Independently time every selected sensitivity fill, including the dates with another primary ruler.
        for day,gr in b.groupby("date_id"):
            d=calendar.loc[day];raw,ex=s.market_day(tape,int(d.open_minute),int(d.close_minute))
            for j,row in gr.iterrows():
                side=int(row.side);x=ex[0 if side==1 else 1];en=int(row.entry_i);stop=side*row.stop_px
                levels=np.array([.25*row.bid_only])
                _,_,_,_,_,_,hit,_,_,_=excursion(x,en,stop,len(x)-1,levels)
                cl=clean_path(x,en,stop,len(x)-1,levels)[0]
                b.loc[j,["first_025","clean_lo_025","clean_first_025"]]=[hit[0],cl[0],cl[2]]
        b["adr"]=b.bid_only
        found=match(b,roster,"025","adr",True);sets[fr]=found
        for k in ("entered","touched","clean_touch","paid_capture","clean_paid","within_leg_net"):
            ids=[i for i,v in found.items() if v[k]]
            rows.append(dict(market=m,domain="bid_only",frame=str(fr),measure=k,unique_legs=len(ids),dates=len({i[0] for i in ids}),
                priced_or_open_selected_fills=len(b)))
    for k in ("entered","touched","clean_touch","paid_capture","clean_paid","within_leg_net"):
        union={i for fr in s.FRAMES for i,v in sets[fr].items() if v[k]}
        rows.append(dict(market=m,domain="bid_only",frame="union",measure=k,unique_legs=len(union),dates=len({i[0] for i in union}),
            priced_or_open_selected_fills=np.nan))
    s.save_csv(s.ROOT/"GBP_BID_ONLY_MATCHES.csv",pd.DataFrame(rows))
    print("Physical census and secondary GBP ruler reconciled.")


if __name__=="__main__":main()
