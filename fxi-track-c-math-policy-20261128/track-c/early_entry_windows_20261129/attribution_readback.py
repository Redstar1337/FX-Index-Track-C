"""Descriptive readback of the frozen calls. No refitting, thresholds or new entry rule."""
import common as c
import numpy as np
import pandas as pd
from books import original
from clock_alignment import physical,attach


def main():
    c.verify("FORWARD_LOCK.json")
    ranks=[];overlap=[];concentration=[]
    for m in c.MARKETS:
        legs=physical(m,"forward");days=c.roster(m,"forward")
        for fr in c.FRAMES:
            f=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet").query("year>=2018 and seen and adr==adr")
            y=pd.read_parquet(c.ROOT/f"FORWARD_{m}_{fr}.parquet",columns=c.KEY+["lo25","hi25"])
            y=y.pivot(index=["date_id","t"],columns="side",values=["lo25","hi25"]).reindex(pd.MultiIndex.from_frame(f[["date_id","t"]]))
            yl=y["lo25"][1].to_numpy();ys=y["lo25"][-1].to_numpy()
            ok=(yl==y["hi25"][1].to_numpy())&(ys==y["hi25"][-1].to_numpy())
            disc=ok&(yl!=ys)
            for name,lc,sc in (("full","full_p_long","full_p_short"),("price","price_p_long","price_p_short"),
                               ("wider_original_protection","risk_long","risk_short")):
                pl=f[lc].to_numpy();ps=f[sc].to_numpy();d=pl-ps
                correct=np.sign(d[disc])*(yl[disc]-ys[disc])
                mean=(pl+ps)/2
                gain=((mean-yl)**2+(mean-ys)**2-(pl-yl)**2-(ps-ys)**2)/2
                ranks.append(dict(market=m,frame=fr,method=name,scorable_clocks=len(f),both_labels_resolved=int(ok.sum()),
                    discordant_clocks=int(disc.sum()),discordant_days=int(f.loc[disc,"date_id"].nunique()),
                    correct=int((correct>0).sum()),wrong=int((correct<0).sum()),ties=int((correct==0).sum()),
                    tie_half_accuracy=np.mean((correct+1)/2),
                    paired_brier_gain_from_side_asymmetry=np.mean(gain[ok]) if name!="wider_original_protection" else np.nan))
            new=pd.read_parquet(c.ROOT/f"ORDERS_forward_{m}_{fr}.parquet")
            old=original(m,fr,days,"forward")
            chosen={}
            for name,book in (("new",new),("original",old)):
                g=book[book.selected&book.lo25.eq(1)&book.net.gt(0)]
                matched=attach(g,legs,25)
                matched=matched[matched.start_i>=0]
                chosen[name]=set(map(tuple,matched[["date_id","side","start_i","end_i"]].to_numpy()))
            a=chosen["new"];b=chosen["original"]
            for unit,xa,xb in (("physical_leg",a,b),("session",{k[0] for k in a},{k[0] for k in b})):
                overlap.append(dict(market=m,frame=fr,unit=unit,new=len(xa),original=len(xb),shared=len(xa&xb),
                    new_only=len(xa-xb),original_only=len(xb-xa),union=len(xa|xb)))
            daily=pd.read_parquet(c.ROOT/f"DAILY_forward_{m}_{fr}.parquet").query("policy=='full'")
            for year in range(2018,2022):
                rest=daily[daily.year!=year]
                concentration.append(dict(market=m,frame=fr,omitted_year=year,remaining_days=len(rest),
                    known_net_per_remaining_day=rest.known.mean(),unresolved_instructions=rest.unknown.sum()))
    for name,rows in (("SIDE_RANK_DESCRIPTIVE",ranks),("ORIGINAL_SHARED_CAPTURES",overlap),("LEAVE_YEAR_OUT_READBACK",concentration)):
        c.save_csv(c.ROOT/(name+".csv"),pd.DataFrame(rows))


if __name__=="__main__":main()
