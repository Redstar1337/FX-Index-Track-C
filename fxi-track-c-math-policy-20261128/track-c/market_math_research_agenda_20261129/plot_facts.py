"""Plot the earlier-sample facts against their actual support."""
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"]=str(ROOT/".plot_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    markets=("EURUSD","GBPUSD","USA500","USTech")
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.2),gridspec_kw={"width_ratios":[1.08,1]})
    fig.subplots_adjust(left=.12,right=.96,top=.77,bottom=.29,wspace=.43)
    ink="#193748";teal="#007b72";blue="#325b82";muted="#587081"
    fig.suptitle("Move size persisted across consecutive 5-minute bars",x=.045,y=.95,ha="left",fontsize=17,weight="bold",color=ink)
    a.set_title("Consecutive 5-minute log returns",loc="left",fontsize=12,pad=14,color=ink)
    b.set_title("Range above its prior 14-period mean",loc="left",fontsize=12,pad=14,color=ink)
    for i,m in enumerate(markets):
        y=3-i
        ac=pd.read_csv(ROOT/f"ACF_{m}.csv").query("frame=='5m' and period=='all'").iloc[0]
        a.plot([ac.signed_lag1,ac.absolute_lag1],[y,y],lw=3,color="#d5dfe2",zorder=1)
        a.plot(ac.signed_lag1,y,"o",color=blue,ms=7,label="Signed return" if i==0 else None)
        a.plot(ac.absolute_lag1,y,"D",color=teal,ms=6,label="Absolute return" if i==0 else None)
        a.annotate(f"{ac.signed_lag1:+.3f}",(ac.signed_lag1,y),xytext=(-5,9),textcoords="offset points",color=blue,fontsize=8)
        a.annotate(f"{ac.absolute_lag1:+.3f}",(ac.absolute_lag1,y),xytext=(-12,9),textcoords="offset points",color=teal,fontsize=8)
        rg=pd.read_csv(ROOT/f"RANGES_{m}.csv").query("period=='all'").set_index("unit")
        for unit,off,marker,col in (("day",.14,"o",blue),("week",-.14,"D",teal)):
            z=rg.loc[unit];pos=y+off
            if z.current_and_prior:
                b.plot(100*z.exceedance_rate,pos,marker,color=col,ms=6)
                b.text(100*z.exceedance_rate+1.0,pos,f"{int(z.strictly_above)}/{int(z.current_and_prior):,}",va="center",fontsize=8,color=col)
            else:b.text(2,pos,"Insufficient "+("daily" if unit=="day" else "weekly")+" coverage",fontsize=8,va="center",color=muted)
    a.axvline(0,lw=1,color=muted,ls="--");a.set_xlim(-.10,.38);a.set_xlabel("Lag-one correlation")
    b.set_xlim(0,55);b.set_xlabel("Percent of gradable periods")
    for marker,col,label in (("o",blue,"Daily"),("D",teal,"Weekly")):b.plot([],[],marker,color=col,ms=6,label=label)
    for ax in (a,b):
        ax.set_yticks([3,2,1,0],markets);ax.set_ylim(-.62,3.62)
        ax.grid(axis="x",color="#e4eaed",lw=.8);ax.set_axisbelow(True)
        ax.spines[["right","top","left"]].set_visible(False);ax.spines["bottom"].set_color("#a6b8c1")
        ax.tick_params(axis="y",length=0,pad=7);ax.legend(loc="upper left",bbox_to_anchor=(0,-.2),ncol=2,frameon=False,fontsize=9)
    fig.text(.045,.060,"2013–2017. Intraday quotes use complete bars in the same session. Counts show exceedances / periods with a qualified range and prior mean.",fontsize=8.5,color=muted)
    fig.savefig(ROOT/"MARKET_FACTS.png",dpi=160,facecolor="white")


if __name__=="__main__":main()
