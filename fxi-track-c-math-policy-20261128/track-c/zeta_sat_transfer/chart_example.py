"""Draw the illustration whose market and selection rule were frozen before settlement."""

from io import BytesIO
from study_data import HERE, MIN, Tape, load, put
from experiment import actuals
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd


def main():
    example=load(HERE/"FORECAST_EXAMPLES.json")["GBPUSD_15"]
    t=example["decision_ms"]
    tape=Tape("GBPUSD")
    minutes=np.arange(-10,16)
    idx=tape.index.get_indexer(t+(minutes-1)*MIN)
    assert (idx>=0).all() and tape.valid[idx].all()
    mid=(tape.x["ask_close"][idx]+tape.x["bid_close"][idx])/2
    assert abs(mid[10]-example["last_mid"])<1e-12
    with np.load(HERE/"PRED_GBPUSD_15.npz") as z:
        i=np.flatnonzero(z["t"]==t).item()
        local_width=z["L.v.base"][i,1:]*z["b"][i]
        source_width=z["S.v.scale"][i,1:]*z["b"][i]
        waiting=z["S.w.zeta"][i,:16];flex=z["L.w.flex"][i,:16]
    actual=actuals("GBPUSD","forward").set_index("decision_ms").loc[t]
    when=pd.Timestamp(t,unit="ms",tz="UTC")
    ink="#172b40"; blue="#22659c"; copper="#a14c28";teal="#007b70"
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(11.3,4.45),gridspec_kw={"width_ratios":[1.55,1]})
    fig.subplots_adjust(left=.085,right=.98,bottom=.23,top=.78,wspace=.29)
    for a in (ax,ax2):
        a.set_axisbelow(True);a.grid(axis="y",color="#dbe1e5",linewidth=.65)
        a.spines[["top","right"]].set_visible(False);a.spines[["left","bottom"]].set_color("#aab6bf")
        a.tick_params(labelsize=8,colors=ink)
    fig.text(.085,.94,"GBPUSD  |  First 15-minute transfer forecast",fontsize=15,weight="bold",color=ink)
    fig.text(.085,.875,when.strftime("%d %B %Y at %H:%M UTC")+"   ·   Forecasts fixed at minute 0",fontsize=10,color="#536778")
    ax.axvline(0,color=ink,lw=.8,ls="--")
    ax.plot(minutes[:11],mid[:11],color=ink,lw=1.9,label="Known midpoint")
    ax.plot(minutes[10:],mid[10:],color="#677b89",marker="o",ms=2.1,lw=1.4,label="Later midpoint")
    for width,shift,color,label in ((local_width,-.32,teal,"Local range band"),(source_width,.32,copper,"Transferred scale band")):
        lo=mid[10]*np.exp(-width/1e4);hi=mid[10]*np.exp(width/1e4)
        xs=np.array([5,10,15])+shift
        ax.vlines(xs,lo,hi,color=color,lw=1.6,label=label)
        ax.hlines(lo,xs-.3,xs+.3,color=color,lw=1.3);ax.hlines(hi,xs-.3,xs+.3,color=color,lw=1.3)
    ax.set_title("Midpoint and nominal 80% path bands",fontsize=10.5,loc="left",color=ink)
    ax.set_xlabel("Minutes from decision",fontsize=9);ax.set_ylabel("GBPUSD midpoint",fontsize=9)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.legend(frameon=False,fontsize=7,ncol=2,loc="upper left",bbox_to_anchor=(-.02,-.24),handlelength=1.5)
    xx=np.arange(1,16)
    ax2.plot(xx,np.cumsum(waiting[:15]),color=copper,lw=2,label="Zeta waiting time")
    ax2.plot(xx,np.cumsum(flex[:15]),color=blue,lw=2,label="Local flexible hazard")
    if actual.k>0:
        ax2.axvline(actual.k,color=ink,ls="--",lw=1.2,label=f"Observed first crossing ({int(actual.k)} min)")
    ax2.set_ylim(0,1);ax2.set_xlim(.8,15.2);ax2.set_xticks([1,5,10,15]);ax2.set_yticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"])
    ax2.set_xlabel("Minutes from decision",fontsize=9);ax2.set_ylabel("Probability",fontsize=9)
    ax2.set_title("First close outside the fixed price band",fontsize=10.5,loc="left",color=ink)
    ax2.legend(frameon=False,fontsize=7,loc="upper left",bbox_to_anchor=(-.03,-.23),handlelength=1.8)
    png=BytesIO();fig.savefig(png,format="png",dpi=165,facecolor="white");plt.close(fig)
    put(HERE/"GBPUSD_FORECAST.png",png.getvalue())
    print("Saved first registered chart example",when)


if __name__=="__main__":main()
