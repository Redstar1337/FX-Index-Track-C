"""Registered first GBPUSD 15m forecast alongside the eight-cell directional comparison."""

from io import BytesIO
from asym_data import ROOT,Tape,load,put,MIN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter


def main():
    ex=load(ROOT/"EXAMPLES.json")["GBPUSD_15"]
    t=ex["decision_ms"];m0=ex["mid"];tape=Tape("GBPUSD")
    lag=np.arange(-10,16)
    idx=tape.index.get_indexer(t+(lag-1)*MIN)
    valid=(idx>=0)&tape.valid[np.maximum(idx,0)]
    mid=np.where(valid,(tape.x["ask_close"][np.maximum(idx,0)]+tape.x["bid_close"][np.maximum(idx,0)])/2,np.nan)
    assert abs(mid[lag==0][0]-m0)<1e-12
    ink="#192e43";teal="#087c72";orange="#a9542b";gray="#647889"
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={"width_ratios":[1.38,1]})
    fig.subplots_adjust(left=.085,right=.97,bottom=.25,top=.77,wspace=.48)
    fig.text(.085,.945,"Does splitting a price band help predict direction?",fontsize=16,weight="bold",color=ink)
    fig.text(.085,.885,"15-minute horizon  ·  Four markets, 5m and 15m inputs  ·  2018–21 forward development",fontsize=10,color=gray)
    for axis in (ax,ax2):
        axis.set_axisbelow(True);axis.grid(axis="y",linewidth=.65,color="#e0e6ea")
        axis.spines[["top","right"]].set_visible(False);axis.spines[["bottom","left"]].set_color("#aab8c0")
        axis.tick_params(colors=ink,labelsize=8)
    lo=m0*np.exp(-ex["lower_bps"]/1e4);hi=m0*np.exp(ex["upper_bps"]/1e4)
    sl=m0*np.exp(-ex["symmetric_bps"]/1e4);su=m0*np.exp(ex["symmetric_bps"]/1e4)
    ax.fill_between([0,15],[lo,lo],[hi,hi],color=teal,alpha=.14,label="Split band")
    ax.hlines([sl,su],0,15,color=orange,linestyle="--",linewidth=1.2,label="Symmetric limits")
    ax.plot(lag[:11],mid[:11],color=ink,lw=2,label="Known midpoint")
    ax.plot(lag[10:],mid[10:],color=teal,lw=1.6,marker=".",ms=4.2,label="Observed later")
    ax.axvline(0,lw=.9,ls=":",color=ink);ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_title("GBPUSD 15m  ·  3 Jan 2018, 11:00 UTC",loc="left",fontsize=10.5,color=ink)
    ax.set_xlabel("Minutes from decision",fontsize=9);ax.set_ylabel("GBPUSD midpoint",fontsize=9)
    ax.legend(frameon=False,fontsize=8,ncol=2,loc="upper left",bbox_to_anchor=(-.02,-.24))
    d=pd.read_csv(ROOT/"CONTRASTS.csv")
    d=d[d.claim.eq("terminal_log")&d.control.eq("pooled")].set_index(["market","frame"])
    keys=[(m,f) for m in ("EURUSD","GBPUSD","USA500","USTech") for f in (5,15)]
    d=d.loc[keys];v=d.gain.to_numpy();lo=d.joint_low.to_numpy();hi=d.joint_high.to_numpy();y=np.arange(len(d))
    ax2.axvline(0,color=ink,ls=":",lw=1)
    ax2.errorbar(1000*v,y,xerr=np.stack([1000*(v-lo),1000*(hi-v)]),fmt="o",color=teal,ecolor="#8397a4",capsize=2.8,lw=1.4,ms=4)
    ax2.set_yticks(y,[f"{m} {f}m" for m,f in keys]);ax2.invert_yaxis()
    ax2.set_xlabel("Log-loss reduction × 1,000",fontsize=9)
    ax2.set_title("Terminal direction  ·  Split vs pooled",loc="left",fontsize=10.5,color=ink)
    ax2.text(0,-.28,"Intervals adjust for all registered directional comparisons.\nPositive values favor the split model.",transform=ax2.transAxes,fontsize=8,color=gray,va="top")
    image=BytesIO();fig.savefig(image,format="png",dpi=160,bbox_inches="tight",pad_inches=.13,facecolor="white")
    plt.close(fig);put(ROOT/"ASYMMETRIC_FORECAST.png",image.getvalue())


if __name__=="__main__":main()
