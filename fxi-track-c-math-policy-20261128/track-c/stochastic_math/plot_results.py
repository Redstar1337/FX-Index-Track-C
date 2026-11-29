"""Forward GBM comparisons and the neutral-probability diagnostic."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"]=str(ROOT/".plot_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np
import pandas as pd

c=pd.read_csv(ROOT/"CONTRASTS.csv")
c=c[c.idea.eq("gbm_martingale") & c.metric.eq("brier")].reset_index(drop=True)
neutral=pd.read_csv(ROOT/"NEUTRAL_BENCHMARKS.csv")
subset=neutral[neutral.market.eq("USA500")&neutral.frame.eq(5)].set_index("comparison")
fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.6),gridspec_kw={"width_ratios":[1.12,1]})
fig.subplots_adjust(left=.14,right=.95,bottom=.23,top=.78,wspace=.65)
ink="#182e40"; mute="#526779"; accent="#006b60"
fig.suptitle("An almost even forecast beat the fitted model on USA500 5m",x=.05,y=.96,
             ha="left",fontsize=18,color=ink,fontweight="bold")
a.set_title("GBM gain in direction Brier score",loc="left",fontsize=12,color=ink,pad=12)
a.axvline(0,color="#758a9b",linewidth=1,linestyle="--")
y=np.arange(len(c))[::-1]
for i,row in c.iterrows():
    color=accent if row.joint_low>0 else "#647a88"
    a.plot([row.joint_low,row.joint_high],[y[i],y[i]],color=color,lw=2)
    a.plot(row.gain,y[i],"o",color=color,markersize=7 if row.joint_low>0 else 5)
a.set_yticks(y,[f"{row.market}  {row.frame}m" for row in c.itertuples()])
a.set_xlabel("Fitted local score minus GBM score",color=ink,labelpad=8)
a.set_xlim(-.008,.020)
a.xaxis.set_major_locator(MultipleLocator(.005))
a.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
a.set_ylim(-.7,len(c)-.3)
b.set_title("USA500 5m  ·  lower error is better",loc="left",fontsize=12,color=ink,pad=12)
names=[("equal_odds_2016_ties","Even odds + prior tie rate"),("martingale_gbm","Martingale GBM"),
       ("equal_odds","Even odds"),("fitted_local","Fitted local model")]
for j,(key,label) in enumerate(names[::-1]):
    v=subset.loc[key,"brier"]
    color=accent if key=="martingale_gbm" else "#647a88"
    b.plot(v,j,"o",ms=7,color=color)
    b.text(v+.00045,j,f"{v:.5f}",va="center",color=ink,fontsize=9)
b.set_yticks(np.arange(4),[v for k,v in names[::-1]])
b.set_ylim(-.55,3.6);b.set_xlim(.516,.533)
b.xaxis.set_major_locator(MultipleLocator(.005))
b.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
b.set_xlabel("Three-outcome Brier score",color=ink,labelpad=8)
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e2e7ea",lw=.8)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#aebcc5")
    ax.tick_params(axis="y",length=0,pad=8,colors=ink,labelsize=9)
    ax.tick_params(axis="x",colors=mute,labelsize=8)
fig.text(.05,.082,"The intervals cover 576 registered comparisons simultaneously at 95%. The USA500 panel uses 3,009 observed next-bar closes.",
         fontsize=9,color=mute)
fig.text(.05,.046,"The two even-odds controls were added after scoring to explain the USA500 result. Forward development covers 2018–2021.",
         fontsize=9,color=mute)
fig.savefig(ROOT/"GBM_COMPARISON.png",dpi=165,facecolor="white")
