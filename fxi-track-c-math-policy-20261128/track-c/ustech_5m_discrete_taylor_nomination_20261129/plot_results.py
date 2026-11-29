"""Show selected training contrasts beside the later paired forecasting results."""
from common import ROOT,verify
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

verify("RESULTS_LOCK.json")
states=pd.read_csv(ROOT/"CANDIDATES.csv").query("nominated_C").sort_values(["arity","C_score"],ascending=[True,False])
intervals=pd.read_csv(ROOT/"PAIRED_INTERVALS.csv").query("metric=='brier'")
names={"BE":"HMA · VWMA","AD":"MACD · RADS","AE":"MACD · VWMA","ADE":"MACD · RADS · VWMA","CDF":"Range · RADS · autocorrelation"}
fig,(left,right)=plt.subplots(1,2,figsize=(12,4.7),width_ratios=[1.18,1],layout="constrained")
ys=np.arange(len(states))[::-1]
for (j,y,c,m) in [(0,2014,"#417498","o"),(1,2015,"#bb681c","s"),(2,2016,"#167466","D")]:
    left.scatter(100*states["fold_"+str(y)],ys+(j-1)*.12,color=c,marker=m,s=34,label=str(y),zorder=3)
left.axvline(0,color="#59616c",linewidth=.9)
left.set(yticks=ys,yticklabels=[names[x] for x in states.group],xlabel="Signed residual contrast (percentage points)",
         title="Interactions chosen in training")
left.set_ylim(-.55,len(ys)-.45)
left.legend(loc="lower center",bbox_to_anchor=(.5,-.35),ncol=3,frameon=False,fontsize=9)
labels={"A":"Additive","B":"Sparse nomination","D":"Random nomination"}
for j,(treatment,color,marker) in enumerate([("adverse","#b65c33","s"),("resolved","#0d6c63","o"),("favorable","#6d86a2","D")]):
    table=intervals[intervals.treatment==treatment].set_index("comparator").loc[["A","B","D"]]
    y=np.arange(3)[::-1]+(1-j)*.16
    x=table["mean"].to_numpy()*1e4;lo=table.low.to_numpy()*1e4;hi=table.high.to_numpy()*1e4
    right.errorbar(x,y,xerr=np.vstack([x-lo,hi-x]),fmt=marker,label=treatment.title(),color=color,markersize=5,
                   capsize=3,linewidth=1.4,zorder=3)
right.axvline(0,color="#59616c",linewidth=.9)
right.set(yticks=[2,1,0],yticklabels=list(labels.values()),xlabel="Taylor Brier gain × 10⁴ (positive favors Taylor)",
          title="2018–21 gain against each comparator")
right.set_ylim(-.6,2.6)
right.legend(loc="lower center",bbox_to_anchor=(.5,-.35),ncol=3,frameon=False,fontsize=9)
for ax in (left,right):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="x",alpha=.18)
    ax.set_axisbelow(True)
    ax.title.set_fontsize(12)
with (ROOT/"NOMINATION_RESULTS.png").open("xb") as out:
    fig.savefig(out,format="png",dpi=155,bbox_inches="tight",facecolor="white")
plt.close(fig)
