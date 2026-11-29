"""Show the principal and prespecified mechanism controls on the primary new session."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"]=str(ROOT/".plot_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
import pandas as pd

contrasts=pd.read_csv(ROOT/"CONTRASTS.csv")
day=contrasts[contrasts.schedule.eq("separate")]
panels=[("USA500","short_brier","USA500  ·  profitable short","Brier score"),
        ("USTech","short_brier","USTech  ·  profitable short","Brier score"),
        ("EURUSD","profit_log","EURUSD  ·  three-way profitability","Log loss"),
        ("USTech","down_pinball","USTech  ·  downside range","Normalized pinball loss")]
fig,axes=plt.subplots(2,2,figsize=(12,7.9))
fig.subplots_adjust(left=.18,right=.98,top=.85,bottom=.15,hspace=.86,wspace=.72)
ink="#182e40"; muted="#536c79"; accent="#006c60"
fig.suptitle("Four 5m forecasts on new intraday windows",x=.052,ha="left",y=.965,fontsize=19,color=ink,fontweight="bold")
for ax,(m,c,title,unit) in zip(axes.flat,panels):
    band=c=="down_pinball"
    principal="retained_equal" if band else "pooled"
    secondary="retained_slot" if band else "direct"
    first="equal halves" if band else "pooled"
    second="slot skew" if band else "signed history"
    pairs=[("frozen",principal,"Frozen vs "+first),("refit",principal,"Refit vs "+first),("frozen",secondary,"Frozen vs "+second)]
    ax.axvline(0,color="#81919b",lw=1,ls="--")
    for y,(v,ctrl,label) in zip([2,1,0],pairs):
        row=day[day.market.eq(m)&day.claim.eq(c)&day.version.eq(v)&day.control.eq(ctrl)].iloc[0]
        color=accent if y==2 else "#617887"
        ax.plot([row.joint_low,row.joint_high],[y,y],lw=2,color=color)
        ax.plot(row.gain,y,"o",color=color,ms=6)
    ax.set_yticks([2,1,0],[a[2] for a in pairs],fontsize=9,color=ink)
    ax.tick_params(axis="y",length=0,pad=6)
    ax.tick_params(axis="x",labelsize=8,colors=muted)
    ax.set_ylim(-.55,2.6)
    ax.set_title(title,fontsize=13,loc="left",color=ink,pad=8)
    ax.set_xlabel(unit+" improvement",fontsize=9,color=ink)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#adbbc4")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.4f}".rstrip("0").rstrip(".") if abs(x)>1e-12 else "0"))
    ax.grid(axis="x",color="#e0e6e8",linewidth=.7)
    ax.set_axisbelow(True)
fig.text(.052,.073,"Positive values favor the split forecast. Lines show simultaneous 95% intervals across all 72 preregistered comparisons.",
         fontsize=10,color=muted)
fig.text(.052,.041,"The frozen model uses the discovery weights. The refit uses the same recipe trained on earlier observations at the new hours.",
         fontsize=9,color=muted)
fig.savefig(ROOT/"FOUR_WATCHES.png",dpi=160,facecolor="white")
