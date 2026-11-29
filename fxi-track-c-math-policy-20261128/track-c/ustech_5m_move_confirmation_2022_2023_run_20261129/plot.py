"""Render the registered reliability bins and the observed alert frequency."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from basis import ROOT, verify

verify("VERIFICATION.json")
bins=pd.read_csv(ROOT/"RELIABILITY.csv").query("period=='all' and method=='additive' and graded>0")
activity=pd.read_csv(ROOT/"ALERTS.csv").query("method=='additive' and period!='all'")
fig,(cal,burden)=plt.subplots(1,2,figsize=(9.8,4.3),width_ratios=[1.25,1],layout="constrained")
teal="#06665D"
gray="#697480"
blue="#31679A"
cal.plot([0,1],[0,1],linestyle="--",color="#899398",linewidth=1,label="Perfect calibration")
cal.plot(bins.mean_p_graded,bins.event_rate,color=teal,linewidth=1.5,zorder=2)
cal.scatter(bins.mean_p_graded,bins.event_rate,s=15+bins.graded/165,color=teal,edgecolors="white",linewidths=.7,zorder=3)
cal.set(xlim=(.08,1),ylim=(.08,1),xlabel="Mean forecast probability",ylabel="Observed event rate",
        title="Probability calibration")
cal.set_aspect("equal",adjustable="box")
cal.legend(loc="upper left",frameon=False,fontsize=8)
cal.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
cal.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
x=np.arange(len(activity))
for center,field,color,label in [(-.2,"alert_fraction",teal,"Clocks flagged"),(.2,"incidence",blue,"Clocks with an event")]:
    heights=activity[field].to_numpy()
    bars=burden.bar(x+center,heights,width=.35,color=color,label=label)
    burden.bar_label(bars,labels=[f"{v:.0%}" for v in heights],padding=3,fontsize=9)
burden.set(xticks=x,xticklabels=activity.period.astype(str),ylim=(0,1),ylabel="Share of five-minute clocks",
           title="Alert frequency by year")
burden.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
burden.legend(loc="lower center",bbox_to_anchor=(.5,-.22),ncol=2,frameon=False,fontsize=8)
for ax in (cal,burden):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    ax.title.set_fontsize(12)
with (ROOT/"CALIBRATION.png").open("xb") as stream:
    fig.savefig(stream,format="png",dpi=165,bbox_inches="tight",facecolor="white")
plt.close(fig)
