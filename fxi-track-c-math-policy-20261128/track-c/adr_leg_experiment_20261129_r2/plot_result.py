"""Separate hindsight availability from ex-ante capture and costed forward outcomes."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"]=str(ROOT/".plot_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

cells=[(m,f) for m in ("EURUSD","GBPUSD","USA500","USTech") for f in (5,15)]
rates=pd.read_csv(ROOT/"ATLAS_CENSOR_BOUNDS.csv")
op=pd.read_csv(ROOT/"DAILY_OPPORTUNITIES.csv")
op=op[(op.tag.astype(int)==25)&op.ruler.eq("primary")&op.policy.eq("structure")]
beta=pd.read_csv(ROOT/"GBP_BID_ONLY_MATCHES.csv",dtype={"frame":str})
risk=pd.read_csv(ROOT/"PRIMARY_CONTRASTS.csv")
fig,(a,b)=plt.subplots(1,2,figsize=(13.0,6.9),gridspec_kw={"width_ratios":[1.1,1]})
fig.subplots_adjust(left=.14,right=.96,top=.8,bottom=.23,wspace=.44)
blue="#285677";green="#008372";ink="#192f40";muted="#586d7b"
fig.suptitle("A clean quarter-ADR leg was often available. Capturing it was harder.",x=.05,y=.95,ha="left",fontsize=18,fontweight="bold",color=ink)
a.set_title("Clean moves on days with a usable ADR",loc="left",fontsize=12,pad=10,color=ink)
b.set_title("Structural policy versus cash",loc="left",fontsize=12,pad=10,color=ink)
ticks=np.arange(len(cells))[::-1]
for (m,f),y in zip(cells,ticks):
    domain="bid_only" if m=="GBPUSD" else "primary"
    q=rates[rates.market.eq(m)&rates.frame.eq(f)&rates.ruler.eq(domain)].iloc[0]
    candidate=op[op.market.eq(m)&op.frame.eq(f)].iloc[0]
    capture=int(beta[beta.frame.eq(str(f))&beta.measure.eq("clean_paid")].dates.iloc[0]) if m=="GBPUSD" else candidate.clean_paid_days
    possible=q.certified_clean_days/q.scale_known*100
    paid=capture/q.scale_known*100
    a.plot([paid,possible],[y,y],color="#d1dce2",lw=3)
    a.plot(possible,y,"o",ms=7,color=blue)
    a.plot(paid,y,"D",ms=5,color=green)
    a.text(possible+2,y,f"{possible:.0f}%",va="center",fontsize=8,color=blue)
    c=risk[risk.market.eq(m)&risk.frame.eq(f)&risk.control.eq("cash")].iloc[0]
    b.plot([c.joint_low,c.joint_high],[y,y],lw=2.2,color=muted)
    b.plot(c.gain,y,"o",ms=6,color=blue)
labels=[f"{m}  {f}m"+(" *" if m=="GBPUSD" else "") for m,f in cells]
a.set_yticks(ticks,labels);b.set_yticks(ticks,labels)
for ax in (a,b):
    ax.set_ylim(-.7,7.7);ax.grid(axis="x",color="#e1e7e9",lw=.8);ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False);ax.spines["bottom"].set_color("#afbdc4")
    ax.tick_params(axis="y",length=0,pad=8,labelsize=9,colors=ink);ax.tick_params(axis="x",labelsize=8,colors=muted)
a.set_xlabel("Percent of qualified sessions",color=ink);a.set_xlim(-2,102)
b.axvline(0,ls="--",lw=1,color="#6b7e87");b.set_xlabel("Known net basis points per eligible session",color=ink)
a.plot([],[],"o",ms=6,label="Clean move from an eligible start on either side",color=blue)
a.plot([],[],"D",ms=5,label="Clean touch on selected leg, positive eventual exit",color=green)
a.legend(loc="upper left",bbox_to_anchor=(-.02,-.13),frameon=False,fontsize=8)
fig.text(.05,.071,"* The GBPUSD panel on the left uses its Bid-only range. Its paired primary ADR covers seven dates. GBPUSD trades use paired quotes throughout.",
         fontsize=8.6,color=muted)
fig.text(.05,.041,"The right panel includes cash days. Intervals cover 16 comparisons simultaneously. Unknown payoffs remain unresolved.",
         fontsize=8.6,color=muted)
fig.savefig(ROOT/"LEG_OPPORTUNITY_AND_CAPTURE.png",dpi=160,facecolor="white")
