"""Research figure showing the old trigger's timing and the new policy's economic test."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"]=str(ROOT/".plot_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    markets=("EURUSD","USTech")
    order=[(m,f) for m in markets for f in (5,15)]
    timing=pd.concat([pd.read_csv(ROOT/f"PHYSICAL_TIMING_{m}.csv") for m in markets])
    cash=pd.read_csv(ROOT/"CONTRASTS_forward.csv").query("control=='cash'").set_index(["market","frame"])
    cat=[("inside","Inside the window","#007a70"),("only_after","Only later","#b6762c"),
         ("no_same_side_break","No same-side break","#8197a7"),("other","Earlier or bracketing","#cfdae0")]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.3),gridspec_kw={"width_ratios":[1.22,1]})
    fig.subplots_adjust(left=.12,right=.965,top=.76,bottom=.30,wspace=.44)
    fig.suptitle("When the old break arrived and what earlier entries earned",x=.05,ha="left",y=.95,
                 fontsize=17,color="#193547",fontweight="bold")
    a.set_title("Quarter-ADR windows, 2013–2016",loc="left",fontsize=11.5,pad=12)
    b.set_title("Every-close policy, 2018–2021 development",loc="left",fontsize=11.5,pad=12)
    for i,(m,fr) in enumerate(order):
        y=len(order)-1-i
        rows=timing[(timing.market==m)&(timing.frame==fr)&(timing.tag==25)].set_index("category").windows
        start=0.
        for k,label,color in cat:
            num=rows.reindex(["only_before","bracketed_no_inside"]).fillna(0).sum() if k=="other" else rows.get(k,0)
            width=100*num/rows.sum()
            a.barh(y,width,left=start,height=.52,color=color,label=label if i==0 else None)
            if width>5.2:a.text(start+width/2,y,f"{width:.0f}%",ha="center",va="center",fontsize=8,
                color="white" if k in ("inside","only_after") else "#172c39")
            start+=width
        r=cash.loc[(m,fr)]
        b.plot([r.lower,r.upper],[y,y],color="#678496",lw=2.5)
        b.scatter(r.gain,y,color="#1e536e",s=39,zorder=3)
    labs=[f"{m}  {fr}m" for m,fr in order]
    for ax in (a,b):
        ax.set_yticks(np.arange(len(order))[::-1],labs);ax.set_ylim(-.65,3.65)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#aec0c9");ax.tick_params(axis="y",length=0,pad=7)
        ax.grid(axis="x",color="#e2e9ec",lw=.7);ax.set_axisbelow(True)
    a.set_xlim(0,100);a.set_xlabel("Percent of matched entry windows")
    a.legend(loc="upper left",bbox_to_anchor=(-.03,-.22),frameon=False,ncol=2,fontsize=8)
    b.axvline(0,ls="--",lw=1,color="#788894");b.set_xlabel("Known net basis points per eligible session")
    fig.text(.05,.07,"Each window groups consecutive decisions whose fill and clean passage fell inside the same confirmed leg.",
             fontsize=9,color="#536a78")
    fig.text(.05,.033,"The right panel uses historical FX or modeled index costs. Intervals cover twelve comparisons simultaneously.",
             fontsize=9,color="#536a78")
    fig.savefig(ROOT/"TIMING_AND_OUTCOMES.png",dpi=160,facecolor="white")


if __name__=="__main__":main()
