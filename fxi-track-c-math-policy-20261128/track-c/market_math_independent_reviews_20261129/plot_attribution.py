"""Show the occurrence and signed components of the frozen USTech/EURUSD forecasts."""
from io import BytesIO
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE=Path(__file__).resolve().parent
def main():
    scores=pd.read_csv(HERE/"ATTRIBUTION_INTERVALS.csv")
    rows=scores[(scores.solver=="converged")&(scores.control=="best_single")]
    views=[("stocked","USTech",5,"USTech 5m"),("stocked","USTech",15,"USTech 15m"),
           ("held","USTech",15,"USTech 15m, clock held out"),("held","EURUSD",15,"EURUSD 15m, clock held out")]
    fig,ax=plt.subplots(figsize=(9.2,4.9))
    fig.subplots_adjust(left=.265,bottom=.255,top=.725,right=.96)
    fig.text(.043,.923,"What improved in the three-class forecast?",size=17.6,weight="bold",color="#18354a")
    fig.text(.043,.854,"Additive model versus the best single component. Positive values mean lower Brier loss.",size=10.5,color="#455d6c")
    styles=(("brier_move","Move of at least 10 bp","#14746f","o",.12),
            ("brier_signed","How probability was split between up and down","#a35728","s",-.12))
    for i,(scope,market,clock,label) in enumerate(views):
        for metric,desc,color,marker,dy in styles:
            v=rows[(rows.scope==scope)&(rows.market==market)&(rows.clock==clock)&(rows.metric==metric)].iloc[0]
            ax.errorbar(v.gain,3-i+dy,xerr=[[v.gain-v.low],[v.high-v.gain]],fmt=marker,
                        ms=6.5,color=color,elinewidth=1.8,capsize=3.2,label=desc if i==0 else None)
    ax.set(yticks=[3,2,1,0],yticklabels=[v[-1] for v in views],ylim=(-.42,3.42),xlim=(-.0098,.0167),
           xlabel="Component contribution to the change in three-class Brier score")
    ax.set_xticks([-.008,-.004,0.,.004,.008,.012,.016])
    ax.tick_params(axis="both",length=0,labelsize=9.5,pad=6)
    ax.axvline(0,lw=1.2,ls="--",color="#647787")
    ax.grid(axis="x",alpha=.23,linestyle=":")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,bbox_to_anchor=(.038,.831),loc="upper left",ncol=2,frameon=False,
               fontsize=9,handletextpad=.55,columnspacing=2)
    fig.text(.043,.095,"Intervals are simultaneous 95% intervals from shared 28-day blocks. The two 15m views for USTech reuse the same outcomes.",size=8.7,color="#495b67")
    fig.text(.043,.047,"Each observation is a 30-minute terminal return from the T+1 midpoint to T+31 on previously studied 2018–21 dates.",size=8.7,color="#495b67")
    buf=BytesIO()
    fig.savefig(buf,format="png",dpi=165,metadata={"Software":"Track C"},facecolor="white")
    plt.close(fig)
    dest=HERE/"ATTRIBUTION.png"
    if not dest.exists() or dest.read_bytes()!=buf.getvalue():dest.write_bytes(buf.getvalue())

if __name__=="__main__":main()
