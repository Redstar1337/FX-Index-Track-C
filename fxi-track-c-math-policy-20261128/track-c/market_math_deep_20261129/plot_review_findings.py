"""Plot calendar and barrier sensitivity estimates on their own Brier scales."""
from io import BytesIO
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
MARKETS = ["EURUSD", "GBPUSD", "USA500", "USTech"]
INK = "#172e40"


def point(ax, x, lo, hi, y, color, marker):
    ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], fmt=marker, color=color,
                ms=5, capsize=2.5, elinewidth=1.4, markeredgewidth=1.05, zorder=3)


def main():
    all_dates = pd.read_csv(ROOT/"event_calendar_review"/"PAIRED_BRIER.csv")
    events = all_dates.query("scope == 'all' and test == 'natural_calendar' and control == 'natural_price' and assignment == 'resolved'").set_index("market")
    bounds = pd.read_csv(ROOT/"physical_capacity_review"/"PRIMARY_ADVERSE.csv").set_index(["market","rounds"])
    original = {r["market"]: r for r in json.loads((ROOT/"reviews"/"06_RECOUNT.json").read_bytes())}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False,"axes.spines.bottom":False})
    fig, (a,b) = plt.subplots(1,2,figsize=(11.6,5.2))
    fig.subplots_adjust(left=.107,right=.976,bottom=.207,top=.725,wspace=.37)
    fig.text(.04,.923,"Which forecast gains survived a harder comparison?",weight="bold",size=19,color=INK)
    fig.text(.04,.856,"Four markets, 2018–21 development. Positive values favor the calendar flag or the Brownian initialization.",size=10.3,color="#465965")
    a.set_title("Scheduled Fed releases",loc="left",size=13,weight="bold",color=INK,pad=13)
    b.set_title("Brownian barrier initialization",loc="left",size=13,weight="bold",color=INK,pad=13)
    palette={40:("#527a91","o"),160:("#b26926","s"),320:("#41425d","D")}
    for ix,market in enumerate(MARKETS):
        y=3-ix
        e=events.loc[market]
        point(a,e.gain,e.low,e.high,y,"#19675f","o")
        original_row=original[market]
        point(b,original_row["adverse_gain"],original_row["simultaneous_lower"],
              original_row["simultaneous_upper"],y+.19,*palette[40])
        for rounds,off in ((160,0.),(320,-.19)):
            r=bounds.loc[(market,rounds)]
            point(b,r.gain,r.low,r.high,y+off,*palette[rounds])
    for axis in (a,b):
        axis.set_yticks([3,2,1,0],MARKETS)
        axis.tick_params(axis="both",length=0,pad=5,colors=INK)
        axis.set_ylim(-.50,3.50)
        axis.set_axisbelow(True)
        axis.grid(axis="x",linestyle=":",alpha=.36)
        axis.axvline(0,ls="--",lw=1,color="#68777d")
    a.set_xlim(-.0018,.043)
    a.set_xlabel("Brier gain on the naturally weighted calendar",labelpad=9)
    b.set_xlim(-.0165,.008)
    b.set_xlabel("Brier gain under adverse path assignments",labelpad=9)
    for rounds,(color,marker) in palette.items():
        b.plot([],[],marker=marker,color=color,ls="",label=f"{rounds} rounds")
    b.legend(loc="center left",bbox_to_anchor=(.604,.817),bbox_transform=fig.transFigure,ncol=3,frameon=False,fontsize=8,
             handletextpad=.20,columnspacing=.65)
    fig.text(.04,.087,"Lines show simultaneous 95% intervals within each study family. Calendar forecasts use 905–971 supported dates per market.",size=9,color="#465965")
    fig.text(.04,.04,"Barrier forecasts share the same paid entries, 0.20 ADR target and 60-minute deadline. GBPUSD uses its separately identified Bid-only range ruler.",size=8.7,color="#465965")
    out=BytesIO()
    fig.savefig(out,format="png",dpi=150,facecolor="white",metadata={"Software":"Track C"})
    plt.close(fig)
    path=ROOT/"REVIEW_FINDINGS.png"
    if not path.exists() or path.read_bytes()!=out.getvalue():
        path.write_bytes(out.getvalue())


if __name__=="__main__":
    main()
