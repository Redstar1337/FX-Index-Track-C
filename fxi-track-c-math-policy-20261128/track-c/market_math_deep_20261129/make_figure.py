"""Timing forecasts and economic held exits use separate units and populations."""
from pathlib import Path
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
def main():
    cf=pd.read_csv(ROOT/"07_hazard"/"PAIRED_TIMING.csv",dtype={"target":str})
    cf=cf.query("market=='USTech' and target=='15' and challenger=='hazard_price' and control=='direct_price' and scenario=='resolved'")
    nq=pd.read_csv(ROOT/"native_timing"/"NATIVE_TIMING_SCORES.csv").query("basis=='matched_pad' and test=='hazard_price' and control=='direct_price' and assignment=='resolved'")
    b=pd.read_csv(ROOT/"01_setup_free"/"MATCHED_CONTRASTS.csv").query("phase=='forward' and family=='held_bps_per_session' and cohort=='best_side' and test=='full' and base=='fixed'")
    plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,"axes.spines.bottom":False})
    fig,(a,z)=plt.subplots(1,2,figsize=(11.1,4.9));fig.subplots_adjust(left=.10,right=.98,top=.75,bottom=.25,wspace=.43)
    fig.text(.028,.92,"Forecasting a barrier touch and deciding when to exit",size=17,weight="bold",color="#172f42")
    fig.text(.028,.85,"Historical development   |   shared calendar blocks and simultaneous 95% intervals",size=10,color="#466274")
    def bar(ax,r,y,color,label=None):
        x=r.gain;ax.errorbar(x,y,xerr=[[x-r.low],[r.high-x]],fmt="o",lw=1.8,capsize=3.5,color=color,label=label,markersize=5)
    for arm,delta,color,label in [(cf,.11,"#19645d","USTech CFD"),(nq,-.11,"#ad6c26","Native NQ trade bars")]:
        for i,r in enumerate(arm.sort_values("offset").itertuples()):
            bar(a,r,2-i+delta,color,label if i==0 else None)
    a.set_title("Timing by decision clock",loc="left",weight="bold",size=12);a.set_yticks([2,1,0],["Quarter-hour","+5 minutes","+10 minutes"])
    a.set_ylim(-.55,3.0);a.axvline(0,ls="--",lw=1,color="#778390");a.grid(axis="x",alpha=.18)
    a.set_xlabel("15-minute Brier score improvement");a.legend(loc="upper right",ncol=2,fontsize=8,frameon=False)
    b=b.assign(sort=pd.Categorical(b.market,["EURUSD","USTech"])).sort_values(["sort","frame"]);names=[]
    for i,r in enumerate(b.itertuples()):
        bar(z,r,3-i,"#23597a");names.append(f"{r.market} {r.frame}m")
    z.set_title("Learned exit versus fixed exit",loc="left",weight="bold",size=12);z.set_yticks([3,2,1,0],names)
    z.set_ylim(-.65,3.65);z.axvline(0,ls="--",lw=1,color="#778390");z.grid(axis="x",alpha=.18)
    z.set_xlabel("Paired net bps per identified session")
    fig.text(.028,.087,"Timing uses USTech probabilities at three staggered clocks. The independent NQ price subset ends on 13 October 2020.",fontsize=9,color="#455765")
    fig.text(.028,.04,"Exit comparisons use identical entry attempts, normal costs and one position at a time. Unresolved paired dates are reported separately.",fontsize=8.5,color="#455765")
    buf=BytesIO();fig.savefig(buf,format="png",dpi=155,facecolor="white",metadata={"Software":"Track C"});plt.close(fig)
    f=ROOT/"TIMING_AND_EXITS.png"
    if not f.exists() or f.read_bytes()!=buf.getvalue():f.write_bytes(buf.getvalue())
if __name__=="__main__":main()
