"""Research figure for the registered remaining-range and trading-book comparisons."""
from io import BytesIO
import common as c
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

def plot():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
       "axes.spines.left":False,"axes.spines.bottom":False,"axes.titlelocation":"left","axes.titleweight":"bold"})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.5,4.75),gridspec_kw={"width_ratios":[1.04,1]})
    fig.subplots_adjust(left=.075,right=.98,top=.76,bottom=.24,wspace=.40)
    fig.text(.025,.94,"How much movement remained, and what the trades earned",fontsize=17,weight="bold",color="#172d40")
    fig.text(.025,.87,"Previously used development dates   |   January 2018 to December 2021",fontsize=10,color="#526474")
    a=pd.read_csv(c.ROOT/"RANGE_STATES_forward_USTech_5.csv").query("quarter==2").set_index("used").loc[["<.5",".5-.8",".8-1","1+"]]
    x=np.arange(4)
    ax.plot(x,a.observed,"o-",lw=2.2,color="#115e59",label="Observed")
    ax.plot(x,a.forecast,"s--",lw=1.6,color="#975a16",label="Forecast")
    ax.set_xticks(x,["<0.5","0.5–0.8","0.8–1.0","≥1.0"])
    ax.set_ylim(0,.16);ax.yaxis.set_major_formatter(PercentFormatter(1,0));ax.grid(axis="y",alpha=.19)
    ax.set_xlabel("Range already traveled / lagged ADR14");ax.set_title("USTech 5m  ·  further 0.25 ADR",fontsize=12,pad=12)
    ax.legend(frameon=False,loc="upper left")
    g=pd.read_csv(c.ROOT/"ECONOMICS_forward.csv").query("control=='cash'").reset_index(drop=True)
    for i,r in g.iterrows():
        bx.errorbar(r.gain,3-i,xerr=[[r.gain-r.low],[r.high-r.gain]],fmt="o",color="#235678",capsize=4,lw=2)
    bx.axvline(0,color="#6b7780",ls="--",lw=1);bx.set_ylim(-.6,3.6);bx.set_yticks([3,2,1,0],[f"{r.market} {r.frame}m" for r in g.itertuples()])
    bx.grid(axis="x",alpha=.19);bx.set_xlabel("Known net basis points per eligible session");bx.set_title("One-position books  ·  after normal costs",fontsize=12,pad=12)
    fig.text(.025,.079,"Passage counts use the third quarter of the cash session and both hypothetical sides. Each target starts at the fill and expires at structural failure.",fontsize=8.4,color="#405264")
    fig.text(.025,.032,"Return intervals use shared four-week blocks and cover eight cash and price comparisons simultaneously. USTech 5m had two unpriced trades.",fontsize=8.4,color="#405264")
    b=BytesIO();fig.savefig(b,format="png",dpi=160,facecolor="white",metadata={"Software":"Track C"});plt.close(fig);c.put(c.ROOT/"WAVE_ONE.png",b.getvalue())
if __name__=="__main__":plot()
