"""Plot all 56 development choices against the net-payoff break-even curve."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from packet import ROOT,read,verify,csv_out

z=read(ROOT/"learn/2019_SELECTION.json")
f=pd.DataFrame(z["ranking"]["rows"]).sort_values("config_id")
assert len(f)==56 and f.flat_trades.sum()==0
csv_out(ROOT/"GEOMETRY_SEARCH_2019.csv",f)
fig,ax=plt.subplots(figsize=(8.7,5.8),layout="constrained")
w=np.linspace(.16,.71,300)
ax.plot(w,(1-w)/w,linestyle="--",color="#45505A",linewidth=1.25,label="Break-even after costs")
positive=f.common_mean_net_bps_per_session>0
for mask,label,color,order in [(~positive,"Nonpositive mean return","#798694",2),(positive,"Positive mean return","#007C70",3)]:
    ax.scatter(f.loc[mask,"net_hit_rate"],f.loc[mask,"payoff_ratio"],s=36,c=color,alpha=.78,label=label,zorder=order)
for i,label,offset in [(41,"Highest payoff ratio",(12,7)),(5,"Highest win rate",(-71,13)),(8,"Highest mean return",(14,13))]:
    q=f.set_index("config_id").loc[i]
    ax.scatter(q.net_hit_rate,q.payoff_ratio,s=110,facecolors="none",edgecolors="#233442",linewidths=1.1,zorder=4)
    ax.annotate(label,(q.net_hit_rate,q.payoff_ratio),xytext=offset,textcoords="offset points",
                fontsize=9,color="#223340",bbox=dict(facecolor="white",alpha=.83,pad=1.8,edgecolor="none"))
ax.set(xlim=(.14,.73),ylim=(0,3.95),xlabel="Net win rate on priced trades",ylabel="Average net win / average net loss",
       title="USTech 5m target and stop choices in 2019")
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.legend(frameon=False,loc="upper right",fontsize=9)
ax.grid(alpha=.16);ax.set_axisbelow(True)
ax.spines[["top","right"]].set_visible(False)
with (ROOT/"REWARD_RISK_2019.png").open("xb") as out:
    fig.savefig(out,format="png",dpi=160,bbox_inches="tight",facecolor="white")
plt.close(fig)
