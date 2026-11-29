"""Shared inputs, chronological splits, immutable outputs and clustered comparisons."""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,hashlib
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
ROOT=Path(__file__).resolve().parent
LANE=ROOT.parent
OLD=LANE/"adr_leg_experiment_20261129_r2"
EARLY=LANE/"early_entry_windows_20261129"
AGENDA=LANE/"market_math_research_agenda_20261129"
EV=LANE.parent.parent
sys.path.insert(0,str(OLD))
import leg_sources as source
from bind_inputs import digest,load,save,put
from panel_market import save_frame,save_csv
from leg_models import cutoff
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
LIMITS=threadpool_limits(limits=1)
MARKETS=("EURUSD","USTech")
FRAMES=(5,15)
LAST="2021-12-20"
FLOOR_DATE="2013-01-01"
EARLY_SHA="d94d0bb58e3424eeac9f56f698e707784475656d7f020f1d82272aad88bf2d58"
BASE_SHA="8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a"
AGENDA_SHA="63db8f234e4f3a4514985192361ee887a1c0ffe8bd00956a0f029c9bc74a73e8"
OPT=dict(max_iter=32,max_leaf_nodes=7,learning_rate=.07,min_samples_leaf=75,l2_regularization=5.,
         early_stopping=False,random_state=291129)


def utc():
    return datetime.now(timezone.utc).isoformat()


def seal(name,paths,**extra):
    fn=ROOT/name
    out={"files":{str(k):digest(ROOT/k) for k in paths},**extra}
    if fn.exists():
        prev=load(fn);prev.pop("utc")
        if prev!=out:raise ValueError(f"Receipt changed: {name}")
    else:save(fn,{**out,"utc":utc()})


def verify(name):
    obj=load(ROOT/name)
    for n,h in obj["files"].items():assert digest(ROOT/n)==h,(name,n)
    return obj


def bound(folder,name):
    src=folder/name
    assert digest(src)==load(folder/"DELIVERY.json")["files"][name],src
    return src


def days(m):
    s=pd.read_parquet(bound(OLD,f"SESSIONS_{m}.parquet"))
    assert s.session.max()<=LAST
    return s


def save_table(name,f):
    if name.endswith(".csv"):save_csv(ROOT/name,f)
    else:save_frame(ROOT/name,f)


def weights(dates):
    _,inv,n=np.unique(np.asarray(dates),return_inverse=True,return_counts=True)
    w=1/n[inv]
    return w/w.mean()


def periods(f,period):
    if period=="fit":return (f.year<=2016)&(f.date_id<cutoff(2016))
    if period=="gate":return (f.year==2017)&(f.date_id<cutoff(2017))
    if period=="forward":return f.year.between(2018,2021)
    raise ValueError(period)


def interval_table(rows, series, phase,seed=291129):
    """Pair on market sessions, then simultaneous calendar four-week multipliers across all rows."""
    if not rows:return pd.DataFrame()
    first=pd.Timestamp("2017-01-01" if phase=="gate" else "2018-01-01")
    start=(first-pd.Timedelta(days=first.weekday())).to_datetime64().astype("datetime64[D]").astype(int)
    final=np.datetime64("2017-12-31" if phase=="gate" else "2021-12-31","D").astype(int)
    blocks=(final-start)//28+1
    influences=[];data=[]
    for row,s in zip(rows,series,strict=True):
        s=s.dropna().sort_index()
        n=len(s)
        if n:
            ind=(s.index.to_numpy(int)-start)//28
            assert np.all((ind>=0)&(ind<blocks)),(row,s.index.min(),s.index.max())
            cnt=np.bincount(ind,minlength=blocks)
            total=np.bincount(ind,weights=s.to_numpy(float),minlength=blocks)
            used=int((cnt>0).sum());mean=float(s.mean())
        else:used=0;mean=np.nan
        infl=(total-mean*cnt)/n*np.sqrt(used/(used-1)) if used>=2 else np.zeros(blocks)
        influences.append(infl); yr=pd.to_datetime(s.index.to_numpy(),unit="D").year
        vals=s.groupby(yr).mean()
        data.append({**row,"days":n,"blocks":used,"gain":mean,"positive_years":int((vals>0).sum()),
                     **{f"y{y}":v for y,v in vals.items()}})
    inf=np.stack(influences);sd=np.linalg.norm(inf,axis=1)
    Z=np.divide(inf,sd[:,None],out=np.zeros_like(inf),where=sd[:,None]>1e-15)
    rng=np.random.default_rng(seed)
    mx=np.concatenate([np.abs(rng.choice([-1.,1.],size=(512,blocks))@Z.T).max(axis=1) for _ in range(16)])
    crit=float(np.quantile(mx,.95,method="higher"))
    a=pd.DataFrame(data);a["se"]=sd;a["family_critical"]=crit
    a["low"]=(a.gain-crit*sd).where(a.blocks>=2);a["high"]=(a.gain+crit*sd).where(a.blocks>=2)
    return a
