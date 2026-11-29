"""Shared as-of chart path and ADX data, using the published FX project implementation."""
from pathlib import Path
import sys
import project_features as p
sys.path.insert(0,str(p.ROOT.parent/"market_math_wave1_20261129"))
import common as c
from fx_index.hma_feature_math import adx_columns, paths, PATH_NAMES
from fx_index.adx import AdxTemaBands,MIN_ADX_BAND_BARS
import numpy as np
import pandas as pd

DIR=p.ROOT/"shared_context"
FRAMES=(1,5,15)
def build(m):
    source=c.source.Tape(m);s=c.days(m).query("admitted")
    packs={fr:[] for fr in FRAMES};out=[];qa=[]
    for d in s.itertuples():
        ar,_=c.source.market_day(source,d.open_minute,d.close_minute)
        for fr in FRAMES:
            n=len(ar)//fr
            block=ar[:n*fr,:4].reshape(n,fr,4)
            end=d.open_minute+fr*(1+np.arange(n));complete=np.isfinite(block).all(axis=(1,2))
            rows=np.column_stack([end,np.repeat(d.date_id,n),fr*(1+np.arange(n)),block[:,:,1].max(1),block[:,:,2].min(1),block[:,-1,3]])
            packs[fr].append(rows[complete])
    for fr in FRAMES:
        tab=np.concatenate(packs[fr]);del packs[fr]
        t,day,offset,h,l,cl=[np.ascontiguousarray(col) for col in tab.T]
        assert np.all(np.diff(t)>0)
        adjacent=np.r_[False,np.diff(t)==fr]
        hats=adx_columns(h,l,cl,adjacent)
        pa=paths(cl,adjacent)
        for j,k in enumerate(PATH_NAMES):hats[k]=pa[:,j]
        # Select published as-of times. The oscillator and path history always use the original native intervals.
        keep=offset.astype(int)%5==0
        z=pd.DataFrame({k:np.asarray(v[keep],dtype="float32") for k,v in hats.items()})
        z.insert(0,"utc_minute",t[keep].astype("int64"));z.insert(1,"date_id",day[keep].astype("int32"))
        # Independent streaming audit on the first usable contiguous segment and on both sides of a gap.
        starts=np.flatnonzero(~adjacent);stops=np.r_[starts[1:],len(t)]
        order=np.argsort(stops-starts)[::-1];best=int(order[0]);start=int(starts[best]);stop=min(int(stops[best]),start+2450)
        stream=AdxTemaBands()
        for j in range(start,stop):
            v=stream.update(h[j],l[j],cl[j])
            for name,exp in (("adx14",v.adx14),("adx_tema789_position",v.adx_position)):
                seen=hats[name][j]
                if exp is None:assert np.isnan(seen),(m,fr,name,j)
                else:assert np.isclose(seen,exp,rtol=3e-10,atol=3e-10),(m,fr,name,seen,exp)
        endcheck=int(len(t)*.37)
        np.testing.assert_allclose(paths(cl[:endcheck],adjacent[:endcheck])[-1],pa[endcheck-1],rtol=0,atol=0,equal_nan=True)
        qa.append(dict(frame=fr,oracle_bars=stop-start,first_supported_band_bar=MIN_ADX_BAND_BARS,paths_cutoff_minute=int(t[endcheck-1])))
        for yr,g in z.groupby(pd.to_datetime(z.date_id,unit="D").dt.year):
            out.append(dict(market=m,frame=fr,year=int(yr),published=len(g),**{k:int(g[k].notna().sum()) for k in hats}))
        c.save_frame(DIR/f"{m}_{fr}.parquet",z)
    files={f"{m}_{i}.parquet":p.digest(DIR/f"{m}_{i}.parquet") for i in FRAMES}
    name=f"COVERAGE_{m}.csv";c.save_csv(DIR/name,pd.DataFrame(out));files[name]=p.digest(DIR/name)
    return dict(market=m,files=files,oracle=qa,latest_input=source.receipt["latest_decoded_normalized_minute"])

def run():
    DIR.mkdir(exist_ok=True);items=[]
    for m in p.MARKETS:
        pack=build(m);items.append(pack);print(m,pack["oracle"],flush=True)
    import fx_index.hma_feature_math as h
    import fx_index.adx as ax
    c.save(DIR/"DELIVERY.json",dict(files={k:v for o in items for k,v in o["files"].items()},markets=items,
       source_paths={str(f):p.digest(f) for f in [Path(h.__file__),Path(ax.__file__),Path(__file__)]},
       supported_clock="Exact completed UTC minute; 1m features published on 5-minute session grid, 5m/15m on native closes",
       continuity="All constituent Bid bars present; carries only across truly adjacent wall-clock bars. Restarts at every gap and ordinary overnight closure.",
       target_fields_loaded=0,includes_post_2021_values=False))
if __name__=="__main__":run()
