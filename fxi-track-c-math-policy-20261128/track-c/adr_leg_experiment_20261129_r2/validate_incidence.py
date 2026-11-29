"""Recount certified clean days from the original tape, independently of the production atlas."""
import numpy as np
import pandas as pd
from numba import njit
import leg_sources as s
from audit_forward import scalar_side


@njit
def recount(raw,x,frame,increment,scale):
    result=np.zeros(5,np.int64)
    dists=np.array([.1,.2,.25,.3,.5])*scale
    last=len(raw)-1
    for t in range(frame,last,frame):
        if t+1>=last:continue
        start=t-frame
        if not np.isfinite(raw[start:t,0]).all():continue
        floor=np.min(x[start:t,2])-increment
        if not np.isfinite(x[t,0]+x[t+1,0]) or x[t,2]<=floor or x[t+1,0]<=floor:continue
        entry=x[t+1,6];liquid=x[t+1,0];previous=liquid;travel=0.;maxloss=0.
        reached=np.zeros(5,np.bool_)
        for j in range(t+1,last):
            if not np.isfinite(x[j,0]) or x[j,2]<=floor:break
            close=x[j,1];travel+=abs(close-previous);previous=close
            maxloss=max(maxloss,entry-x[j,2])
            for i in range(5):
                if not reached[i] and close-entry>=dists[i]:
                    reached[i]=True
                    if (close-liquid)>=.5*max(travel,1e-12) and maxloss<=.5*dists[i]:
                        result[i]+=1
            if reached.all():break
    return result


def main():
    verified=0;clock_counts=np.zeros(5,dtype=np.int64);daily=[]
    for m in s.MARKETS:
        tape=s.Tape(m)
        grid=s.schedule(m);grid=grid[grid.admitted&grid.year.ge(2018)]
        atlas=pd.read_parquet(s.ROOT/f"FORWARD_ATLAS_{m}.parquet").set_index(["date_id","frame","side","ruler"])
        for day in grid.itertuples(index=False):
            groups=[("primary",day.adr)]
            if m=="GBPUSD":groups.append(("bid_only",day.bid_only))
            groups=[a for a in groups if np.isfinite(a[1])]
            if not groups:continue
            ms=np.arange(day.open_minute,day.close_minute)*s.MIN
            pos=tape.index.get_indexer(ms);ids=pos.clip(0);ok=(pos>=0)&tape.valid[ids]
            raw=np.column_stack([tape.x[side+"_"+field][ids] for side in ("bid","ask") for field in ("open","high","low","close")])
            if m not in s.FX:ok &=raw[:,4]>raw[:,0]
            raw[~ok]=np.nan
            for direction in range(2):
                side=1 if direction==0 else -1
                x=scalar_side(m,raw,direction)
                for fr in s.FRAMES:
                    for key,scale in groups:
                        counts=recount(raw,x,fr,s.numbers(m)[0],scale)
                        old=atlas.loc[day.date_id,fr,side,key]
                        np.testing.assert_array_equal(counts,old[["clean_def"+k for k in ("010","020","025","030","050")]].to_numpy(int))
                        daily.append(dict(market=m,frame=fr,ruler=key,day=day.date_id,side=side,quarter=int(counts[2])))
                        clock_counts+=counts;verified+=1
        print("Independent all-bar census",m,flush=True)
    d=pd.DataFrame(daily)
    day=d.groupby(["market","frame","ruler","day"]).quarter.sum().gt(0)
    groups=day.groupby(level=["market","frame","ruler"]).sum().reset_index()
    published=pd.read_csv(s.ROOT/"ATLAS_CENSOR_BOUNDS.csv")
    check=groups.merge(published,on=["market","frame","ruler"],validate="one_to_one")
    assert len(check)==len(published) and check.quarter.eq(check.certified_clean_days).all()
    s.save(s.ROOT/"INCIDENCE_VERIFICATION.json",dict(status="PASS",supported_session_frame_side_ruler_rows=verified,
        checked_distances=[.1,.2,.25,.3,.5],checked_daily_quarter_counts=len(check),all_visible_window_counts_matched=True))
    print("PASS",verified,len(check))


if __name__=="__main__":main()
