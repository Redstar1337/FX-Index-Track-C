"""Independent small clock and mask tests for the separate NQ source readback."""
from pathlib import Path
import run as r
import numpy as np

def exact(rows,di,t,side,adr,pad):
    if not np.isfinite(adr) or t<1 or not np.isfinite(rows[t-1,3]):return 0
    if t+15>=len(rows) or not np.isfinite(rows[t+1,0]):return 7
    fill=rows[t+1,0]+side*pad
    ratio=1+.2*adr/rows[t-1,3]
    lower=fill/ratio;upper=fill*ratio
    for bar_at in range(t+1,t+16):
        op,h,l,cl=rows[bar_at]-side*pad
        if not np.isfinite(op):return 7
        if op<=lower:return 2 if side==1 else 1
        if op>=upper:return 1 if side==1 else 2
        if bar_at==t+15:return 4
        cross_upper=h>=upper;cross_lower=l<=lower
        if cross_lower or cross_upper:
            return (int(cross_upper)+2*int(cross_lower)) if side==1 else (int(cross_lower)+2*int(cross_upper))
    raise RuntimeError

def verify():
    rng=np.random.default_rng(291127);rows=np.full((1050,4),100.)
    moves=rng.normal(0,.1,len(rows)).cumsum()
    rows[:,0]+=moves;ranges=np.abs(rng.normal(0,.2,(len(rows),2)))
    rows[:,1]=rows[:,0]+ranges[:,0];rows[:,2]=rows[:,0]-ranges[:,1];rows[:,3]=.5*(rows[:,1]+rows[:,2])
    rows[320,:]=np.nan;rows[838,:]=np.nan
    times=np.arange(1,1001,dtype=int);sides=np.tile([1,-1],500);di=np.zeros(len(times),int)
    for pad in (0,.375):
        actual=r.outcomes(rows,times,sides,np.array([3.5]),di,pad)
        manual=[exact(rows,0,t,s,3.5,pad) for t,s in zip(times,sides)]
        np.testing.assert_array_equal(actual,manual)
    r.save("MONITOR_CHECK.json",dict(cases=2000,methods=["signed numba barriers","independent unsigned physical thresholds"],missing_rows=2,seed=291127))
if __name__=="__main__":verify()
