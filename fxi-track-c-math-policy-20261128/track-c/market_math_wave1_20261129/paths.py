"""Side-oriented finite-horizon barrier outcomes and causal extra features."""
import math
import numpy as np
from numba import njit

@njit
def first_mask(x, entry, end, fav, stop):
    # bits: 1 favorable, 2 adverse, 4 no hit. Unknown event order retains both branches.
    mask=0
    for j in range(entry,end+1):
        op=x[j,0]
        if not np.isfinite(op):
            return mask|7
        if op>=fav:return mask|1
        if op<=stop:return mask|2
        if j==end:return mask|4
        if x[j,5]>=fav:mask|=1
        if x[j,2]<=stop:mask|=2
        if x[j,4]>=fav or x[j,3]<=stop:return mask
    return mask


@njit
def monitored(x, entry, end, fav, stop):
    for j in range(entry,end+1):
        price=x[j,0]
        if not np.isfinite(price):return np.nan,end,3
        if price>=fav or price<=stop:return price,j,1
        if j==end:return price,j,2
        if x[j,5]>=fav or x[j,2]<=stop:
            mark=x[j+1,0]
            return (mark,j+1,1) if np.isfinite(mark) else (np.nan,end,3)
    return np.nan,end,3


@njit
def cash(start,finish,sign,rate,fixed):
    return 1e4*(finish-start-rate*sign*(start+finish)-2*fixed)/(sign*start)


YCOL=["eqmask","eq15","eq30","range25","entry_status","exit_i","entry","exit","net","stress",
      "gross_mid","gross_sided","reason","terminal_bps","terminal_abs","protected_cancel"]

@njit
def settle_day(a,ex,bars,fr,adr,inc,rate,fee,stress):
    n=(len(a)-3)//fr
    lab=np.full((n*2,16),np.nan)
    flat=len(a)-1
    for k in range(n):
        t=(k+1)*fr;start=t+1;end=min(t+60,flat)
        for di in range(2):
            r=lab[2*k+di];sd=1 if di==0 else -1
            if not np.isfinite(bars[k,0]) or not np.isfinite(adr) or adr<=0:continue
            r[0:3]=7.;r[3]=3.;r[4]=0.;r[5]=flat;r[15]=0.
            x=ex[di];ss=np.min(x[t-fr:t,2])-inc
            latency_known=np.isfinite(x[t,0])
            opening_known=np.isfinite(x[start,0])
            cancelled=(latency_known and x[t,2]<=ss) or (opening_known and x[start,0]<=ss)
            if cancelled:r[3]=2;r[15]=1.
            if not opening_known:continue
            ep=x[start,6];price=sd*ep
            mid=(a[t-1,3]+a[t-1,7])/2
            width=math.log1p(.20*adr/mid)
            up=ep*math.exp(sd*width);down=ep*math.exp(-sd*width)
            assert up>ep>down
            r[0]=first_mask(x,start,end,up,down)
            r[1]=first_mask(x,start,min(t+15,flat),up,down)
            r[2]=first_mask(x,start,min(t+30,flat),up,down)
            if not cancelled and latency_known:
                kind=first_mask(x,start,end,ep+.25*adr,ss)
                r[3]=(1 if kind&1 else 0)|(2 if kind&6 else 0)
            val,release,why=monitored(x,start,end,up,down)
            r[4]=1 if np.isfinite(val) else 2;r[5]=release;r[6]=price;r[7]=sd*val
            r[8]=cash(ep,val,sd,rate,fee);r[9]=cash(ep+stress,val-stress,sd,rate,fee)
            if np.isfinite(val):
                r[10]=1e4*sd*((a[release,0]+a[release,4])-(a[start,0]+a[start,4]))/(2*price)
                r[11]=1e4*(val-ep)/price
            r[12]=why
            if np.isfinite(a[end,0]):
                r[13]=sd*1e4*math.log((a[end,0]+a[end,4])/(a[start,0]+a[start,4]))
                r[14]=abs(r[13])
    return lab


XCOL=["decision_mid","origin_offset","sep_bps","span_bps","sf_location","since_open_complete","used14","used10","used20",
      "prior_level_dist","round_dist","age5","macd","two_visit","flag20","p1","p2","m1","m2","visit_lag","level_hi","level_lo"]

@njit
def oscillator(bars,state):
    run,a12,b12,a24,b24=state
    result=np.full(len(bars),np.nan)
    for k in range(len(bars)):
        price=bars[k,3]
        if not np.isfinite(price):run=0;continue
        if run==0:a12=b12=a24=b24=price
        else:
            a12+=2/13*(price-a12);b12+=2/13*(a12-b12)
            a24+=2/25*(price-a24);b24+=2/25*(a24-b24)
        run+=1;result[k]=(2*a12-b12)-(2*a24-b24)
    return result,np.array([run,a12,b12,a24,b24])

@njit
def extra_day(a,ex,bars,frame,adr,d10,d20,prior_hi,prior_lo,clock_events,market_fx,mac):
    n=(len(a)-3)//frame
    out=np.full((2*n,22),np.nan)
    last_break=-1;cursor=0
    hi=-np.inf;lo=np.inf;count=0
    run=0
    first_visit=np.full(2,-1,np.int64);outside=np.zeros(2,np.bool_);closed=np.zeros(2,np.bool_)
    for k in range(n):
        t=(k+1)*frame
        while cursor<len(clock_events) and clock_events[cursor]<=t:
            last_break=clock_events[cursor];cursor+=1
        for j in range(t-frame,t):
            if np.isfinite(a[j,0]):
                hi=max(hi,a[j,1]);lo=min(lo,a[j,2]);count+=1
        if not np.isfinite(bars[k,0]):
            run=0;first_visit[:]=-1;outside[:]=False
            continue
        price=bars[k,3]
        run+=1
        mid=(a[t-1,3]+a[t-1,7])/2;span=hi-lo
        for di in range(2):
            r=out[2*k+di];sd=1 if di==0 else -1
            e=-ex[1-di,t-1,1];mark=ex[di,t-1,1]
            r[0]=mid;r[1]=sd*math.log((sd*mark)/(sd*e))*1e4
            r[2]=1e4*math.log1p(.2*adr/mid) if adr>0 else np.nan
            r[3]=1e4*span/mid;r[4]=sd*(2*(price-lo)/span-1) if span>0 else 0.
            r[5]=1. if count==t else 0.
            if count==t:
                if adr>0:r[6]=span/adr
                if d10>0:r[7]=span/d10
                if d20>0:r[8]=span/d20
            level=prior_hi if di==0 else prior_lo
            if adr>0 and np.isfinite(level):r[9]=sd*(level-price)/adr
            step=.005 if market_fx else 25.
            r[10]=abs(price/step-np.rint(price/step))
            if last_break>=0:r[11]=(t-last_break)/5.
            r[12]=sd*mac[k]/adr if adr>0 else np.nan
            r[13]=0.;r[20]=prior_hi;r[21]=prior_lo
            if frame!=5 or closed[di] or not np.isfinite(r[9]) or run<4:continue
            dist=r[9];prev=sd*(level-bars[k-1,3])/adr
            if dist>.05:outside[di]=True
            visit=0<=dist<=.05 and prev>.05 and np.isfinite(mac[k-3])
            if not visit:continue
            if first_visit[di]<0:
                first_visit[di]=k;outside[di]=False;continue
            j=first_visit[di]
            if not outside[di] or k-j<4:continue
            v1=sd*(bars[j,3]-bars[j-3,3])/adr;v2=sd*(bars[k,3]-bars[k-3,3])/adr
            o1=sd*(mac[j]-mac[j-3])/adr;o2=sd*(mac[k]-mac[k-3])/adr
            r[13]=1.;r[14]=1. if o2>0 and o2>o1 and v2<v1 else 0.
            r[15]=v1;r[16]=v2;r[17]=o1;r[18]=o2
            r[19]=(k-j)*frame
            closed[di]=True
    return out
