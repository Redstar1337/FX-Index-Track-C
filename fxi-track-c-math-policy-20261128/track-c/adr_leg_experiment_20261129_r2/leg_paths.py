"""Chronological, signed-side path and protected execution mechanics."""
import numpy as np
from numba import njit

# In ex, 0=open, 1=close, 2/3=possible/guaranteed low, 4/5=guaranteed/possible high, 6=entry.
# Both long and short use signed coordinates: favorable means larger.
EXEC_FIELDS=("status","entry_i","release_i","reason","entry_px","stop_px","risk_px","exit_px","net","gross","stress","net_r",
             "standing_lo","standing_hi","free60","free_eod","held","held_now","held_one","held_pnl_r","held_fav_r",
             "held_adv_r","mfe_lo","mfe_hi","mfe_censored","mae_px","peak_eff","peak_age","cash_age",
             "common60_mfe","common60_complete","exit_now_i","exit_one_i","fill_known")
# status 0 known nonfill/expired, 1 priced fill, 2 filled exit unknown, 3 unknown entry, 4 unknown pending.
# reason 0 expiry, 1 stop not clear at entry, 2 stop gap, 3 stop after completed minute, 4 flatten, 5 missing.

@njit
def pnl(entry_signed,exit_signed,sign,fee_rate,fee_fixed):
    e=sign*entry_signed;x=sign*exit_signed
    return 1e4*(exit_signed-entry_signed-fee_rate*(e+x)-2*fee_fixed)/e


@njit
def booked(x,entry,ss,end):
    if end<entry or end>=len(x):return np.nan,-1,5
    for j in range(entry,end+1):
        q=x[j,0]
        if not np.isfinite(q):return np.nan,-1,5
        if q<=ss:return q,j,2
        if j==end:return q,j,4
        if x[j,2]<=ss:
            return x[j+1,0],j+1,3 if np.isfinite(x[j+1,0]) else 5
    return np.nan,-1,5


@njit
def standing(x,entry,ss,end):
    worst=np.inf;best=-np.inf
    for j in range(entry,end+1):
        op=x[j,0]
        if not np.isfinite(op):return np.nan,np.nan
        if op<=ss or j==end:
            worst=min(worst,op);best=max(best,op)
            return worst,best
        if x[j,2]<=ss:
            worst=min(worst,x[j,2]);best=max(best,ss)
            if x[j,3]<=ss:return worst,best
    return np.nan,np.nan


@njit
def excursion(x,entry,ss,end,levels):
    se=x[entry,6]
    lo=0.;hi=0.;mae=0.;peak=0.;eff=0.;peak_age=0.
    travel=0.;last=x[entry,0];origin=last;certain=True;censored=False
    hits=np.full(len(levels),-1,np.int64)
    adv_before=np.full(len(levels),np.nan)
    adv_through=np.full(len(levels),np.nan)
    close_eff=np.full(len(levels),np.nan)
    for j in range(entry,end+1):
        op=x[j,0]
        if not np.isfinite(op):
            hi=np.inf;censored=True;break
        if op<=ss:break
        if certain:
            lo=max(lo,op-se)
            for k in range(len(levels)):
                if hits[k]<0 and op-se>=levels[k]:
                    hits[k]=j;adv_before[k]=mae;adv_through[k]=mae
        hi=max(hi,op-se)
        if j==end:break
        can_fail=x[j,2]<=ss
        must_fail=x[j,3]<=ss
        hi=max(hi,x[j,5]-se)
        if certain and not can_fail:
            lo=max(lo,x[j,4]-se)
            new_mae=max(mae,se-x[j,2])
            travel+=abs(x[j,1]-last);last=x[j,1]
            if last-se>peak:
                peak=last-se;eff=(last-origin)/max(travel,1e-12);peak_age=j-entry+1
            for k in range(len(levels)):
                if hits[k]<0 and x[j,4]-se>=levels[k]:
                    hits[k]=j;adv_before[k]=max(mae,se-op);adv_through[k]=new_mae
                if np.isnan(close_eff[k]) and last-se>=levels[k]:
                    close_eff[k]=(last-origin)/max(travel,1e-12)
            mae=new_mae
        elif certain:
            mae=max(mae,se-op)
        if can_fail:certain=False
        if must_fail:break
    return lo,hi,censored,mae,eff,peak_age,hits,adv_before,adv_through,close_eff


@njit
def clean_path(x,entry,ss,end,levels):
    # Clean first midpoint-side CLOSE passage, separately from an intraminute high/low touch.
    out=np.zeros((len(levels),6));out[:,2:]=np.nan
    se=x[entry,6];liquid=x[entry,0];previous=liquid;travel=0.
    worst=0.;least=0.;certain=True
    for j in range(entry,end):
        op=x[j,0]
        if not np.isfinite(op):
            for k in range(len(levels)):
                if np.isnan(out[k,2]) and least<=.5*levels[k]:out[k,1]=1.
            break
        if op<=ss or x[j,3]<=ss:break
        if x[j,2]<=ss:certain=False
        worst=max(worst,se-x[j,2]);least=max(least,se-x[j,3])
        close=x[j,1];travel+=abs(close-previous);previous=close
        efficiency=(close-liquid)/max(travel,1e-12)
        for k in range(len(levels)):
            if np.isnan(out[k,2]) and close-se>=levels[k]:
                out[k,2]=j;out[k,3]=efficiency;out[k,4]=worst;out[k,5]=least
                out[k,0]=certain and efficiency>=.5 and worst<=.5*levels[k]
                out[k,1]=efficiency>=.5 and least<=.5*levels[k]
    return out


@njit
def route(x,sign,decision,ss,origin,wait_end,frame,adr,increment,fee_rate,fee_fixed,stress_increment):
    flat=len(x)-1
    v=np.full(34,np.nan)
    h=np.full((5,10),np.nan)
    v[0]=0;v[2]=wait_end;v[3]=0;v[33]=1
    if decision<0 or decision+1>=flat:
        if decision==-2:
            v[0]=4;v[2]=flat;v[3]=5;v[33]=0
        else:
            v[8:11]=0.;v[12:16]=0.;v[17:19]=0.;v[22:24]=0.
        return v,h
    entry=decision+1
    v[1]=entry;v[5]=sign*ss
    latency_known=np.isfinite(x[decision,0])
    latency_failed=latency_known and x[decision,2]<=ss
    opening_failed=np.isfinite(x[entry,0]) and x[entry,0]<=ss
    if latency_failed or opening_failed:
        v[2]=entry;v[3]=(6 if x[decision,3]<=ss else 7) if latency_failed else 1
        v[8:11]=0.;v[12:16]=0.;v[17:19]=0.;v[22:24]=0.
        return v,h
    if not latency_known or not np.isfinite(x[entry,0]):
        v[0]=3;v[2]=flat;v[3]=5;v[33]=0
        return v,h
    se=x[entry,6]
    e=se*sign;risk=se-ss
    v[4]=e;v[6]=risk
    mark,end,why=booked(x,entry,ss,flat)
    v[0]=1 if np.isfinite(mark) else 2
    v[2]=end if np.isfinite(mark) else flat
    v[3]=why;v[7]=mark*sign
    if np.isfinite(mark):
        v[8]=pnl(se,mark,sign,fee_rate,fee_fixed)
        v[9]=1e4*(mark-se)/e
        v[10]=pnl(se+stress_increment,mark-stress_increment,sign,fee_rate,fee_fixed)
        v[11]=v[8]*e/1e4/risk;v[28]=end-entry
    low,high=standing(x,entry,ss,flat)
    v[12]=pnl(se,low,sign,fee_rate,fee_fixed);v[13]=pnl(se,high,sign,fee_rate,fee_fixed)
    common=min(origin+60,flat)
    if entry<=common:
        v[14]=pnl(se,x[common,0],sign,fee_rate,fee_fixed)
        top=0.;complete=True
        for j in range(entry,common+1):
            if not np.isfinite(x[j,0]):complete=False;break
            top=max(top,(x[j,0] if j==common else x[j,4])-se)
        v[29]=top;v[30]=complete
    else:
        # The order had no attainable exposure before the common absolute endpoint.
        v[14]=0.
    v[15]=pnl(se,x[flat,0],sign,fee_rate,fee_fixed)
    hold=decision+2*frame
    if hold+1<flat:
        now,nt,_=booked(x,entry,ss,hold+1)
        one,ot,_=booked(x,entry,ss,min(hold+frame+1,flat))
        v[17]=pnl(se,now,sign,fee_rate,fee_fixed);v[18]=pnl(se,one,sign,fee_rate,fee_fixed)
        v[31]=nt;v[32]=ot
        alive=True
        for j in range(entry,hold):
            if not np.isfinite(x[j,0]) or x[j,2]<=ss:alive=False;break
        v[16]=alive
        if alive:
            v[19]=(x[hold-1,1]-se)/risk
            v[20]=max(0.,np.max(x[entry:hold,4])-se)/risk
            v[21]=max(0.,se-np.min(x[entry:hold,2]))/risk
    else:
        v[16]=0;v[17]=v[8];v[18]=v[8];v[31]=v[2];v[32]=v[2]
    levels=np.array([.1,.2,.25,.3,.5])*adr
    lo,hi,gap,mae,eff,age,hit,before,through,ce=excursion(x,entry,ss,flat,levels)
    v[22]=lo;v[23]=hi;v[24]=gap;v[25]=mae;v[26]=eff;v[27]=age
    for k in range(5):
        h[k,0]=hit[k];h[k,1]=before[k];h[k,2]=through[k];h[k,3]=ce[k]
    h[:,4:]=clean_path(x,entry,ss,flat,levels)
    return v,h


@njit
def atlas_day(ex,bars,frame,scale,inc):
    # rows by side, counts include every completed decision with enough time.
    # columns: eligible clock, observed bar, known gaps at entry, clear fill, unknown bound,
    # then certified and possible opportunities at each of five fixed distances.
    counts=np.zeros((2,25),np.int64)
    flat=ex.shape[1]-1
    levels=np.array([.1,.2,.25,.3,.5])*scale
    for k in range(len(bars)):
        t=(k+1)*frame
        if t+1>=flat:continue
        for direction in range(2):
            counts[direction,0]+=1
            if not np.isfinite(bars[k,0]):continue
            counts[direction,1]+=1
            x=ex[direction]
            ss=x[k*frame:t,2].min()-inc
            if (np.isfinite(x[t,0]) and x[t,2]<=ss) or (np.isfinite(x[t+1,0]) and x[t+1,0]<=ss):continue
            if not np.isfinite(x[t,0]) or not np.isfinite(x[t+1,0]):
                counts[direction,2]+=1;continue
            counts[direction,3]+=1
            if not np.isfinite(scale):continue
            lo,hi,gap,_,_,_,_,_,_,_=excursion(x,t+1,ss,flat,levels)
            clean=clean_path(x,t+1,ss,flat,levels)
            if gap:counts[direction,4]+=1
            for j in range(5):
                counts[direction,5+j]+=int(lo>=levels[j])
                counts[direction,10+j]+=int(hi>=levels[j])
                counts[direction,15+j]+=int(clean[j,0])
                counts[direction,20+j]+=int(clean[j,1])
    return counts


@njit
def hindsight(mid,scale):
    rows=np.empty((len(mid)+2,6))
    count=0
    if not np.isfinite(scale):return rows[:0]
    flip=.1*scale
    low=0.;high=0.;li=-1;hi=-1;start=-1;level=0.;trend=0
    for i in range(len(mid)+1):
        cur=mid[i] if i<len(mid) else np.nan
        if not np.isfinite(cur):
            if trend!=0:
                e=hi if trend==1 else li
                v=high if trend==1 else low
                rows[count]=np.array([start,e,trend,abs(v-level),0,i]);count+=1
            trend=0;li=-1;hi=-1
            continue
        if li<0:
            li=i;hi=i;low=cur;high=cur;continue
        if trend==0:
            if cur<low:low=cur;li=i
            if cur>high:high=cur;hi=i
            if cur-low>=flip:
                trend=1;start=li;level=low;high=cur;hi=i
            elif high-cur>=flip:
                trend=-1;start=hi;level=high;low=cur;li=i
        elif trend==1:
            if cur>=high:high=cur;hi=i
            elif high-cur>=flip:
                rows[count]=np.array([start,hi,1,high-level,1,i]);count+=1
                trend=-1;start=hi;level=high;low=cur;li=i
        else:
            if cur<=low:low=cur;li=i
            elif cur-low>=flip:
                rows[count]=np.array([start,li,-1,level-low,1,i]);count+=1
                trend=1;start=li;level=low;high=cur;hi=i
    return rows[:count]
