"""Causal parent construction, deferred instructions, and separated historical payoffs."""
import sys
from math import ceil
import numpy as np
import pandas as pd
from numba import njit
import leg_sources as s
from leg_paths import route,EXEC_FIELDS,atlas_day,hindsight

WATCH_FIELDS=("t","d","k","bstart","blow","bhigh","stop_break","stop_fade","side","time_frac","left_min","cost",
    "vol60","ret1","ret3","ret12","recent_vol","overshoot","bar_size","candle_pos","risk_now","risk_cost",
    "session_disp","seen_range","block_eff","block_return","break_eff","spread","seen_coverage")
PRICE=["side","time_frac","left_min","cost","vol60","ret1","ret3","ret12","recent_vol","spread"]
MAG=["time_frac","left_min","cost","vol60","recent_vol","spread"]
STRUCT=PRICE+["overshoot","bar_size","candle_pos","risk_now","risk_cost","session_disp","seen_range","block_eff","block_return","break_eff","seen_coverage"]
MENUS={"price":PRICE,"magnitude":MAG,"structure":STRUCT}
HOLD_FEATURES=STRUCT+["held_pnl_r","held_fav_r","held_adv_r","risk_bps","route_id"]


@njit
def watch(b,ex,frame,inc,fee_rate,fee_fixed):
    out=np.empty((len(b)*2,len(WATCH_FIELDS)))
    total=0;bper=60//frame;last=ex.shape[1]-1
    counts=np.zeros(5,np.int64)
    # Preceding block and witnessed prefix of the following block, never its future suffix.
    for block in range(bper,len(b),bper):
        counts[0]+=1
        prev=b[block-bper:block]
        if not np.isfinite(prev[:,0]).all():
            counts[1]+=1;continue
        bl=np.min(prev[:,2]);bh=np.max(prev[:,1]);rng=bh-bl
        if rng<=0:continue
        travel=abs(prev[0,3]-prev[0,0])
        for j in range(1,len(prev)):travel+=abs(prev[j,3]-prev[j-1,3])
        bp=prev[-1,3]-prev[0,0]
        seen=np.zeros(2,np.bool_)
        for k in range(block,min(block+bper,len(b))):
            if not np.isfinite(b[k,0]):
                counts[2]+=1;break
            t=(k+1)*frame
            if t+1>=last:break
            close=b[k,3]
            direction=0 if close>bh else 1 if close<bl else -1
            if direction<0 or seen[direction]:continue
            seen[direction]=True
            sign=1 if direction==0 else -1
            boundary=bh if sign==1 else bl
            ss=ex[direction,k*frame:t,2].min()-inc
            ss_other=ex[1-direction,k*frame:t,2].min()-inc
            mid=b[k,6]
            estimated=-ex[1-direction,t-1,1]
            liq=ex[direction,t-1,1]
            cost=1e4*(estimated-liq+2*(fee_rate*mid+fee_fixed))/mid
            rr1=1e4*sign*np.log(close/b[k,0])
            rr3=1e4*sign*np.log(close/b[k-2,0]) if k>=2 and np.isfinite(b[k-2:k+1,0]).all() else np.nan
            rr12=1e4*sign*np.log(close/b[k-11,0]) if k>=11 and np.isfinite(b[k-11:k+1,0]).all() else np.nan
            rv=np.sqrt(np.mean((1e4*np.log(b[k-2:k+1,3]/b[k-2:k+1,0]))**2))
            risk=estimated-ss
            observed=b[:k+1,0]
            count=np.isfinite(observed).sum()
            first=np.where(np.isfinite(observed))[0][0]
            used=np.nanmax(b[:k+1,1])-np.nanmin(b[:k+1,2])
            span=b[k,1]-b[k,2]
            candle=(2*(close-b[k,2])/span-1)*sign if span>0 else 0.
            current=b[block:k+1]
            pathlen=abs(current[0,3]-current[0,0])
            for j in range(1,len(current)):pathlen+=abs(current[j,3]-current[j-1,3])
            values=(float(t),float(direction),float(k),float(block),bl,bh,ss,ss_other,float(sign),t/(last+1),float(last-t),cost,1e4*rng/mid,
                    rr1,rr3,rr12,rv,sign*(close-boundary)/rng,span/rng,candle,1e4*risk/mid,
                    risk/max(cost*mid/1e4,inc),sign*(close-b[first,0])/rng,used/rng,
                    abs(bp)/max(travel,inc),sign*bp/rng,sign*(close-current[0,0])/max(pathlen,inc),
                    1e4*(b[k,4]-close)/mid,count/(k+1))
            for j in range(len(values)):out[total,j]=values[j]
            total+=1;counts[3+direction]+=1
    return out[:total],counts


@njit
def wait_plan(b,ex,frame,inc,w):
    t=int(w[0]);direction=int(w[1]);k=int(w[2]);sign=1 if direction==0 else -1
    edge=w[5] if sign==1 else w[4];other=w[4] if sign==1 else w[5]
    first=-1;deadline=min(t+60,ex.shape[1]-1)
    for j in range(k+1,len(b)):
        tm=(j+1)*frame
        if tm>deadline or tm+1>=ex.shape[1]-1:break
        if not np.isfinite(b[j,0]):return -2,np.nan,ex.shape[1]-1,first
        if sign*(b[j,3]-other)<0:return -1,np.nan,tm,first
        if first>=0 and sign*(b[j,3]-edge)>0:
            ss=ex[direction,first*frame:tm,2].min()-inc
            return tm,ss,tm+1,first
        if first<0 and ((sign==1 and b[j,2]<=edge) or (sign==-1 and b[j,1]>=edge)):
            first=j
    return -1,np.nan,deadline,first


@njit
def plans(b,ex,frame,adr,inc,rate,fee,stress,watchlist):
    n=len(watchlist)
    values=np.empty((n,3,len(EXEC_FIELDS)));hits=np.empty((n,3,5,10))
    refs=np.empty((n,3,4))
    for i in range(n):
        w=watchlist[i]
        t=int(w[0]);direction=int(w[1]);sign=1 if direction==0 else -1
        wt,ws,release,touch=wait_plan(b,ex,frame,inc,w)
        for arm in range(3):
            side=direction if arm!=1 else 1-direction
            sd=1 if side==0 else -1
            dt=wt if arm==2 else t
            stop=ws if arm==2 else w[6+arm]
            rel=release if arm==2 else t+1
            values[i,arm],hits[i,arm]=route(ex[side],sd,dt,stop,t,rel,frame,adr,inc,rate,fee,stress)
            refs[i,arm]=np.array([dt,sd,touch if arm==2 else -1,stop])
    return values,hits,refs


def frame_output(w,row,frame):
    f=pd.DataFrame(w,columns=WATCH_FIELDS)
    f["decision"]=f.t.astype("int64")+row.open_minute
    f["pid"]=f.decision*2+f.d.astype("int64")
    for k in ("date_id","year","open_minute","close_minute","adr","strict","bid_only"):f[k]=getattr(row,k)
    return f


def label_output(w,raw,hits,refs,row):
    n=len(w);idx=np.arange(n*3)
    f=pd.DataFrame(raw.reshape(-1,len(EXEC_FIELDS)),columns=EXEC_FIELDS)
    f["route_id"]=idx%3
    f["pid"]=np.repeat(((w[:,0]+row.open_minute)*2+w[:,1]).astype("int64"),3)
    f["decision"]=np.repeat(w[:,0].astype("int64")+row.open_minute,3)
    f["date_id"]=row.date_id;f["year"]=row.year
    ref=refs.reshape(-1,4)
    f["action_decision_i"]=ref[:,0];f["side"]=ref[:,1].astype("int8");f["touch_bar_i"]=ref[:,2]
    f["adr"]=row.adr;f["bid_only"]=row.bid_only;f["strict"]=row.strict;f["open_minute"]=row.open_minute
    for j,tag in enumerate(("010","020","025","030","050")):
        for v,name in enumerate(("first_","prior_adverse_","through_adverse_","close_eff_","clean_lo_","clean_hi_",
                                 "clean_first_","clean_eff_","clean_worst_adverse_","clean_least_adverse_")):
            f[name+tag]=hits[:,:,j,v].ravel()
    return f


def build(market,phase):
    s.verify("DESIGN_SEAL.json")
    if phase=="settle":s.verify("FORWARD_LOCK.json")
    tape=s.Tape(market)
    days=s.schedule(market)
    inc,_,rate,fee=s.numbers(market);stress=inc if market in s.FX else .125
    parent={fr:[] for fr in s.FRAMES};labels={fr:[] for fr in s.FRAMES}
    atlas=[];legs=[];coverage=[]
    for row in days.itertuples(index=False):
        if not row.admitted or (phase=="settle" and row.year<2018):continue
        a,ex=s.market_day(tape,row.open_minute,row.close_minute)
        # Pre-scoring phase uses all causal inputs but reads path outcomes only on earlier dates.
        scoring=(phase=="settle" or row.year<2018)
        if scoring:
            for typ,scale in [("primary",row.adr)]+([("bid_only",row.bid_only)] if market=="GBPUSD" else []):
                if np.isfinite(scale):
                    arr=hindsight((a[:,3]+a[:,7])/2,scale)
                    if len(arr):
                        tab=pd.DataFrame(arr,columns=["start_i","end_i","side","size_px","confirmed","known_i"])
                        tab["date_id"]=row.date_id;tab["year"]=row.year;tab["ruler"]=typ;tab["scale"]=scale
                        legs.append(tab)
        for fr in s.FRAMES:
            b=s.native(a,fr)
            w,counts=watch(b,ex,fr,inc,rate,fee)
            if phase=="inputs":
                coverage.append(dict(date_id=row.date_id,year=row.year,frame=fr,minutes=len(a),valid_minutes=int(np.isfinite(a[:,0]).sum()),
                    blocks=int(counts[0]),prior_missing=int(counts[1]),prefix_gap=int(counts[2]),longs=int(counts[3]),shorts=int(counts[4]),
                    scheduled_bars=len(b),known_bars=int(np.isfinite(b[:,0]).sum())))
                if len(w):parent[fr].append(frame_output(w,row,fr))
            if scoring:
                for typ,scale in [("primary",row.adr)]+([("bid_only",row.bid_only)] if market=="GBPUSD" else []):
                    aa=atlas_day(ex,b,fr,scale,inc)
                    for direc,info in enumerate(aa):
                        record=dict(date_id=row.date_id,year=row.year,frame=fr,side=1 if direc==0 else -1,ruler=typ,scale=scale)
                        for k,name in enumerate(["eligible","observed","missing_entry","clear_fill","censored"]+
                            [l+tag for l in ("def","poss","clean_def","clean_poss") for tag in ("010","020","025","030","050")]):record[name]=int(info[k])
                        atlas.append(record)
                if len(w):
                    trace_scale=row.adr if np.isfinite(row.adr) else row.bid_only
                    v,h,ref=plans(b,ex,fr,trace_scale,inc,rate,fee,stress,w)
                    labels[fr].append(label_output(w,v,h,ref,row))
    files=[]
    period="PRIOR" if phase=="inputs" else "FORWARD"
    for fr in s.FRAMES:
        if phase=="inputs":
            p=f"PARENTS_{market}_{fr}.parquet";s.save_frame(s.ROOT/p,pd.concat(parent[fr],ignore_index=True));files.append(p)
        p=f"{period}_{market}_{fr}.parquet";s.save_frame(s.ROOT/p,pd.concat(labels[fr],ignore_index=True));files.append(p)
    if phase=="inputs":
        for nm,df in (("SESSIONS",days),("CLOCKS",pd.DataFrame(coverage))):
            p=f"{nm}_{market}.parquet";s.save_frame(s.ROOT/p,df);files.append(p)
    for nm,df in (("ATLAS",pd.DataFrame(atlas)),("LEGS",pd.concat(legs,ignore_index=True) if legs else pd.DataFrame())):
        p=f"{period}_{nm}_{market}.parquet";s.save_frame(s.ROOT/p,df);files.append(p)
    s.seal(f"{period}_SEAL_{market}.json",files,{"tape":tape.receipt["archive_sha256"],
        "max_decoded_minute":tape.receipt["latest_decoded_normalized_minute"],
        "source":{n:s.digest(s.ROOT/n) for n in ("leg_sources.py","leg_paths.py","leg_watch.py")}})
    print(market,period,"finished",sum(map(len,labels[5])),sum(map(len,labels[15])),flush=True)


if __name__=="__main__":
    build(sys.argv[2],sys.argv[1])
