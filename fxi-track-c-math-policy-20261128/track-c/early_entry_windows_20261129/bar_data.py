"""Build every causal decision and settle stages only against their own release."""
import sys
import common as c
import numpy as np
import pandas as pd
from numba import njit
from leg_paths import route

PRICE = ["side", "time_frac", "left_min", "spread_bps", "cost_bps", "adr_bps",
         "return15", "return60", "vol15", "vol60"]
EXTRA = ["bar_return", "bar_location", "risk_bps", "risk_cost", "range_adr", "session_displacement",
         "coverage", "eff15", "eff60", "compression", "location60", "old_same_break"]
FEATURES = PRICE + EXTRA
LABELS = ["status","reason","entry_i","exit_i","entry_px","stop_px","exit_px","risk_px","net","stress","net_r",
          "mid_gross","sided_gross","standing_low","standing_high","held","held_now","held_one","held_now_i",
          "held_one_i","held_pnl_r","held_fav_r","held_adv_r"]
for tag in (20,25,30):
    LABELS += [f"lo{tag}", f"hi{tag}", f"first{tag}"]


@njit
def recent(a, t, window, sign, inc):
    if t < window:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    start = t-window
    previous = (a[start,0] + a[start,4])/2
    origin = previous
    travel = 0.
    squares = 0.
    high = -np.inf
    low = np.inf
    for j in range(start, t):
        if not np.isfinite(a[j,0]):
            return np.nan, np.nan, np.nan, np.nan, np.nan
        mid = (a[j,3]+a[j,7])/2
        ret = 1e4*np.log(mid/previous)
        squares += ret*ret
        travel += abs(mid-previous)
        high = max(high,a[j,1]); low = min(low,a[j,2])
        previous = mid
    return (sign*1e4*np.log(previous/origin), np.sqrt(squares/window),
            sign*(previous-origin)/max(inc,travel), high-low,
            sign*(2*(a[t-1,3]-low)/max(high-low,inc)-1))


@njit
def feature_day(a, ex, bars, frame, adr, inc, rate, fixed):
    n = (len(a)-3)//frame
    out = np.full((2*n, 24), np.nan)
    obs = 0
    high = -np.inf
    low = np.inf
    first = np.nan
    for k in range(n):
        t = (k+1)*frame
        for j in range(k*frame,t):
            if np.isfinite(a[j,0]):
                if obs==0: first=(a[j,0]+a[j,4])/2
                obs+=1; high=max(high,a[j,1]);low=min(low,a[j,2])
        for di in range(2):
            row = out[k*2+di]
            sign = 1 if di==0 else -1
            row[0]=t;row[1]=sign;row[2]=0.
            if not np.isfinite(bars[k,0]): continue
            row[2]=1.
            x=ex[di];mid=(a[t-1,3]+a[t-1,7])/2
            stop=np.min(x[t-frame:t,2])-inc
            expected_entry=-ex[1-di,t-1,1]
            spread=expected_entry-x[t-1,1]
            cost=spread+2*(rate*mid+fixed)
            r15,v15,e15,h15,_=recent(a,t,15,sign,inc)
            r60,v60,e60,h60,l60=recent(a,t,60,sign,inc)
            span=bars[k,1]-bars[k,2]
            fields=(t/len(a),float(len(a)-1-t),1e4*spread/mid,1e4*cost/mid,1e4*adr/mid,
                    r15,r60,v15,v60,sign*1e4*np.log(bars[k,3]/bars[k,0]),
                    sign*(2*(bars[k,3]-bars[k,2])/span-1) if span>0 else 0.,
                    1e4*(expected_entry-stop)/mid,(expected_entry-stop)/max(inc,cost),
                    (high-low)/adr if adr>0 else np.nan,sign*(mid-first)/adr if adr>0 else np.nan,
                    obs/t,e15,e60,h15/max(inc,h60) if np.isfinite(h60) else np.nan,l60,stop)
            for j in range(len(fields)): row[j+3]=fields[j]
    return out


@njit
def outcome_day(a, ex, bars, frame, adr, inc, rate, fixed, stress):
    n = (len(a)-3)//frame
    out = np.full((2*n,32),np.nan)
    for k in range(n):
        t=(k+1)*frame
        for di in range(2):
            z=out[2*k+di]
            z[0]=-1
            if not np.isfinite(bars[k,0]):continue
            sign=1 if di==0 else -1
            ss=np.min(ex[di,t-frame:t,2])-inc
            v,h=route(ex[di],sign,t,ss,t,t+1,frame,adr,inc,rate,fixed,stress)
            midgross=np.nan
            if v[0]==1:
                i=int(v[1]);e=int(v[2])
                midgross=1e4*sign*((a[e,0]+a[e,4])-(a[i,0]+a[i,4]))/(2*v[4])
            elif v[0]==0:midgross=0.
            values=(v[0],v[3],v[1],v[2],v[4],v[5],v[7],v[6],v[8],v[10],v[11],midgross,
                    v[9],v[12],v[13],v[16],v[17],v[18],v[31],v[32],v[19],v[20],v[21])
            for j in range(len(values)):z[j]=values[j]
            if np.isfinite(adr):
                for j in range(3):
                    base=23+3*j
                    if v[0]==0:z[base]=0.;z[base+1]=0.
                    elif v[0]==1 or v[0]==2:
                        z[base]=h[j+1,4];z[base+1]=h[j+1,5];z[base+2]=h[j+1,6]
                    else:z[base]=0.;z[base+1]=1.
    return out


def build(market, mode):
    assert market in c.MARKETS and mode in ("features", "prior", "forward")
    if mode == "forward":
        c.verify("FORWARD_LOCK.json")
    else:
        c.verify("INPUTS.json")
    tape=c.old.Tape(market)
    phase_days = c.roster(market)
    if mode=="prior": phase_days=phase_days[phase_days.year<=2017]
    if mode=="forward": phase_days=phase_days[phase_days.year>=2018]
    inc, _, rate, fixed = c.old.numbers(market)
    stress = inc if market in c.old.FX else .125
    files=[]
    for frame in c.FRAMES:
        chunks=[]
        for day in phase_days.itertuples(index=False):
            a,ex=c.old.market_day(tape,day.open_minute,day.close_minute)
            bars=c.old.native(a,frame)
            if mode=="features":
                raw=feature_day(a,ex,bars,frame,day.adr,inc,rate,fixed)
                columns=["t","side","seen"]+PRICE[1:]+EXTRA[:-1]+["original_stop_signed"]
                tab=pd.DataFrame(raw,columns=columns)
                tab["adr"]=day.adr
            else:
                raw=outcome_day(a,ex,bars,frame,day.adr,inc,rate,fixed,stress)
                tab=pd.DataFrame(raw,columns=LABELS)
                tab["t"]=np.repeat(np.arange(1,1+len(tab)//2)*frame,2)
                tab["side"]=np.tile([1,-1],len(tab)//2)
            tab["date_id"]=np.int32(day.date_id);tab["year"]=np.int16(day.year)
            tab["t"]=tab.t.astype("int16");tab["side"]=tab.side.astype("int8")
            if mode=="features":tab["seen"]=tab.seen.astype(bool)
            else:tab["status"]=tab.status.astype("int8")
            chunks.append(tab)
        result=pd.concat(chunks,ignore_index=True)
        if mode=="features":
            parents=pd.read_parquet(c.bound(f"PARENTS_{market}_{frame}.parquet"),columns=c.KEY)
            result["old_same_break"]=pd.MultiIndex.from_frame(result[c.KEY]).isin(pd.MultiIndex.from_frame(parents))
            assert result.old_same_break.sum()==len(parents)
            for k in FEATURES:
                if k not in ("side","old_same_break"): result[k]=result[k].astype("float32")
        filename=f"{mode.upper()}_{market}_{frame}.parquet"
        assert not result.duplicated(c.KEY).any()
        c.save_frame(c.ROOT/filename,result)
        files.append(filename)
        print(market,mode,frame,len(result),flush=True)
    c.seal(f"{mode.upper()}_SEAL_{market}.json",files,max_decoded_minute=tape.receipt["latest_decoded_normalized_minute"],
           tape_sha256=tape.receipt["archive_sha256"],phase=mode,code=c.digest(c.ROOT/"bar_data.py"))


if __name__=="__main__":
    build(*sys.argv[1:])
