"""Only decision prefixes before a call. Forward labels require the issued-call seal."""
import sys
import common as c
import numpy as np
import pandas as pd
from paths import extra_day,oscillator,settle_day,XCOL,YCOL
from rulers import build as rulers

def run(m,mode):
    assert mode in ("features","prior","forward") and m in c.MARKETS
    c.verify("INPUTS.json" if mode!="forward" else "FORECAST_LOCK.json")
    s=rulers(m).query("admitted").sort_values("date_id")
    if mode=="prior":s=s[s.year<=2017]
    if mode=="forward":s=s[s.year>=2018]
    tape=c.source.Tape(m)
    inc,_,rate,fee=c.source.numbers(m)
    stress=inc if m in c.source.FX else .125
    b=pd.read_parquet(c.bound(c.OLD,f"PARENTS_{m}_5.parquet"),columns=["date_id","t"])
    clocks={k:g.t.to_numpy(int) for k,g in b.groupby("date_id")}
    chunks={fr:[] for fr in c.FRAMES};stats={fr:np.zeros(5) for fr in c.FRAMES};last=-1
    for day in s.itertuples(index=False):
        a,ex=c.source.market_day(tape,day.open_minute,day.close_minute)
        for fr in c.FRAMES:
            bars=c.source.native(a,fr)
            if mode=="features":
                if last!=day.open_minute:stats[fr]=np.zeros(5)
                mac,stats[fr]=oscillator(bars,stats[fr])
                raw=extra_day(a,ex,bars,fr,day.adr,day.adr10,day.adr20,day.prior_hi,day.prior_lo,
                              clocks.get(day.date_id,np.empty(0,"int64")),m in c.source.FX,mac)
                f=pd.DataFrame(raw,columns=XCOL)
            else:
                f=pd.DataFrame(settle_day(a,ex,bars,fr,day.adr,inc,rate,fee,stress),columns=YCOL)
            n=len(f)//2
            f["date_id"]=np.int32(day.date_id);f["year"]=np.int16(day.year)
            f["t"]=np.repeat(np.arange(1,n+1,dtype=np.int16)*fr,2);f["side"]=np.tile(np.array([1,-1],dtype=np.int8),n)
            chunks[fr].append(f)
        last=day.close_minute
    paths=[]
    for fr in c.FRAMES:
        data=pd.concat(chunks[fr],ignore_index=True)
        name=f"{mode.upper()}_{m}_{fr}.parquet"
        assert not data.duplicated(["date_id","t","side"]).any() and data.year.max()<2022
        c.save_table(name,data);paths.append(name)
        print(mode,m,fr,len(data),flush=True)
    c.seal(f"{mode.upper()}_{m}.json",paths,tape=tape.receipt["archive_sha256"],
           max_decoded=tape.receipt["latest_decoded_normalized_minute"],mode=mode)

if __name__=="__main__":run(*sys.argv[1:])
