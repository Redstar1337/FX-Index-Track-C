"""Independent time-grid and integer-tick checks of the reported 2013–2017 facts."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from fact_check import ROOT, START, END, source, source_table, tape_before_2018


def verify_market(market):
    sessions=source_table(market)
    tape,_=tape_before_2018(market)
    out=pd.read_csv(ROOT/f"ACF_{market}.csv").query("period=='all'").set_index("frame")
    x=[];y=[];lasts=[]
    for day,s in sessions.iterrows():
        if not s.admitted:
            lasts.append(np.nan)
            continue
        ms=np.arange(int(s.open_minute),int(s.close_minute))*60000
        pos=tape.index.get_indexer(ms);ii=np.maximum(pos,0)
        ok=(pos>=0)&tape.valid[ii]
        if market not in source.FX:ok &= tape.x["ask_open"][ii]>tape.x["bid_open"][ii]
        quotes=(tape.x["bid_close"][ii]+tape.x["ask_close"][ii])/2
        quotes=np.where(ok,quotes,np.nan);lasts.append(quotes[-1])
        n=len(quotes)//5
        chunks=quotes[:5*n].reshape(n,5)
        close=pd.Series(chunks[:,-1]).where(np.isfinite(chunks).all(axis=1))
        r=np.log(close).diff()
        keep=r.notna()&r.shift().notna()
        x.extend(r.shift()[keep]);y.extend(r[keep])
    for fr,u,v in (("5m",pd.Series(x),pd.Series(y)),("1D",np.log(pd.Series(lasts)).diff().shift(),np.log(pd.Series(lasts)).diff())):
        mask=u.notna()&v.notna()
        assert int(mask.sum())==out.at[fr,"pairs"]
        np.testing.assert_allclose([u[mask].corr(v[mask]),u[mask].abs().corr(v[mask].abs())],
                                   out.loc[fr,["signed_lag1","absolute_lag1"]].to_numpy(float),atol=1e-10)
    mult=100000 if market in source.FX else 1000
    high=[int(np.rint(q*mult)) if np.isfinite(q) else None for q in sessions.high]
    low=[int(np.rint(q*mult)) if np.isfinite(q) else None for q in sessions.low]
    daily=[None if h is None or l is None else h-l for h,l in zip(high,low)]
    grouped=defaultdict(list)
    for i,t in enumerate(sessions.index):
        grouped[(pd.Timestamp(t)-pd.Timedelta(days=pd.Timestamp(t).weekday())).date()].append(i)
    weeks=pd.date_range(min(grouped),max(grouped),freq="7D")
    annual=[];wgood=[]
    for dt in weeks:
        ids=grouped.get(dt.date(),[])
        full=dt>=pd.Timestamp(START) and dt+pd.Timedelta(days=4)<=pd.Timestamp(END)
        wgood.append(full)
        if ids and full and all(sessions.admitted.iloc[i] and daily[i] is not None for i in ids):
            annual.append(max(high[i] for i in ids)-min(low[i] for i in ids))
        else:annual.append(None)
    results=pd.read_csv(ROOT/f"RANGES_{market}.csv").query("period=='all'").set_index("unit")
    for unit,vals,admit in (("day",daily,sessions.admitted.tolist()),("week",annual,wgood)):
        n=0;above=0
        for i in range(14,len(vals)):
            if not admit[i] or vals[i] is None or None in vals[i-14:i]:continue
            n+=1;above+=int(14*vals[i]>sum(vals[i-14:i]))
        assert (n,above)==(results.at[unit,"current_and_prior"],results.at[unit,"strictly_above"]),(market,unit,n,above)
    return dict(market=market,checked_return_clocks=["5m","1D"],checked_range_horizons=["day","week"])


if __name__=="__main__":
    checks=[verify_market(m) for m in source.MARKETS]
    source.save(ROOT/"FACT_VERIFICATION.json",{"status":"PASS","checks":checks,"latest_scored_session":END,
        "signed_and_absolute_return_checks":16,"integer_tick_range_denominators_and_exceedance_checks":8})
