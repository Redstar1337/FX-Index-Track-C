"""Descriptive 2013–2017 return dependence and lagged range exceedances."""
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "adr_leg_experiment_20261129_r2"
sys.path.insert(0, str(PREVIOUS))
import leg_sources as source
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

FRAMES = (1, 3, 5, 15, 30, 60, 120, 240)
START = "2013-01-01"
END = "2017-12-31"
END_MS = int(pd.Timestamp("2018-01-01", tz="UTC").timestamp()) * 1000
RESERVE_MS = int(pd.Timestamp("2022-01-01", tz="UTC").timestamp()) * 1000


def tape_before_2018(market):
    manifest_path = ROOT.parent / "multi_market_ew" / "SOURCES.json"
    archives = source.load(manifest_path)["archives"]
    ref = archives[market]
    assert source.digest(ref["archive"]) == ref["sha256"]
    assert source.digest(ref["manifest"]) == ref["manifest_sha256"]
    file = pq.ParquetFile(ref["archive"])
    idx = file.schema.names.index("minute_ms")
    start_ms = int(pd.Timestamp(START, tz="UTC").timestamp()) * 1000
    groups = []
    for i in range(file.num_row_groups):
        info = file.metadata.row_group(i).column(idx).statistics
        if info.max >= start_ms and info.min < END_MS:
            assert info.max < RESERVE_MS
            groups.append(i)
    table = file.read_row_groups(groups, use_threads=False)
    stamp = table["minute_ms"]
    table = table.filter(pc.and_(pc.greater_equal(stamp,start_ms), pc.less(stamp,END_MS)))
    data = table.to_pandas().set_index("minute_ms", verify_integrity=True)
    p = {k:data[k].to_numpy() for k in data}
    valid = (p["bid_open"]<=p["ask_open"]) & (p["bid_close"]<=p["ask_close"])
    for side in ("bid", "ask"):
        o,h,l,k = (p[f"{side}_{name}"] for name in ("open","high","low","close"))
        valid &= (l>0)&(l<=np.minimum(o,k))&(h>=np.maximum(o,k))&np.isfinite(h)
    if market in source.FX:
        ts = data.index.to_numpy()
        valid &= ~p["same_ms_price_conflict"] & (p["open_ms"]>=ts) & (p["open_ms"]<ts+60000)
    else:
        valid &= (p["bid_volume"]>0)&(p["ask_volume"]>0)
    assert data.index.is_monotonic_increasing and data.index.max()<END_MS
    return SimpleNamespace(market=market, x=p, index=data.index, valid=valid), ref


def source_table(market):
    bound = source.load(PREVIOUS/"SOURCES.json")
    paths = source.source_files(market)
    for p in paths:
        assert source.digest(p)==bound[str(p)],p
    sfile = PREVIOUS/f"SESSIONS_{market}.parquet"
    assert source.digest(sfile)==source.load(PREVIOUS/"DELIVERY.json")["files"][sfile.name]
    sessions = pd.read_parquet(sfile, filters=[("session","<=",END)]).set_index("session")
    path=paths[2] if market in source.FX else paths[0]
    raw=pd.read_parquet(path,filters=[("session","<=",END)]).set_index("session")
    if market in source.FX:
        raw=raw[raw.calendar_status.ne("documented_closed")]
        use_hour=raw.verified_h1_range.notna()
        high=raw.day_high.where(~use_hour,raw.bid_h1_high)
        low=raw.day_low.where(~use_hour,raw.bid_h1_low)
        rng=raw.reconciled_range
    else:
        raw=raw[raw.state.eq("scheduled")]
        use_hour=(raw.candidate_h1_m1_range_unqualified.notna() if market=="USTech"
                  else pd.Series(False,index=raw.index))
        high=raw.m1_bid_high_ticks.where(~use_hour,raw.candidate_bid_high_ticks)/1000
        low=raw.m1_bid_low_ticks.where(~use_hour,raw.candidate_bid_low_ticks)/1000
        rng=raw.cash_range_h1_m1_qualified
    out=sessions.loc[raw.index].copy()
    out["high"]=high.where(rng.notna());out["low"]=low.where(rng.notna());out["range"]=rng
    np.testing.assert_allclose(out.high-out.low,rng,atol=1e-10,rtol=0,equal_nan=True)
    np.testing.assert_allclose(rng.shift().rolling(14,min_periods=14).mean(),out.adr,atol=1e-10,rtol=0,equal_nan=True)
    return out


def moments(x,y):
    valid=np.isfinite(x)&np.isfinite(y)
    a=x[valid];b=y[valid];q=np.abs(a);z=np.abs(b)
    moving=(a!=0)&(b!=0)
    return np.array([len(a),a.sum(),b.sum(),np.dot(a,a),np.dot(b,b),np.dot(a,b),q.sum(),z.sum(),
                     np.dot(q,z),moving.sum(),np.sum((a*b>0)&moving)],dtype=float)


def pack(v):
    n,a,b,aa,bb,ab,q,z,qz,moves,agree=v
    def corr(sx,sy,xy):
        if n<2:return np.nan
        denom=np.sqrt(max(0,aa-sx*sx/n)*max(0,bb-sy*sy/n))
        return (xy-sx*sy/n)/denom if denom else np.nan
    return dict(pairs=int(n),signed_lag1=corr(a,b,ab),absolute_lag1=corr(q,z,qz),
                nonzero_pairs=int(moves),direction_agreement=agree/moves if moves else np.nan)


def range_row(market, unit, year, today, mean, eligible):
    eligible=eligible.astype(bool); q=eligible&today.notna()&mean.notna()&(mean>0)
    ratio=today[q]/mean[q]
    # One ten-billionth of a price-range unit resolves floating-point equality at published tick precision.
    above=(today[q]-mean[q])>1e-10
    return dict(market=market,unit=unit,period=year,eligible=int(eligible.sum()),
        prior14_known=int((eligible&mean.notna()).sum()),current_and_prior=int(q.sum()),strictly_above=int(above.sum()),
        exceedance_rate=above.mean() if len(above) else np.nan,median_ratio=ratio.median(),
        p90_ratio=ratio.quantile(.90),max_ratio=ratio.max())


def ranges(market, table):
    dates=pd.to_datetime(table.index)
    week=dates+pd.to_timedelta(4-dates.weekday,unit="D")
    grid=table.assign(week=week,qualified=table.admitted&table["range"].notna())
    w=grid.groupby("week").agg(high=("high","max"),low=("low","min"),complete=("qualified","all"))
    w=w.reindex(pd.date_range(week.min(),week.max(),freq="W-FRI"))
    full=(w.index-pd.Timedelta(4,"D")>=pd.Timestamp(START))&(w.index<=pd.Timestamp(END))
    w["actual"]=(w.high-w.low).where(w.complete.eq(True)&full)
    w["average"]=w.actual.shift(1).rolling(14,min_periods=14).mean()
    spans=[]
    for name,actual,lag,admit,yrs in (("day",table["range"],table.adr,table.admitted,dates.year),
        ("week",w.actual,w.average,pd.Series(full,index=w.index),w.index.year)):
        for label in ["all",*range(2013,2018)]:
            mask=admit if label=="all" else admit&(yrs==label)
            spans.append(range_row(market,name,label,actual,lag,mask))
    return spans


def run(market):
    table=source_table(market)
    tape,archive=tape_before_2018(market)
    accum={(year,fr):np.zeros(11) for year in range(2013,2018) for fr in (*FRAMES,1440)}
    dclose=pd.Series(np.nan,index=table.index)
    for day,row in table[table.admitted].iterrows():
        a,_=source.market_day(tape,int(row.open_minute),int(row.close_minute))
        if not len(a):continue
        mid=(a[:,3]+a[:,7])/2
        dclose.loc[day]=mid[-1]
        year=int(day[:4])
        for fr in FRAMES:
            nb=len(mid)//fr
            if nb<3:continue
            box=mid[:nb*fr].reshape(nb,fr)
            closes=np.where(np.isfinite(box).all(axis=1),box[:,-1],np.nan)
            ret=1e4*np.diff(np.log(closes))
            accum[year,fr]+=moments(ret[:-1],ret[1:])
    d=1e4*np.log(dclose).diff()
    for yr in range(2013,2018):
        sel=table.year==yr
        accum[yr,1440]=moments(d.shift()[sel].to_numpy(),d[sel].to_numpy())
    ac=[]
    for fr in (*FRAMES,1440):
        allvals=np.zeros(11)
        for yr in range(2013,2018):
            v=accum[yr,fr];allvals+=v
            ac.append(dict(market=market,frame=("1D" if fr==1440 else f"{fr}m"),period=yr,**pack(v)))
        ac.append(dict(market=market,frame=("1D" if fr==1440 else f"{fr}m"),period="all",**pack(allvals)))
    source.save_csv(ROOT/f"ACF_{market}.csv",pd.DataFrame(ac))
    source.save_csv(ROOT/f"RANGES_{market}.csv",pd.DataFrame(ranges(market,table)))
    source.save(ROOT/f"FACT_SOURCE_{market}.json",{"archive_sha256":archive["sha256"],
        "source_file":archive["archive"],"range_source":str(source.source_files(market)[2 if market in source.FX else 0]),
        "first_retained_minute":str(pd.to_datetime(tape.index.min(),unit="ms",utc=True)),
        "last_retained_minute":str(pd.to_datetime(tape.index.max(),unit="ms",utc=True)),
        "mean_and_extrema_checks":"passed","code_sha256":source.digest(Path(__file__))})
    print(market,"finished",flush=True)


if __name__=="__main__":run(sys.argv[1])
