"""Rebuild the registered daily and weekly rulers from their qualified price components."""
import common as c
import numpy as np
import pandas as pd

def build(m):
    s=c.days(m).set_index("session")
    paths=c.source.source_files(m)
    fn=paths[2] if m in c.source.FX else paths[0]
    assert c.digest(fn)==c.load(c.bound(c.OLD,"SOURCES.json"))[str(fn)]
    r=pd.read_parquet(fn,filters=[("session","<=",c.LAST)]).set_index("session")
    if m in c.source.FX:
        r=r[r.calendar_status.ne("documented_closed")]
        use=r.verified_h1_range.notna();width=r.reconciled_range
        hi=r.day_high.where(~use,r.bid_h1_high);lo=r.day_low.where(~use,r.bid_h1_low)
    else:
        r=r[r.state.eq("scheduled")]
        use=r.candidate_h1_m1_range_unqualified.notna()&(m=="USTech")
        width=r.cash_range_h1_m1_qualified
        hi=r.m1_bid_high_ticks.where(~use,r.candidate_bid_high_ticks)/1000
        lo=r.m1_bid_low_ticks.where(~use,r.candidate_bid_low_ticks)/1000
    s=s.loc[r.index].copy();s["high"]=hi.where(width.notna());s["low"]=lo.where(width.notna())
    np.testing.assert_allclose(s.high-s.low,width,atol=1e-10,equal_nan=True)
    for k in (10,14,20):s[f"adr{k}"]=width.shift().rolling(k).mean()
    np.testing.assert_allclose(s.adr14,s.adr,atol=1e-10,equal_nan=True)
    s["prior_hi"]=s.high.shift();s["prior_lo"]=s.low.shift()
    dates=pd.to_datetime(s.index);s["week"]=dates-pd.to_timedelta(dates.weekday,unit="D")
    w=s.assign(ok=s.admitted&s.high.notna()).groupby("week").agg(high=("high","max"),low=("low","min"),complete=("ok","all"))
    w=w.reindex(pd.date_range(s.week.min(),s.week.max(),freq="7D"))
    full=(w.index>=pd.Timestamp(c.FLOOR_DATE))&(w.index+pd.Timedelta(4,"D")<=pd.Timestamp(c.LAST))
    w["w"]=(w.high-w.low).where(w.complete.eq(True)&full);w["awr14"]=w.w.shift().rolling(14).mean()
    s["awr14"]=s.week.map(w.awr14)
    owner=c.EV/"fxi-track-c-feature-handoff-20261129"
    assert c.digest(owner/"DELIVERY.json")=="a5a2d7d214a4555708993c0e5d9a8d70f76928d9fed227cb0af34bd3fb882b5b"
    name="SESSION_RULERS.parquet";assert c.digest(owner/name)==c.load(owner/"DELIVERY.json")["files"][name]
    ab=pd.read_parquet(owner/name,filters=[("market","==",m),("view","==","track_c_primary")]).set_index("session")
    for local,there in (("adr","adr14"),("prior_hi","previous_session_high"),("prior_lo","previous_session_low"),("awr14","awr14")):
        np.testing.assert_allclose(s.loc[ab.index,local],ab[there],atol=1e-9,equal_nan=True)
    return s.reset_index()
