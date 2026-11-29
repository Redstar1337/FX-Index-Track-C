"""Verify recipient-only sanitized GCC data and enumerate admissible links and fixed-name coverage."""
from pathlib import Path
import common as c
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype
FOLDER=Path("D:/gcc-task-evidence/gcc-track-c-range-2007-2021-20261129-release-01")
PIN="e01dcbe3db14d5a3bd7ef1a9e10fcde9c78d52729f77e2bf2c3a675a96f3e7d7"

def run():
    mf=FOLDER/"MANIFEST.json";assert c.digest(mf)==PIN
    man=c.load(mf);files=man["files"]
    assert set(files)=={"DAILY_RANGES.parquet","CALENDAR.json","ROSTER.json"}
    for name,item in files.items():
        path=FOLDER/name;assert path.stat().st_size==item["bytes"] and c.digest(path)==item["sha256"]
    roster=pd.DataFrame(c.load(FOLDER/"ROSTER.json")["members"]);cal=c.load(FOLDER/"CALENDAR.json")
    f=pd.read_parquet(FOLDER/"DAILY_RANGES.parquet")
    assert not f.duplicated(["member_key","local_date"]).any() and len(roster)==212 and roster.member_key.is_unique
    f["date"]=pd.to_datetime(f.local_date);f["u"]=pd.to_datetime(f.next_session_date)
    assert f.date.min()>=pd.Timestamp("2007-01-01") and f.date.max()<=pd.Timestamp("2021-12-31")
    assert f.u.dropna().max()<pd.Timestamp("2022-01-01")
    assert set(f.member_key)<=set(roster.member_key) and f.venue.eq(f.member_key.map(roster.set_index("member_key").venue)).all()
    a=f.log_high_low;assert np.array_equal(a.notna(),f.range_valid) and np.isfinite(a.dropna()).all() and a.min()>=0
    assert f.adjacency_status.eq("SUPPORTED").equals(f.u.notna())
    pairs=f[f.u.notna()].merge(f[["venue","member_key","date","range_valid"]],left_on=["venue","member_key","u"],right_on=["venue","member_key","date"],suffixes=("","_u"),validate="many_to_one")
    assert len(pairs)==15 and pairs.range_valid.all() and pairs.range_valid_u.all()
    assert set(pairs.venue)=={"DFM"} and (pairs.date==pd.Timestamp("2012-10-24")).all() and (pairs.u==pd.Timestamp("2012-10-29")).all()
    periods=[("custody_2007_2021","2007-01-01","2021-12-31"),("fit","2013-01-01",str(np.datetime64("1970-01-01")+np.timedelta64(int(c.cutoff(2016))-1,"D"))),
       ("rehearsal","2017-01-01",str(np.datetime64("1970-01-01")+np.timedelta64(int(c.cutoff(2017))-1,"D"))),("development","2018-01-01",c.LAST)]
    rows=[]
    for tag,start,end in periods:
        for venue,mem in roster.groupby("venue"):
            g=f[(f.venue==venue)&f.date.between(start,end)]
            valid=g[g.range_valid];links=pairs[(pairs.venue==venue)&pairs.date.between(start,end)&pairs.u.between(start,end)]
            q=valid.log_high_low.quantile([.1,.5,.9])
            rows.append(dict(period=tag,venue=venue,fixed_names=len(mem),represented=g.member_key.nunique(),valid_names=valid.member_key.nunique(),
                rows=len(g),valid=len(valid),zero=int((valid.log_high_low==0).sum()),masked=len(g)-len(valid),
                same_date_observation_p10=q[.1],same_date_observation_median=q[.5],same_date_observation_p90=q[.9],certified_next=len(links)))
    tab=pd.DataFrame(rows);assert tab.loc[tab.period!="custody_2007_2021","certified_next"].sum()==0
    assert len(f)==393721 and a.count()==393484 and (a==0).sum()==8442
    c.save_table("GCC_COVERAGE.csv",tab)
    for name,item in files.items():assert c.digest(FOLDER/name)==item["sha256"]
    assert c.digest(mf)==PIN
    c.seal("GCC_RECEIPT.json",["gcc_receipt.py","GCC_COVERAGE.csv"],source=str(FOLDER),manifest_sha256=PIN,files_verified=files,
       primary_eligible_next_pairs=0,pooled_GCC_eligible_rows=0,calendar_rows=len(cal["dates"]),release_min=str(f.date.min().date()),release_max=str(f.date.max().date()))
    print(tab[["period","venue","valid","certified_next"]].to_string(index=False))
if __name__=="__main__":run()
