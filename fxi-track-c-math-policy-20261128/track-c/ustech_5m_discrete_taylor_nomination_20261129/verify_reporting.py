"""Verify the timestamp tie break, cutoffs, forecast scores and every fixed calibration bin."""
from common import *
import numpy as np
import pandas as pd


def mix(t):
    mask=2**64-1
    z=(int(t)+291129+0x9E3779B97F4A7C15)&mask
    z=((z^(z>>30))*0xBF58476D1CE4E5B9)&mask
    z=((z^(z>>27))*0x94D049BB133111EB)&mask
    return z^(z>>31)


def run():
    verify("VERIFICATION.json")
    f=pd.read_parquet(ROOT/"FORECASTS.parquet")
    y=pd.read_parquet(ROOT/"FORWARD_LABELS.parquet",columns=["t","ylo","yhi"])
    f=f.merge(y,on="t",validate="one_to_one")
    c=pd.read_parquet(ROOT/"CALIBRATION_2017_CALLS.parquet")
    c=c[c.eligible].copy()
    assert c.year.eq(2017).all()
    c["key"]=[mix(v) for v in c.t]
    c["w"]=1/c.groupby("date_id").t.transform("size")
    limits=read(ROOT/"NOMINATIONS.json")["thresholds"]
    keys=np.fromiter((mix(t) for t in f.t),dtype=np.uint64,count=len(f))
    for m in ARMS:
        p=f[m].to_numpy()
        order=c.sort_values([m,"key"])
        idx=np.searchsorted(order.w.cumsum().to_numpy(),.9*order.w.sum(),side="left")
        level=float(order[m].iloc[idx]);h=int(order.key.iloc[idx])
        assert limits[m]==[level,h] and np.array_equal(f[m+"_flag"],(p>level)|((p==level)&(keys>=np.uint64(h))))
    bins=pd.read_csv(ROOT/"RELIABILITY.csv",float_precision="round_trip")
    levels=pd.read_csv(ROOT/"PROBABILITY_LEVELS.csv",float_precision="round_trip")
    for row in bins.itertuples(index=False):
        sub=f[f.eligible]
        if row.period!="all":
            sub=sub[sub.year==int(row.period)]
        q=sub[(sub[row.arm]>=row.low)&((sub[row.arm]<row.high) if row.high<1 else sub[row.arm].le(1))]
        known=q[q.ylo==q.yhi]
        assert (len(q),len(known),len(q)-len(known))==(row.issued,row.known,row.ambiguous)
        np.testing.assert_allclose([known[row.arm].mean(),known.ylo.mean()],[row.mean_p,row.observed],atol=3e-14,rtol=0,equal_nan=True)
    for row in levels.itertuples(index=False):
        sub=f[f.eligible]
        if row.period!="all":
            sub=sub[sub.year==int(row.period)]
        k=sub[sub.ylo==sub.yhi]
        p=k[row.arm].to_numpy();y=k.ylo.to_numpy()
        b=pd.Series((p-y)**2).groupby(k.date_id.to_numpy()).mean().mean()
        ll=pd.Series(-np.log(np.where(y==1,p,1-p))).groupby(k.date_id.to_numpy()).mean().mean()
        np.testing.assert_allclose([b,ll],[row.equal_session_brier,row.equal_session_logloss],atol=1e-13,rtol=0)
    seal("CALIBRATION_READBACK.json",["verify_reporting.py","VERIFICATION.json","PROBABILITY_LEVELS.csv","RELIABILITY.csv"],
         thresholds_reproduced=4,forward_alert_bits_checked=len(f)*4,calibration_bins_checked=len(bins),level_rows_checked=len(levels))
    print("Verified",len(bins),"calibration rows,",len(f)*4,"alert decisions")


if __name__=="__main__":
    run()
