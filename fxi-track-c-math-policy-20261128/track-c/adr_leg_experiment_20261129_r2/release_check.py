"""Explicit source assertions, reproducible earlier-data seal, and Monday-anchored gate readback."""
import numpy as np
import pandas as pd
import leg_sources as s
from leg_models import cutoff,date_number
from ledger import arrays,compare_books,intervals
from leg_paths import clean_path


def data_receipt():
    names=["DESIGN_SEAL.json","leg_sources.py","leg_paths.py","leg_watch.py"]
    for m in s.MARKETS:
        obj=s.verify(f"PRIOR_SEAL_{m}.json")
        assert all(s.digest(s.ROOT/n)==v for n,v in obj["source"].items())
        names.append(f"PRIOR_SEAL_{m}.json")
    s.seal("DATA_CODE.json",names,{"new_forward_outcomes_joined":0,"screened_all_native_closes":True,"version":2})


def clean_fixtures():
    def fake(prices):
        x=np.empty((len(prices),7))
        for j,c in enumerate(prices):
            o=prices[j-1] if j>0 else c
            x[j]=[o,c,min(o,c),min(o,c),max(o,c),max(o,c),o+.1]
        return x
    levels=np.array([1.25])
    x=fake([100.,100.4,100.8,101.5,101.5,101.5])
    a=clean_path(x,0,98.,5,levels)
    assert a[0,0]==a[0,1]==1 and a[0,2]==3
    y=fake([100.,100.6,99.8,100.7,99.85,101.5,101.5])
    a=clean_path(y,0,98.,6,levels)
    assert a[0,0]==a[0,1]==0 and a[0,3]<.5 and a[0,4]<.625
    x=fake([100.]*7);x[2,4:6]=102.
    a=clean_path(x,0,98.,6,levels)
    assert a[0,0]==a[0,1]==0 and np.isnan(a[0,2])
    x=fake([100.,100.,100.6,101.5,101.5,101.5]);x[1,2]=99.8
    a=clean_path(x,0,99.9,5,levels)
    assert a[0,0]==0 and a[0,1]==1
    x=fake([100.,100.,100.,100.,100.]);x[2]=np.nan
    a=clean_path(x,0,98.,4,levels)
    assert a[0,0]==0 and a[0,1]==1
    return ["clean ordered close","choppy passage fails efficiency","wick alone fails clean close",
            "possible structural failure bounds later clean close","gap before closing passage stays unknown"]


def main():
    data_receipt()
    fixtures=clean_fixtures()
    g=s.schedule("GBPUSD")
    np.testing.assert_equal(g.adr.to_numpy(),g.strict.to_numpy())
    counts={}
    for m in ("USA500","USTech"):
        tape=s.Tape(m);g2=s.schedule(m);n=0
        for row in g2[g2.admitted].itertuples(index=False):
            raw,ex=s.market_day(tape,row.open_minute,row.close_minute)
            a=ex[:,np.isfinite(raw[:,0]),:]
            assert np.all(a[:,:,2]<=a[:,:,3]+1e-9) and np.all(a[:,:,3]<=a[:,:,4]+1e-9) and np.all(a[:,:,4]<=a[:,:,5]+1e-9)
            np.testing.assert_allclose(a[0,:,6]-a[0,:,0],2*s.numbers(m)[1],rtol=1e-10,atol=1e-10)
            n+=a.shape[1]
        counts[m]=n
    rows=[];influences=[]
    for m in s.MARKETS:
        ds=s.schedule(m);days=ds[ds.admitted&ds.year.eq(2017)&ds.date_id.lt(cutoff(2017))]
        for fr in s.FRAMES:
            c=pd.read_parquet(s.ROOT/f"CALL_{m}_{fr}.parquet")
            c=c[c.date_id.isin(days.date_id)].sort_values("decision").reset_index(drop=True)
            y=arrays(c,pd.read_parquet(s.ROOT/f"PRIOR_{m}_{fr}.parquet"))
            _,daily,rr,_=compare_books(m,fr,days,c,y,"rehearsal")
            b=(daily["structure"].date_id.to_numpy()-date_number("2017-01-02"))//28
            assert (b>=0).all()
            nblock=(date_number("2017-12-31")-date_number("2017-01-02"))//28+1
            for rec in rr:
                val=(daily["structure"].value-daily[rec["control"]].value).to_numpy()
                ns=np.bincount(b,minlength=nblock);ss=np.bincount(b,weights=val,minlength=nblock)
                nonempty=np.count_nonzero(ns);assert nonempty>1
                u=(ss-val.mean()*ns)/len(val)*np.sqrt(nonempty/(nonempty-1))
                rows.append(rec);influences.append(u)
    a,critical=intervals(rows,influences,True)
    gate=s.load(s.ROOT/"HELD_GATE.json")["cells"]
    for (m,fr),group in a.groupby(["market","frame"]):
        passed=(group.priced_trades.ge(20)&group.active_weeks.ge(10)&group.unknown_structure.eq(0)&group.unresolved_differences.eq(0)&group.joint_low.gt(0)).all()
        assert passed==gate[f"{m}_{fr}"]["entry_gate"]
    s.save_csv(s.ROOT/"MONDAY_REHEARSAL_GATE.csv",a)
    s.save(s.ROOT/"RELEASE_CHECKS.json",dict(status="PASS",clean_fixtures=fixtures,gbp_primary_equals_strict_all_dates=True,
        gbp_paired_training_sessions=int((g.admitted&g.adr.notna()&g.year.le(2016)).sum()),
        gbp_primary_session_dates=g.loc[g.admitted&g.adr.notna(),"session"].tolist(),index_valid_minutes_with_ordered_envelopes=counts,
        gate_critical_corrected=float(critical),changed_held_gate_decisions=0,source_data_seal_reproduced=True))
    print("Pre-forward review checks passed",counts,critical)


if __name__=="__main__":
    main()
