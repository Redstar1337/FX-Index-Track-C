"""Review diagnostics from previously sealed Taylor calls, labels and trades."""
from pathlib import Path
from hashlib import file_digest
from datetime import datetime,timezone
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"ustech_5m_discrete_taylor_nomination_20261129"
ROOT_PIN="1523e43b8e0dbbf880d7c2f0d7a294372dede313113ccc25b45eabde510eabff"


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def save(name,data):
    with (HERE/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def run():
    assert sha(SRC/"DELIVERY.json")==ROOT_PIN
    manifest=json.loads((SRC/"DELIVERY.json").read_bytes())["files"]
    names=["FORECASTS.parquet","FORWARD_LABELS.parquet","OOF.parquet","ORDERS.parquet","NOMINATIONS.json",
           "CANDIDATES.csv","FEATURE_SUPPORT.csv","CALIBRATION_2017_CALLS.parquet","PAIRED_INTERVALS.csv","CASH_LEVELS.csv",
           "PROBABILITY_LEVELS.csv"]
    for n in names:assert sha(SRC/n)==manifest[n],n
    f=pd.read_parquet(SRC/"FORECASTS.parquet")
    obs=pd.read_parquet(SRC/"FORWARD_LABELS.parquet")
    f=f.merge(obs,on=["date_id","date","year","t"],validate="one_to_one")
    assert len(f)==69225
    x=f[f.eligible].copy()
    k=x[x.ylo==x.yhi].copy()
    other={}
    for m in ["A","B","D"]:
        diff=k.C-k[m]
        direct=((k[m]-k.ylo)**2-(k.C-k.ylo)**2).groupby(k.date_id).mean().mean()
        term=2*diff*(k.ylo-k[m])
        fit=float(term.groupby(k.date_id).mean().mean())
        size=float((diff**2).groupby(k.date_id).mean().mean())
        assert abs(fit-size-direct)<1e-10
        selected=x.C_flag&x[m+"_flag"]
        other[m]={"mean_absolute_probability_difference":float((x.C-x[m]).abs().mean()),
            "correlation":float(x.C.corr(x[m])),"same_clock_flags":int(selected.sum()),
            "taylor_flags":int(x.C_flag.sum()),"comparator_flags":int(x[m+"_flag"].sum()),
            "increment_pair_squared":size,"increment_alignment":fit,"paired_brier_check":float(direct)}
    calib=[]
    for label,g in [("all",x),*((str(y),sl) for y,sl in x.groupby("year"))]:
        known=g[g.ylo==g.yhi]
        d=g.groupby("date_id")[["C","ylo","yhi"]].mean().mean()
        calib.append({"period":label,"known":len(known),"issued":len(g),
            "observed_event_graded_clock":float(known.ylo.mean()),"predicted_all_clock":float(g.C.mean()),
            "lower_all_clock":float(g.ylo.mean()),"upper_all_clock":float(g.yhi.mean()),
            "predicted_all_equal_date":float(d.C),"lower_all_equal_date":float(d.ylo),"upper_all_equal_date":float(d.yhi),
            "alert_share_clock":float(g.C_flag.mean()),"flagged_fraction_equal_date":float(g.groupby("date_id").C_flag.mean().mean())})
    order=pd.read_parquet(SRC/"ORDERS.parquet")
    chosen=order[order.arm=="C"].merge(x[["t","mid_entry","mid_exit"]],on="t",validate="one_to_one")
    assert len(chosen)==4275 and chosen.status.eq("priced").all()
    den=chosen.mid_entry+chosen.side*.375
    gross=1e4*chosen.side*(chosen.mid_exit-chosen.mid_entry)/den
    costs=1e4*1.36/den
    np.testing.assert_allclose(gross-costs,chosen.net,atol=2e-10,rtol=0)
    annual=[]
    for period,g in [("all",chosen),*((str(y),sl) for y,sl in chosen.groupby("year"))]:
        days=f.date_id.nunique() if period=="all" else f[f.year==int(period)].date_id.nunique()
        pos=g.index
        annual.append({"period":period,"priced":len(g),"gross_midmove_bp_per_trade":float(gross.loc[pos].mean()),
                       "modeled_cost_bp_per_trade":float(costs.loc[pos].mean()),"net_bp_per_trade":float(g.net.mean()),
                       "gross_bp_per_scheduled_session":float(gross.loc[pos].sum()/days),
                       "cost_bp_per_scheduled_session":float(costs.loc[pos].sum()/days),
                       "net_bp_per_scheduled_session":float(g.net.sum()/days)})
    oo=pd.read_parquet(SRC/"OOF.parquet")
    groups=json.loads((SRC/"NOMINATIONS.json").read_bytes())["groups"]["C"]
    support=[]
    for group in groups:
        cells=[]
        for (year,*cfg),sl in oo.groupby(["year",*group],sort=True):
            taken=0;last=-1
            for clock in np.sort(sl.t.to_numpy()):
                if clock>last+32:
                    taken+=1;last=clock
            cells.append({"year":int(year),"pattern":"".join(str(int(v)) for v in cfg),"clocks":len(sl),
                          "distinct_sessions":int(sl.date_id.nunique()),"disjoint_windows":taken})
        smallest=min(cells,key=lambda i:i["clocks"])
        support.append({"group":group,"smallest_clock_cell":smallest,
                        "minimum_disjoint_over_all_fold_cells":min(v["disjoint_windows"] for v in cells)})
    for n in names:assert sha(SRC/n)==manifest[n]
    save("LOCAL_CHECK.json",{"utc":datetime.now(timezone.utc).isoformat(),"source_sha256":ROOT_PIN,"source_files":{k:manifest[k] for k in names},
        "code_sha256":sha(Path(__file__)), "scope":"descriptive readback of already saved development predictions and outcomes",
        "comparison_to_C":other,"calibration":calib,"economics":annual,"nominee_support":support,
        "source_end":f.date.max(),"new_fits":0,"new_market_paths":0})
    print(json.dumps({"C_vs_A":other["A"],"calibration_all":calib[0],"C_cash":annual[0],"support":support},ensure_ascii=True))


if __name__=="__main__":run()
