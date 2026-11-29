"""Finish the frozen score calculation with explicit column lookup."""
import repeat_data as d
import pandas as pd
from repeat_score import scores, economic, primary_ci


def run():
    d.verify("REGISTRATION.json")
    lock = d.verify("FORECAST_LOCK.json")
    assert lock["new_forward_labels_joined"] == 0
    support, metrics, cal, deltas, primary, economic_rows, econ_interval, marks, outputs = ([] for _ in range(9))
    for m in d.MARKETS:
        receipt = f"MARKS_forward_{m}.json"
        marks.append(receipt)
        assert lock["utc"] < d.verify(receipt)["utc"]
        raw = d.load(d.ROOT/f"MARKS_forward_{m}.parquet")
        sources = [("local",f"CALLS_{m}.parquet")]
        if m == "USA500":
            sources.append(("transfer","TRANSFER_USA500.parquet"))
        for scope, call in sources:
            a = d.load(d.ROOT/call).merge(raw,on=d.KEY,validate="one_to_one",how="left",indicator=True)
            assert a["_merge"].eq("both").all()
            a = a.drop(columns="_merge")
            name = f"SCORED_{scope}_{m}.parquet"
            outputs.append(name)
            path = d.ROOT/name
            if path.exists():
                pd.testing.assert_frame_equal(a,d.load(path))
            else:
                d.write(name,a)
            for (view,frame,mode), f in a.groupby(["view","frame","mode"],sort=False):
                meta = dict(market=m,view=view,frame=frame,mode=mode,scope=scope)
                scores(f,meta,support,metrics,cal,deltas,primary)
                economic(f,meta,economic_rows,econ_interval)
    p = primary_ci(primary)
    summary = pd.DataFrame(support)
    decisions = []
    for (view,fam), g in p.groupby(["view","family"]):
        a = summary[summary["view"].eq(view)&summary["frame"].eq(5)&summary["mode"].eq("interior")&
                    summary["scope"].eq("local")&summary["year"].eq(0)]
        needed = g[g["challenger"].eq("flag")&g["benchmark"].isin(["price","latest","swap"])]
        count = int(a["flagged"].iloc[0])
        decisions.append(dict(view=view,family=fam,flagged=count,
                              retained=len(needed)==3 and needed["positive"].all() and count>=30))
    rows, series = zip(*econ_interval,strict=True)
    funds = d.wave.interval_table(rows,list(series),"forward",seed=291126)
    tables = {
        "SUPPORT.csv":summary,"SCORECARD.csv":pd.DataFrame(metrics),"CALIBRATION.csv":pd.DataFrame(cal),
        "CONTRASTS.csv":pd.DataFrame(deltas),"PRIMARY_INTERVALS.csv":p,
        "ECONOMICS.csv":pd.DataFrame(economic_rows),"ECONOMIC_INTERVALS.csv":funds,
        "DISPOSITION.csv":pd.DataFrame(decisions),
    }
    for name,value in tables.items():
        d.write(name,value)
    d.seal("SCORES.json",["FORECAST_LOCK.json","repeat_finalize_scores.py",*marks,*tables,*outputs],primary=len(p),
           flag_retained=sum(bool(x["retained"]) for x in decisions),reused_development=True,
           packaging_fix="The frozen scorer used DataFrame.mode instead of the mode column in final disposition.")
    print(len(p),"primary contrasts",sum(bool(x["retained"]) for x in decisions),"retained",flush=True)


if __name__ == "__main__":
    run()
