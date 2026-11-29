"""Isolate conditional side information in experiment 17 and bound each missing label."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from attribute_saved_scores import HERE,STUDY,SUB,digest,interval_table,prob,write_once


def main():
    pro=json.loads((HERE/"GPTPRO_RECEIPT.json").read_bytes())
    assert pro["status"]=="completed" and digest(HERE/pro["answer_file"])==pro["answer_sha256"]
    first=json.loads((HERE/"ATTRIBUTION_VERIFIED.json").read_bytes())
    assert digest(SUB/"FORECASTS.parquet")==first["existing_files"]["FORECASTS.parquet"]
    calls=pd.read_parquet(SUB/"FORECASTS.parquet")
    assert calls.year.between(2018,2021).all()
    old=pd.read_csv(HERE/"ATTRIBUTION_INTERVALS.csv")
    rows,series=[],[]
    for market,subset in calls.groupby("market"):
        label_name=f"FORWARD_{market}.parquet"
        label_file=STUDY/"17_combinations"/label_name
        assert digest(label_file)==first["existing_files"][label_name]
        keys=["market","t","fill","exit","date_id"]
        actual=pd.read_parquet(label_file,columns=[*keys,"label"])
        for (scope,frame),all_rows in subset.groupby(["scope","frame"]):
            usable=all_rows[all_rows.feature_supported].merge(actual,on=keys,how="left",validate="one_to_one",indicator=True)
            assert usable._merge.eq("both").all() and len(usable)==int(all_rows.feature_supported.sum())
            witnessed=usable.label.notna().to_numpy()
            y=usable.label.fillna(1).to_numpy(int)
            dates=usable.date_id.to_numpy(int)
            base=prob(usable,"best_single")
            cond=base[:,2]/(base[:,0]+base[:,2])
            for solver in ("original","converged"):
                pred=prob(usable,solver+"_additive")
                outside=pred[:,0]+pred[:,2]
                hybrid=np.column_stack((outside*(1.-cond),pred[:,1],outside*cond))
                np.testing.assert_allclose(hybrid.sum(axis=1),1.,atol=2e-12,rtol=0)
                np.testing.assert_allclose(hybrid[:,2]/(hybrid[:,0]+hybrid[:,2]),cond)
                candidates={"logloss":np.log(pred/hybrid),
                            "brier":(np.square(hybrid).sum(1)-np.square(pred).sum(1))[:,None]+2*(pred-hybrid)}
                for metric,delta in candidates.items():
                    observed=delta[np.arange(len(usable)),y]
                    rows_known=np.where(witnessed,observed,np.nan)
                    versions={"resolved":rows_known,
                              "adverse":np.where(witnessed,observed,np.min(delta,axis=1)),
                              "favorable":np.where(witnessed,observed,np.max(delta,axis=1))}
                    for assignment,value in versions.items():
                        daily=pd.Series(value,index=dates).groupby(level=0).mean().dropna()
                        if metric=="logloss" and assignment=="resolved":
                            ref=old[(old.scope==scope)&(old.clock==frame)&(old.market==market)&(old.solver==solver)&
                                    (old.control=="best_single")&(old.metric=="logloss_side_all_rows")].iloc[0]
                            np.testing.assert_allclose(daily.mean(),ref.gain,atol=2e-12,rtol=0)
                        row={"market":market,"scope":scope,"clock":int(frame),"solver":solver,"source_clocks":len(all_rows),
                             "no_forecast":len(all_rows)-len(usable),"issued":len(usable),"resolved":int(witnessed.sum()),
                             "unresolved":int((~witnessed).sum()),"metric":metric,"assignment":assignment}
                        rows.append(row)
                        series.append(daily)
    assert len(rows)==48
    out=interval_table(rows,series,"forward")
    write_once("HYBRID_INTERVALS.csv",out.to_csv(index=False,lineterminator="\n").encode())
    witness={"first_readback_sha256":digest(HERE/"ATTRIBUTION_VERIFIED.json"),"gptpro_answer_sha256":pro["answer_sha256"],
             "design_sha256":digest(HERE/"HYBRID_CHECK_DESIGN.md"),"code_sha256":digest(Path(__file__)),
             "result_sha256":digest(HERE/"HYBRID_INTERVALS.csv"),"contrasts":48,"new_fits":0,"new_labels":0}
    write_once("HYBRID_VERIFIED.json",(json.dumps(witness,indent=2)+"\n").encode())
    focus=out[(out.scope=="stocked")&(out.market=="USTech")&(out.clock==5)&(out.solver=="converged")]
    print(focus[["metric","assignment","issued","unresolved","gain","low","high"]].to_string(index=False))


if __name__=="__main__":main()
