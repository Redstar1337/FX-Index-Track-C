"""Descriptive comparison of the frozen/refitted gain on identical opportunities."""
import numpy as np
import pandas as pd
import joblib
import replication_data as d
from verify_replication import calculate, ORIGIN


def main():
    rows=[]
    sizes=[]
    profiles=[]
    for m in d.MARKETS:
        cell=d.load(d.SOURCE/f"CELL_{m}_5.json")
        for sch in d.SCHEDULES:
            files=[pd.read_parquet(d.ROOT/f"CALL_{m}_{sch}_{ver}.parquet") for ver in d.VERSIONS]
            target=pd.read_parquet(d.ROOT/f"FORWARD_{m}_{sch}.parquet").drop(columns="year")
            f=[a[a.year.ge(2018)].merge(target,on="decision_ms",validate="one_to_one") for a in files]
            np.testing.assert_array_equal(f[0].decision_ms,f[1].decision_ms)
            refit=joblib.load(d.ROOT/f"FIT_{m}_{sch}.joblib")
            for v,stage,heads in [("frozen",cell["stages"]["2018"],cell["meta_train_rows"]),
                                 ("refit",refit["stages"][2018]["info"],refit["decision_train_rows"])]:
                sizes.append(dict(market=m,schedule=sch,version=v,train_complete=stage["train_complete"],
                    calibration_complete=stage["cal_complete"],decision_training_clocks=heads,
                    latest_core_maturity_ms=stage["train_last_label_ms"],last_calibration_ms=stage["cal_last_label_ms"]))
            for claim in d.CLAIMS[m]:
                control="retained_equal" if claim=="down_pinball" else "pooled"
                a,ok,_=calculate(f[0],claim,control)
                b,ok2,_=calculate(f[1],claim,control)
                assert np.array_equal(ok,ok2)
                z=a[ok]-b[ok]
                block=(f[0].decision_ms.to_numpy()[ok]-ORIGIN)//(28*d.DAY)
                used=np.unique(block)
                u=np.zeros(52)
                for k in used:
                    u[k]=((z[block==k]-z.mean()).sum()/len(z))*np.sqrt(len(used)/(len(used)-1))
                profiles.append(u)
                rows.append(dict(market=m,schedule=sch,claim=claim,n=len(z),frozen_gain=a[ok].mean(),
                    refit_gain=b[ok].mean(),frozen_minus_refit=z.mean(),se=np.linalg.norm(u)))
    table=pd.DataFrame(rows)
    normalized=np.array(profiles)/table.se.to_numpy()[:,None]
    draws=np.random.default_rng(530128).choice([-1,1],size=(8192,52))
    critical=np.quantile(abs(draws@normalized.T).max(axis=1),.95,method="higher")
    table["diagnostic_low"]=table.frozen_minus_refit-critical*table.se
    table["diagnostic_high"]=table.frozen_minus_refit+critical*table.se
    d.save_csv(d.ROOT/"VERSION_READBACK.csv",table)
    d.save_csv(d.ROOT/"FIT_COUNTS.csv",pd.DataFrame(sizes))


if __name__=="__main__":
    main()
