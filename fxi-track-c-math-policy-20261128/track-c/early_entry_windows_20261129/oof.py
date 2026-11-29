"""Earlier rolling-origin profitability check using the registered full heads."""
from io import BytesIO
import sys
import common as c
import numpy as np
import pandas as pd
import joblib
from models import OPT,FEATURES,actions,weights
from books import select
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor


def run(m):
    c.verify("SUPPLEMENT_CODE.json")
    ft={};ys={}
    for fr in c.FRAMES:
        f=pd.read_parquet(c.ROOT/f"FEATURES_{m}_{fr}.parquet")
        ft[fr]=f[f.year<=2016].reset_index(drop=True)
        ys[fr]=pd.read_parquet(c.ROOT/f"PRIOR_{m}_{fr}.parquet",columns=c.KEY+["lo25","hi25","net","mid_gross","sided_gross","status","exit_i"])
    joined=ft[5].merge(ys[5],on=c.KEY,validate="one_to_one")
    summary=[];calls=[];models={}
    for yr in (2015,2016):
        train=joined[joined.seen&joined.adr.notna()&(joined.date_id<c.cutoff(yr-1))]
        net=train[train.net.notna()];clean=train[train.lo25.eq(train.hi25)&train.lo25.notna()]
        w=weights(clean);base=np.average(clean.lo25,weights=w)
        reg=HistGradientBoostingRegressor(**OPT).fit(net[FEATURES],net.net,sample_weight=weights(net))
        cls=HistGradientBoostingClassifier(**OPT).fit(clean[FEATURES],clean.lo25.astype(int),sample_weight=w)
        models[yr]=(reg,cls,float(base))
        for fr in c.FRAMES:
            f=ft[fr][(ft[fr].year==yr)&(ft[fr].date_id<c.cutoff(yr))].reset_index(drop=True)
            use=f.seen&f.adr.notna()
            pred=np.full(len(f),np.nan);prob=np.full(len(f),np.nan)
            pred[use]=reg.predict(f.loc[use,FEATURES]);prob[use]=cls.predict_proba(f.loc[use,FEATURES])[:,1]
            pred=pred.reshape(-1,2);prob=prob.reshape(-1,2)
            g=f.iloc[::2][["date_id","t","adr"]].reset_index(drop=True)
            g["side"]=actions(pred,prob,use.to_numpy()[::2],base)[0]
            g["year"]=yr;g["frame"]=fr;g["long_ev"]=pred[:,0];g["short_ev"]=pred[:,1];g["long_p"]=prob[:,0];g["short_p"]=prob[:,1]
            calls.append(g)
            orders=select(g[g.side!=0].merge(ys[fr],on=c.KEY,validate="one_to_one"))
            tr=orders[orders.selected]
            days=c.roster(m);days=days[(days.year==yr)&(days.date_id<c.cutoff(yr))]
            summary.append(dict(market=m,frame=fr,test_year=yr,train_through=str(pd.to_datetime(train.date_id.max(),unit="D").date()),
                first_test_day=days.session.iloc[0],last_test_day=days.session.iloc[-1],eligible_days=len(days),earlier_clean_base=base,
                training_priced_values=len(net),training_clean_rows=len(clean),independent_intents=len(orders),instructions=len(tr),
                priced=int(tr.status.eq(1).sum()),unresolved=int(tr.net.isna().sum()),gross_mid_per_day=tr.mid_gross.sum()/len(days),
                spread_slippage_per_day=(tr.mid_gross-tr.sided_gross).sum()/len(days),fees_per_day=(tr.sided_gross-tr.net).sum()/len(days),
                net_per_day=tr.net.sum()/len(days)))
    buf=BytesIO();joblib.dump(models,buf,compress=3);c.put(c.ROOT/f"OOF_FITS_{m}.joblib",buf.getvalue())
    c.save_frame(c.ROOT/f"OOF_CALLS_{m}.parquet",pd.concat(calls,ignore_index=True))
    c.save_csv(c.ROOT/f"OOF_ECON_{m}.csv",pd.DataFrame(summary))
    print(m,[(v["test_year"],v["frame"],round(v["net_per_day"],3)) for v in summary],flush=True)


if __name__=="__main__":run(sys.argv[1])
