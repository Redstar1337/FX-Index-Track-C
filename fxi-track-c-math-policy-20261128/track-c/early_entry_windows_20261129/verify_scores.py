"""Independent reconstruction of the two principal new books, their economics and probability scores."""
import sys
import common as c
import numpy as np
import pandas as pd


def manual_book(calls,labels,policy,days):
    dates={int(d):(0.,0,0) for d in days.date_id}
    active=calls[calls[policy]!=0].copy()
    active["side"]=active[policy].astype("int8")
    fields=c.KEY+["status","net","exit_i"]
    active=active[c.KEY].merge(labels[fields],on=c.KEY,validate="one_to_one").sort_values(["date_id","t"])
    for date,rows in active.groupby("date_id"):
        times=rows.t.to_numpy();ends=rows.exit_i.to_numpy();pay=rows.net.to_numpy()
        i=0;known=0.;unknown=0;n=0
        while i<len(times):
            n+=1
            if np.isfinite(pay[i]):known+=pay[i]
            else:unknown+=1
            i=int(np.searchsorted(times,ends[i],side="right"))
        dates[int(date)]=(known,unknown,n)
    return pd.DataFrame.from_dict(dates,orient="index",columns=["known","unknown","orders"]).sort_index()


def multiplier(vectors,days_index,last,scores):
    first=pd.Timestamp("2018-01-01"); assert first.weekday()==0
    anchor=first.to_datetime64().astype("datetime64[D]").astype(int)
    n=(np.datetime64(last,"D").astype(int)-anchor)//28+1
    residuals=[]
    for gains,dates in zip(vectors,days_index):
        ids=(np.asarray(dates)-anchor)//28
        blocks=pd.DataFrame({"b":ids,"r":gains-np.mean(gains)}).groupby("b").r.sum()
        B=len(blocks)
        residuals.append(blocks.reindex(np.arange(n),fill_value=0).to_numpy()*np.sqrt(B/(B-1))/len(gains))
    x=np.vstack(residuals);se=np.sqrt((x*x).sum(axis=1));rng=np.random.default_rng(291129)
    signs=rng.choice([-1.,1.],size=(8192,n))
    z=np.divide(x,se[:,None],out=np.zeros_like(x),where=se[:,None]>1e-14)
    critical=float(np.sort(np.max(np.abs(signs@z.T),axis=1))[int(np.ceil(.95*(8192-1)))])
    mean=np.asarray([np.mean(v) for v in vectors])
    np.testing.assert_allclose(scores[["gain","lower","upper"]],np.column_stack([mean,mean-critical*se,mean+critical*se]),
                               rtol=1e-9,atol=1e-11)
    return critical


def main():
    c.verify("FORWARD_LOCK.json")
    eco=pd.read_csv(c.ROOT/"CONTRASTS_forward.csv")
    proper=pd.read_csv(c.ROOT/"PROBABILITY_forward.csv")
    evec=[];edate=[];pvec=[];pdate=[];n_orders=0;possible=0
    for m in c.MARKETS:
        days=c.roster(m,"forward")
        for fr in c.FRAMES:
            calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet").query("year>=2018")
            labels=pd.read_parquet(c.ROOT/f"FORWARD_{m}_{fr}.parquet")
            daily=pd.read_parquet(c.ROOT/f"DAILY_forward_{m}_{fr}.parquet")
            control={}
            for pol in ("full","price"):
                x=manual_book(calls,labels,pol,days)
                g=daily[daily.policy==pol].set_index("date_id").sort_index()
                np.testing.assert_allclose(x,g[x.columns],rtol=1e-10,atol=1e-10)
                control[pol]=x.known;n_orders+=int(x.orders.sum())
            prior=pd.read_parquet(c.bound("DAILY_BOOKS.parquet"))
            original=prior[(prior.market==m)&(prior.frame==fr)&(prior.policy=="structure")].set_index("date_id").sort_index()
            g=daily[daily.policy=="original"].set_index("date_id").sort_index()
            np.testing.assert_allclose(g[["known","unknown","orders"]],original[["value","missing","orders"]])
            for k in ("cash","price","original"):
                u=0. if k=="cash" else control["price"] if k=="price" else original.value
                diff=control["full"]-u;evec.append(diff.to_numpy());edate.append(diff.index)
            wide=labels.set_index(c.KEY).sort_index()
            sides=[]
            for sign,side in ((1,"long"),(-1,"short")):
                v=calls[calls.seen&calls.adr.notna()].copy()
                v["side"]=sign;v=v.set_index(c.KEY).sort_index()
                z=wide.reindex(v.index)
                sides.append(pd.DataFrame({"date":v.index.get_level_values("date_id"),"lo":z.lo25.to_numpy(),
                             "hi":z.hi25.to_numpy(),"a":v["full_p_"+side].to_numpy(),"p":v["price_p_"+side].to_numpy()}))
            obs=pd.concat(sides);base=c.load(c.ROOT/f"FIT_{m}.json")["rate"]
            possible+=int((obs.hi!=obs.lo).sum())
            for ref in ("price","earlier_rate"):
                q=obs.p if ref=="price" else base
                diff0=q**2-obs.a**2;diff1=(q-1)**2-(obs.a-1)**2
                gain=(q-obs.lo)**2-(obs.a-obs.lo)**2
                z=obs.lo==obs.hi
                daily_gain=gain[z].groupby(obs.date[z]).mean()
                pvec.append(daily_gain.to_numpy());pdate.append(daily_gain.index)
                r=proper[(proper.market==m)&(proper.frame==fr)&(proper.control==ref)].iloc[0]
                lo=np.where(z,gain,np.minimum(diff0,diff1));hi=np.where(z,gain,np.maximum(diff0,diff1))
                np.testing.assert_allclose([pd.Series(lo).groupby(obs.date.to_numpy()).mean().mean(),
                    pd.Series(hi).groupby(obs.date.to_numpy()).mean().mean()],[r.all_scorable_lower,r.all_scorable_upper],atol=1e-12)
    ec=multiplier(evec,edate,c.old.LAST,eco);pc=multiplier(pvec,pdate,c.old.LAST,proper)
    c.save(c.ROOT/"INDEPENDENT_SCORES.json",dict(status="PASS",two_new_books_orders=n_orders,original_daily_books=4,
        economic_intervals=len(evec),probability_intervals=len(pvec),missing_label_sided_rows=possible,critical_economic=ec,critical_probability=pc))
    print(n_orders,len(evec),len(pvec),"independently reconstructed",flush=True)


if __name__=="__main__":main()
