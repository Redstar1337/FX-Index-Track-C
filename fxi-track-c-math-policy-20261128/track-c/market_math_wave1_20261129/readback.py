"""Locked-call attribution, actual paid-fill examples, warmed two-visit checks and route uncertainty."""
import common as c
import numpy as np
import pandas as pd
from forecast import KEY
from score import proper_delta
from rulers import build
from routes import DEPTH

def run():
    c.verify("FORECAST_LOCK.json");rr=[];vec=[];examples=[];visr=[];visv=[];wealth=[]
    for m in c.MARKETS:
        days=build(m).set_index("date_id");tape=c.source.Tape(m);inc=c.source.numbers(m)[0]
        for fr in c.FRAMES:
            a=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet").query("year>=2018")
            y=pd.read_parquet(c.ROOT/f"FORWARD_{m}_{fr}.parquet")
            g=a.merge(y.drop(columns="year"),on=KEY,validate="one_to_one").sort_values(["date_id","t","side"],ascending=[True,True,False])
            msk=g.eqmask.to_numpy(int);pair=lambda k:g[[k+str(i) for i in range(3)]].to_numpy()
            full=pair("full");sym=np.repeat(full.reshape(-1,2,3).mean(axis=1),2,axis=0);price=pair("price")
            hitmask=((msk&3)!=0).astype(int)+2*((msk&4)!=0)
            for name,control in (("price",price),("own_side_average",sym)):
                for domain,mask in (("either_barrier_hit",hitmask),("favorable_given_certain_hit",np.where((msk&4)==0,msk&3,0))):
                    def pr(mat):
                        if domain=="either_barrier_hit":return np.column_stack([mat[:,:2].sum(axis=1),mat[:,2]])
                        denom=mat[:,:2].sum(axis=1)
                        return mat[:,:2]/np.maximum(denom[:,None],1e-15)
                    proper_delta(rr,vec,dict(market=m,frame=fr,endpoint=domain,control=name),g,pr(full),pr(control),mask,divide=2)
            # First chronological booked, priced instruction; selection ignores its subsequent profit.
            book=pd.read_parquet(c.ROOT/f"INTENTS_forward_{m}_{fr}.parquet")
            tr=book[book.booked].sort_values(["date_id","t"]).iloc[0]
            q=g[(g.date_id==tr.date_id)&(g.t==tr.t)&(g.side==tr.side)].iloc[0];day=days.loc[q.date_id];sd=int(q.side)
            ar,ex=c.source.market_day(tape,int(day.open_minute),int(day.close_minute));t=int(q.t);s=t+1;x=ex[int(sd==-1)]
            ep=x[s,6];mid=(ar[t-1,3]+ar[t-1,7])/2;w=np.log1p(.20*day.adr/mid)
            stop=x[t-fr:t,2].min()-inc;end=int(q.exit_i)
            def stamp(i):return pd.Timestamp((int(day.open_minute)+int(i))*60,unit="s",tz="UTC").isoformat()
            line=x[s:end+1,0];complete=np.isfinite(line).all() and np.isfinite(ep)
            travelled=np.abs(np.diff(np.r_[ep,line])).sum() if complete else np.nan
            examples.append(dict(market=m,frame=fr,session=day.session,side=sd,decision=stamp(t),fill_clock=stamp(s),exit_clock=stamp(end),
                 observable_decision_mid=mid,sided_fill=sd*ep,adr14=day.adr,equal_profit_barrier=sd*ep*np.exp(sd*w),equal_stop=sd*ep*np.exp(-sd*w),
                 original_structural_stop=sd*stop,quarter_remaining_target=sd*(ep+.25*day.adr),prob_fav=q.full0,prob_adverse=q.full1,prob_neither=q.full2,
                 quarter_joint_flag=q.range25,first_passage_mask=q.eqmask,exit=q.exit,normal_net=q.net,minute_open_efficiency=(line[-1]-ep)/travelled if travelled>0 else np.nan))
            for yr,sub in book[book.booked].groupby("year"):
                wealth.append(dict(market=m,frame=fr,year=yr,known_total_net=sub.net.sum(),unknown=sub.net.isna().sum(),executions=len(sub)))
        calls=pd.read_parquet(c.ROOT/f"SCALL_visit_{m}_5.parquet").query("year>=2018").copy()
        # Require both visits' 72 previous bars in the same complete native session after a known gap.
        feat=pd.read_parquet(c.ROOT/f"FEATURES_{m}_5.parquet",columns=KEY+["visit_lag","decision_mid"])
        f=calls.merge(feat,on=KEY,validate="one_to_one");good=[]
        for di,sub in f.groupby("date_id"):
            p=feat[(feat.date_id==di)&(feat.side==1)].set_index("t").decision_mid.notna()
            for t,lag,side in sub[["t","visit_lag","side"]].itertuples(index=False,name=None):
                n=int(lag//5);clocks=np.arange(t-lag-71*5,t+1,5)
                if len(clocks)==72+n and p.reindex(clocks,fill_value=False).all():good.append((di,t,side))
        f=f.merge(pd.DataFrame(good,columns=KEY),on=KEY,validate="one_to_one")
        f["side"]=f.tgt_side
        y=pd.read_parquet(c.ROOT/f"FORWARD_{m}_5.parquet",columns=KEY+["eqmask"])
        f=f.merge(y,on=KEY,validate="one_to_one")
        pp=lambda n:f[[f"{n}_{i}" for i in range(3)]].to_numpy()
        for k in ("latest","price","swap"):
            proper_delta(visr,visv,dict(market=m,test="paired",control=k,flagged=int(f.flag20.sum())),f,pp("paired"),pp(k),f.eqmask)
    c.save_table("ATTRIBUTION_forward.csv",c.interval_table(rr,vec,"forward"))
    c.save_table("FIRST_INSTRUCTIONS.csv",pd.DataFrame(examples));c.save_table("BOOK_YEAR_SUBTOTALS.csv",pd.DataFrame(wealth))
    c.save_table("WARM_VISITS_forward.csv",c.interval_table(visr,visv,"forward"))
    # Each watch has equal weight. Four-week ratios retain the number of watches per block.
    x=pd.read_csv(c.ROOT/"ROUTE_forward_WATCHES.csv");start=np.datetime64("2018-01-01","D").astype(int)
    counts=np.bincount((x.date_id-start)//28,minlength=53);n=len(x);k=(counts>0).sum();records=[];infl=[]
    for a,b,lo,hi in (("post","cross",x.post_lo-x.cross_hi,x.post_hi-x.cross_lo),("post","cash",x.post_lo,x.post_hi),("cross","cash",x.cross_lo,x.cross_hi)):
        assert lo.notna().all() and hi.notna().all()
        for kind,val in (("lower",lo),("upper",hi)):
            mu=val.mean();sum_=np.bincount((x.date_id-start)//28,weights=val,minlength=53)
            influence=(sum_-mu*counts)*np.sqrt(k/(k-1))/n;infl.append(influence)
            records.append(dict(test=a,control=b,bound=kind,watches=n,sessions=x.date_id.nunique(),blocks=k,mean_bps_watch=mu))
    inf=np.stack(infl);se=np.linalg.norm(inf,axis=1);z=inf/se[:,None];rng=np.random.default_rng(291129)
    critical=np.quantile(np.abs(rng.choice([-1.,1.],size=(8192,53))@z.T).max(axis=1),.95,method="higher")
    r=pd.DataFrame(records);r["se"]=se;r["low"]=r.mean_bps_watch-critical*se;r["high"]=r.mean_bps_watch+critical*se
    c.save_table("ROUTE_forward_INTERVALS.csv",r)
if __name__=="__main__":run()
