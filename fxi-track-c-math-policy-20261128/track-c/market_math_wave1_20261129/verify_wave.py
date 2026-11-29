"""Independent raw-path, book, diffusion, prefix, clock-transfer and coverage verification."""
import hashlib
import sys
import common as c
from forecast import KEY,diffusion
from score import proper_delta
from paths import extra_day,oscillator
from rulers import build
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
import numpy as np
import pandas as pd

def scalar(x,begin,end,upper,lower):
    results=set()
    for j in range(begin,end+1):
        o,cl,lp,ld,hd,hp,_=x[j]
        if not np.isfinite(x[j]).all():return sum(results|{1,2,4})
        if o>=upper:return sum(results|{1})
        if o<=lower:return sum(results|{2})
        if j==end:return sum(results|{4})
        if hp>=upper:results.add(1)
        if lp<=lower:results.add(2)
        if hd>=upper or ld<=lower:return sum(results)
    raise ValueError("No maturity")

def cash_path(x,start,end,upper,lower):
    for i in range(start,end+1):
        if not np.isfinite(x[i]).all():return np.nan,end
        op,cl,lp,ld,hd,hp,_=x[i]
        if op>=upper or op<=lower or i==end:return op,i
        if lp<=lower or hp>=upper:
            return (x[i+1,0],i+1) if np.isfinite(x[i+1,0]) else (np.nan,end)
    raise RuntimeError

def verify_diffusion():
    n=100;cases=[(.50,.015),(.30,.045),(.70,.08),(.10,.14),(.50,.32),(.50,.001),(.02,.001)]
    err=[]
    for z,v in cases:
        ii=[];jj=[];vv=[]
        for j in range(1,n):
            for i,scale in ((j-1,.5),(j,-1),(j+1,.5)):
                ii.append(i);jj.append(j);vv.append(scale*n*n*v)
        a=coo_matrix((vv,(ii,jj)),shape=(n+1,n+1)).tocsr()
        src=np.zeros(n+1);src[round(z*n)]=1
        p=expm_multiply(a,src);ind=np.array([p[-1],p[0],p[1:-1].sum()])
        f=pd.DataFrame([dict(sep_bps=.5,sigma=np.sqrt(v),horizon=1,offset_ratio=2*z-1)])
        pred=diffusion(f)[0];err.append(float(abs(ind-pred).max()))
    assert max(err)<.003,err
    return dict(cases=len(cases),grid_intervals=n,max_abs_difference=max(err))

def verify_market(m):
    tape=c.source.Tape(m);d=build(m).set_index("date_id");inc,_,rate,fee=c.source.numbers(m)
    cov=[];hrows=[];hvec=[];transfer=[];tranvec=[];raw=[];prefix=0;bookpoints=0;views={}
    for yr,g in d.groupby("year"):
        y=g[g.admitted];cov.append(dict(market=m,year=yr,scheduled=len(g),admitted=len(y),short_or_other=int((y.calendar_status.str.contains("early|half",case=False)).sum()),
             **{k:int(y[k].notna().sum()) for k in ("adr10","adr14","adr20","awr14","prior_hi","prior_lo","high","low")}))
    if m not in c.MARKETS:return cov,[],[],[],[],[],0,0,[]
    for fr in c.FRAMES:
        lab=pd.read_parquet(c.ROOT/f"FORWARD_{m}_{fr}.parquet")
        calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
        f=calls[calls.year>=2018].merge(lab.drop(columns="year"),on=KEY,validate="one_to_one")
        assert len(f)==(calls.year>=2018).sum()
        views[fr]=f[KEY+["eqmask"]+[f"full{i}" for i in range(3)]].copy()
        for horizon,g in f.groupby(f.horizon.eq(59)):
            assert np.all(g.horizon.to_numpy()==np.minimum(60,g.date_id.map(d.flatten_minute-d.open_minute)-g.t)-1)
            pp=lambda name:g[[name+str(i) for i in range(3)]].to_numpy()
            for test,control in (("full","price"),("brown","geom")):
                proper_delta(hrows,hvec,dict(market=m,frame=fr,horizon="full" if horizon else "capped",test=test,control=control),g,pp(test),pp(control),g.eqmask)
        # Deterministic stratification exercises rare mask values as well as resolved classes.
        sample=f.groupby("eqmask",sort=True,group_keys=False).apply(lambda g:g.sample(n=min(5,len(g)),random_state=291129),include_groups=False)
        sample=f.loc[sample.index]
        for day,v in sample.groupby("date_id"):
            sess=d.loc[day];a,ex=c.source.market_day(tape,int(sess.open_minute),int(sess.close_minute))
            for q in v.itertuples():
                t=int(q.t);sd=int(q.side);x=ex[int(sd==-1)];s=t+1;end=min(t+60,len(a)-1);ep=x[s,6];mid=(a[t-1,3]+a[t-1,7])/2
                assert np.isfinite(x).all(axis=1).tolist()==np.isfinite(x[:,0]).tolist()
                if not np.isfinite(ep):assert q.eqmask==7 and np.isnan(q.net);continue
                w=np.log1p(.20*sess.adr/mid);up=ep*np.exp(sd*w);down=ep*np.exp(-sd*w)
                found=scalar(x,s,end,up,down);assert found==q.eqmask
                assert scalar(x,s,min(t+15,end),up,down)==q.eq15 and scalar(x,s,min(t+30,end),up,down)==q.eq30
                mark,rel=cash_path(x,s,end,up,down)
                origstop=x[t-fr:t,2].min()-inc
                if (np.isfinite(x[t,0]) and x[t,2]<=origstop) or x[s,0]<=origstop:rm=2
                elif np.isfinite(x[t,0]):
                    result=scalar(x,s,end,ep+.25*sess.adr,origstop);rm=int(bool(result&1))+2*int(bool(result&6))
                else:rm=3
                assert rm==q.range25
                normal=(mark-ep-rate*sd*(ep+mark)-2*fee)*1e4/(sd*ep)
                assert np.isclose(normal,q.net,equal_nan=True,atol=1e-10)
                raw.append(dict(market=m,frame=fr,date_id=day,t=t,side=sd,horizon=end-s,fill=ep*sd,initial_stop=sd*origstop,target=sd*up,adverse=sd*down,eqmask=found,range25=rm,release=rel,net_bps=normal))
            if prefix<24:
                t=int(v.t.iloc[0]);ar=a.copy();ar[t:]=1e9;ex2=ex.copy();ex2[:,t:]=1e9
                def extract(aa,xx):
                    bars=c.source.native(aa,fr);mac,_=oscillator(bars,np.zeros(5))
                    tab=extra_day(aa,xx,bars,fr,sess.adr,sess.adr10,sess.adr20,sess.prior_hi,sess.prior_lo,np.array([],dtype="int64"),m=="EURUSD",mac)
                    return tab[:2*(t//fr)]
                np.testing.assert_allclose(extract(a,ex),extract(ar,ex2),rtol=0,atol=0,equal_nan=True);prefix+=1
        intents=pd.read_parquet(c.ROOT/f"INTENTS_forward_{m}_{fr}.parquet")
        for day,g in intents.groupby("date_id"):
            limit=-1
            for row in g.sort_values("t").itertuples():
                chosen=row.t>limit;assert chosen==row.booked
                if chosen:limit=row.exit_i if np.isfinite(row.net) else d.loc[day,"flatten_minute"]-d.loc[day,"open_minute"]
                bookpoints+=1
        metrics=pd.read_csv(c.ROOT/f"BOOKS_forward_{m}_{fr}.csv").query("policy=='full'").iloc[0]
        taken=intents[intents.booked];assert len(taken)==metrics.instructions and taken.net.count()==metrics.priced
        assert np.isclose(taken.net.sum()/metrics.eligible,metrics.known_net_per_day)
    v=views[15].merge(views[5],on=KEY,suffixes=("_15","_5"),validate="one_to_one")
    assert np.array_equal(v.eqmask_15,v.eqmask_5)
    p=lambda fr:v[[f"full{i}_{fr}" for i in range(3)]].to_numpy()
    proper_delta(transfer,tranvec,dict(market=m,test="5m",control="native15m",endpoint="equal-risk at common decision time"),v,p(5),p(15),v.eqmask_5)
    return cov,hrows,hvec,transfer,tranvec,raw,prefix,bookpoints,[tape.receipt]

def run():
    c.verify("FORECAST_LOCK.json");allout=[[] for _ in range(6)];pref=0;bks=0;tapes=[]
    for m in c.source.MARKETS:
        result=verify_market(m)
        for i in range(6):allout[i].extend(result[i])
        pref+=result[6];bks+=result[7];tapes+=result[8]
    cov,rows,vec,tr,tv,raw=allout;c.save_table("RULER_COVERAGE.csv",pd.DataFrame(cov))
    c.save_table("HORIZON_forward.csv",c.interval_table(rows,vec,"forward"));c.save_table("MATCHED_CLOCKS_forward.csv",c.interval_table(tr,tv,"forward"))
    c.save_table("RAW_PATH_VERIFICATION.csv",pd.DataFrame(raw))
    c.seal("QA.json",["verify_wave.py","RULER_COVERAGE.csv","HORIZON_forward.csv","MATCHED_CLOCKS_forward.csv","RAW_PATH_VERIFICATION.csv"],
      absorbing_diffusion=verify_diffusion(),raw_priced_path_cases=len(raw),prefix_future_corruptions=pref,full_book_intents_reconstructed=bks,tapes=tapes)
if __name__=="__main__":run()
