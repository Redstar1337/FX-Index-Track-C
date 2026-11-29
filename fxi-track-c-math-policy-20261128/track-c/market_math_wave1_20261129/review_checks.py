"""Independent follow-up to the Opus results review. No changes to learned parameters or decisions."""
from collections import Counter
import common as c
import daily
from forecast import KEY,S,inputs,derived
import joblib
import numpy as np
import pandas as pd

def features():
    tables=[];summaries=[];raw_count=0;fib=[]
    for m in c.MARKETS:
        models=joblib.load(c.ROOT/f"MODELS_{m}.joblib");stats=models["stats"]
        splits=Counter(S[int(i)] for stage in models["fit"]["full"]._predictors for tree in stage for i in tree.nodes["feature_idx"][tree.nodes["is_leaf"]==0])
        a={};issued={};raw=c.source.Tape(m);days=c.days(m).set_index("date_id")
        for fr in c.FRAMES:
            f=derived(inputs(m,fr),stats)
            f=f[f.seen&f.adr.notna()&f.year.ge(2018)&f.t.mod(15).eq(0)]
            a[fr]=f[list(dict.fromkeys(KEY+S))].set_index(KEY,verify_integrity=True)
            preds=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
            issued[fr]=preds[preds.year.ge(2018)&preds.t.mod(15).eq(0)].set_index(KEY,verify_integrity=True)
            src=f[f.side.eq(1)].iloc[::max(1,len(f[f.side.eq(1)])//19)]
            inc=c.source.numbers(m)[0]
            for r in src.itertuples():
                day=days.loc[r.date_id];ar,ex=c.source.market_day(raw,int(day.open_minute),int(day.close_minute))
                z=ar[r.t-fr:r.t];bo=z[0,0];bc=z[-1,3];hi=z[:,1].max();lo=z[:,2].min();mid=(z[-1,3]+z[-1,7])/2
                risk=(ex[0,r.t-1,6]+(z[-1,7]-z[-1,4])-(ex[0,r.t-fr:r.t,2].min()-inc))*1e4/mid if m=="EURUSD" else (-ex[1,r.t-1,1]-(ex[0,r.t-fr:r.t,2].min()-inc))*1e4/mid
                expected=[1e4*np.log(bc/bo),2*(bc-lo)/(hi-lo)-1 if hi>lo else 0,risk]
                np.testing.assert_allclose([r.bar_return,r.bar_location,r.risk_bps],expected,rtol=1e-6,atol=2e-6);raw_count+=1
        ix=a[5].index.intersection(a[15].index,sort=False);diffcols=[]
        for col in S:
            if col=="side":differ=0
            else:
                x=a[5].loc[ix,col].to_numpy();y=a[15].loc[ix,col].to_numpy()
                differ=int((~((x==y)|(pd.isna(x)&pd.isna(y)))).sum())
            if differ:diffcols.append(col)
            tables.append(dict(market=m,field=col,common_rows=len(ix),different=differ,tree_splits=splits[col]))
        row=dict(market=m,common_rows=len(ix),native_inputs_different=diffcols)
        for name in ("full","price","geom","r14"):
            cols=[f"{name}{i}" for i in range(3)] if name!="r14" else [name]
            x=issued[5].loc[ix,cols].to_numpy();y=issued[15].loc[ix,cols].to_numpy()
            row[name+"_different_rows"]=int((~np.isclose(x,y,atol=0,rtol=0,equal_nan=True)).any(axis=1).sum())
        summaries.append(row)
        # The Fib/EW panel is generated from separately timed 5m/15m confirmed swings.
        old=c.LANE/"multi_market_ew";ff={}
        for fr in c.FRAMES:
            z=pd.read_parquet(old/f"FEATURES_{m}_{fr}.parquet")
            ff[fr]=z[(z.year>=2018)&z.state.eq("supported")].set_index("decision_ms",verify_integrity=True)
        ids=ff[5].index.intersection(ff[15].index);cols=["swing_sign","retracement","age_bars","fib_0","fib_1","fib_2","fib_3"]
        x=ff[5].loc[ids,cols].to_numpy();y=ff[15].loc[ids,cols].to_numpy()
        fib.append(dict(market=m,common_supported_decision_times=len(ids),any_native_geometry_different=int((~np.isclose(x,y,atol=1e-13,rtol=1e-13,equal_nan=True)).any(axis=1).sum())))
    c.save_table("FRAME_INPUT_DIFFS.csv",pd.DataFrame(tables));c.save_table("FIB_FRAME_DIFFS.csv",pd.DataFrame(fib))
    c.save(c.ROOT/"FRAME_TRANSFER_AUDIT.json",dict(raw_native_reconstructions=raw_count,cells=summaries,fib=fib))

def bounds():
    families={};daily_calendar=[]
    def add(family,row,date,low,hi,unresolved):
        rows,vec=families.setdefault(family,([],[]))
        tab=pd.DataFrame({"day":np.asarray(date),"lo":low,"hi":hi}).groupby("day").mean()
        for name,vals in (("worst",tab.lo),("best",tab.hi)):
            rows.append(dict(family=family,**row,bound=name,issued=len(low),unresolved=int(unresolved)));vec.append(vals)
    def event(family,row,g,p,q,mask,scale):
        valid=np.isfinite(p).all(axis=1)&np.isfinite(q).all(axis=1)&(mask>0)
        p=p[valid];q=q[valid];mask=mask[valid];allowed=(mask[:,None]&(1<<np.arange(p.shape[1])))!=0
        delta=((q*q-p*p).sum(axis=1)[:,None]+2*(p-q))/scale
        lo=np.where(allowed,delta,np.inf).min(axis=1);hi=np.where(allowed,delta,-np.inf).max(axis=1)
        add(family,row,g.date_id.to_numpy()[valid],lo,hi,(allowed.sum(axis=1)>1).sum())
    for m in c.MARKETS:
        for fr in c.FRAMES:
            y=pd.read_parquet(c.ROOT/f"FORWARD_{m}_{fr}.parquet")
            a=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet").query("year>=2018")
            g=a.merge(y.drop(columns="year"),on=KEY,validate="one_to_one").sort_values(["date_id","t","side"],ascending=[True,True,False])
            assert len(g)%2==0 and np.array_equal(g.side.to_numpy().reshape(-1,2),np.tile([1,-1],(len(g)//2,1)))
            assert np.array_equal(g[["date_id","t"]].to_numpy()[::2],g[["date_id","t"]].to_numpy()[1::2])
            key=dict(market=m,frame=fr);p3=lambda k:g[[k+str(i) for i in range(3)]].to_numpy()
            p=p3("full");sym=np.repeat(p.reshape(-1,2,3).mean(axis=1),2,axis=0)
            for k,q in (("price",p3("price")),("geom",p3("geom")),("symmetric",sym)):event("direction",dict(**key,test="full",control=k),g,p,q,g.eqmask.to_numpy(int),1)
            for k in ("rb","r10","r20","rslot"):
                p=lambda n:np.stack((g[n].to_numpy(),1-g[n].to_numpy()),axis=1)
                event("range",dict(**key,test="r14",control=k),g,p("r14"),p(k),g.range25.to_numpy(int),2)
            for k,q in (("signed","unsigned"),("sequence","signed")):
                p=g[k+"_mag"].to_numpy();b=g[q+"_mag"].to_numpy();yabs=g.terminal_abs.to_numpy();ok=np.isfinite(yabs)
                diff=abs(b-yabs)-abs(p-yabs);limit=np.abs(b-p)
                add("magnitude",dict(**key,test=k,control=q),g.date_id,np.where(ok,diff,-limit),np.where(ok,diff,limit),(~ok).sum())
            s=pd.read_parquet(c.ROOT/f"SCALL_hazard_{m}_{fr}.parquet").query("year>=2018")
            h=s.merge(y[KEY+["eq15","eq30","eqmask"]],on=KEY,validate="one_to_one")
            for lab in ("eq15","eq30","eqmask"):
                p=lambda k:h[[k+"_"+lab+"_"+str(i) for i in range(3)]].to_numpy(dtype=float)
                event("hazard",dict(**key,test="haz_"+lab,control="direct_"+lab),h,p("haz"),p("direct"),h[lab].to_numpy(int),1)
    out=pd.concat([c.interval_table(rows,vec,"forward") for rows,vec in families.values()],ignore_index=True)
    c.save_table("ALL_LABEL_INTERVALS.csv",out)

def calendar_intersection():
    p="DAILY_pilot_";data,_=daily.source_roster();f=pd.read_parquet(c.ROOT/(p+"CALLS.parquet"))
    f=f[f.year.between(2018,2020)&(f.u<=np.datetime64("2020-12-31","D").astype(int))].copy()
    f["y"]=daily.join_target(f,data);f=f.dropna(subset=["y","local_lo","local_hi","all_lo","all_hi"])
    sets=[set(map(tuple,g[["date_id","u"]].to_numpy())) for _,g in f.groupby("region")];same=set.intersection(*sets)
    known=pd.DataFrame(sorted(same),columns=["date_id","u"]);f=f.merge(known,on=["date_id","u"],validate="many_to_one")
    rr=[];vv=[];tot=[]
    for reg,g in f.groupby("region"):
        comp={}
        for k in ("emp","local","all"):
            lo=g[k+"_lo"];hi=g[k+"_hi"];v=hi-lo+10*((lo-g.y).clip(lower=0)+(g.y-hi).clip(lower=0))
            dt=v.groupby(g.date_id).mean();comp[k]=dt;coverage=((lo<=g.y)&(g.y<=hi)).groupby(g.date_id).mean()
            tot.append(dict(region=reg,model=k,identical_T_U_pairs=len(same),members=g.member.nunique(),rows=len(g),score=dt.mean(),coverage=coverage.mean()))
        for k,b in (("local","emp"),("all","local")):
            rr.append(dict(region=reg,test=k,control=b));vv.append(comp[b]-comp[k])
    c.save_table("DAILY_IDENTICAL_DATES.csv",pd.DataFrame(tot));c.save_table("DAILY_IDENTICAL_CONTRASTS.csv",c.interval_table(rr,vv,"forward"))
if __name__=="__main__":
    import sys
    {"frames":features,"bounds":bounds,"calendar":calendar_intersection}[sys.argv[1]]()
