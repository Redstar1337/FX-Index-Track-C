"""Out-of-fold opportunity probabilities as incremental inputs to otherwise matched action policies."""
from io import BytesIO
import sys
import joblib
import numpy as np
import pandas as pd
import leg_sources as s
from leg_models import (reading,weighted_median,cutoff,threshold,labels_for,fill_bounds,binary_head,binary_predict,
                        regression,regr_predict)
from leg_watch import STRUCT
from ledger import arrays,compile_book,daily_book,block_stats,intervals,unknowns

TAGS=("025","clean025","common","local","state")


def register():
    assert not list(s.ROOT.glob("FORWARD_*.parquet"))
    s.seal("AUXILIARY_REGISTRATION.json",["AUXILIARY_PROTOCOL.md","auxiliary.py","MODEL_CODE.json","HELD_GATE.json"],
           {"primary_rehearsal_known":True,"forward_labels_joined":0})


def one_map(f,y,mask,dom):
    a=f[dom].to_numpy()
    val=y.mfe_lo.to_numpy()/a
    good=mask & (y.status.to_numpy()==1) & np.isfinite(y.mfe_hi)&np.isfinite(val)&(val>0)
    day=f.date_id[good].to_numpy();n=len(np.unique(day))
    if n<20:return {"days":n,"supported":False}
    v=val[good];local=weighted_median(v,day)
    vol=f.vol60[good].to_numpy();cut=float(np.median(vol))
    group=2*(f.time_frac[good].to_numpy()<.5).astype(int)+(vol<=cut).astype(int)
    bins=[]
    for j in range(4):
        ok=group==j;cnt=len(np.unique(day[ok]))
        m=weighted_median(v[ok],day[ok]) if cnt>=10 else local
        bins.append((cnt*m+30*local)/(cnt+30))
    return dict(days=n,supported=True,local=local,vol_cut=cut,bins=bins)


def maps():
    s.verify("AUXILIARY_REGISTRATION.json")
    all_maps={}
    for end in (2014,2015,2016):
        rec={}
        for m in s.MARKETS:
            for fr in s.FRAMES:
                _,f,y=reading(m,fr);mask=f.date_id.lt(cutoff(end)).to_numpy()
                for dom in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):
                    rec[f"{m}_{fr}_{dom}"]=one_map(f,y[0],mask,dom)
        common=float(np.median([q["local"] for k,q in rec.items() if k.endswith("_adr") and q["supported"]]))
        all_maps[str(end)]={"common":common,"cells":rec}
    s.save(s.ROOT/"AUX_MAPS.json",all_maps)


def fit_features(f,ys,mask,tgt,dom,map_,common):
    cols=f[STRUCT].to_numpy(float);test=tgt[STRUCT].to_numpy(float)
    heads={};a={k:[] for k in TAGS}
    for r in range(3):
        lo,hi=fill_bounds(ys[r])
        use=mask&(lo==hi)
        h=binary_head(cols[use],lo[use],f.date_id.to_numpy()[use]);fp=binary_predict(h,test)
        heads[r,"fill"]=h
        for tag in TAGS:
            levels=threshold(f,tag,map_,common)
            lo,hi,eligible=labels_for(ys[r],f[dom].to_numpy(),levels,False,tag=="clean025")
            use=mask&eligible&(lo==hi)
            h=binary_head(cols[use],lo[use],f.date_id.to_numpy()[use])
            heads[r,tag]=h
            a[tag].extend([fp,np.minimum(fp,binary_predict(h,test))])
    return {k:np.column_stack(v) for k,v in a.items()},heads


def fit(m):
    maps_=s.load(s.ROOT/"AUX_MAPS.json")
    for fr in s.FRAMES:
        full,pre,yy=reading(m,fr)
        forward=full[full.year.ge(2018)].reset_index(drop=True)
        for dom in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):
            stem=f"{m}_{fr}_{dom}"
            output=forward[["pid","decision","date_id","year","open_minute","close_minute","side","time_frac"]].copy()
            for tag in ("matched",*TAGS):output[tag]=-1
            counts={};stagefits={};parts=[];xxs={k:[] for k in TAGS}
            state="fit"
            for y in (2015,2016):
                mp=maps_[str(y-1)]
                loc=mp["cells"][stem]
                mask=(pre.date_id<cutoff(y-1)).to_numpy()
                sel=pre.year.eq(y)&pre.date_id.lt(cutoff(y))&pre[dom].notna()
                counts[str(y)]=int(sel.sum())
                if not loc["supported"] or pre.loc[sel,"date_id"].nunique()<20:state="insufficient earlier ADR/OOF dates";break
                idx=np.flatnonzero(sel.to_numpy());t=pre.iloc[idx]
                a,heads=fit_features(pre,yy,mask,t,dom,loc,mp["common"])
                parts.append(idx);stagefits[y]=heads
                for k in TAGS:xxs[k].append(a[k])
            mp=maps_["2016"];loc=mp["cells"][stem]
            if state=="fit" and loc["supported"]:
                jj=np.concatenate(parts);xx=pre.iloc[jj][STRUCT].to_numpy(float)
                active=forward[dom].notna().to_numpy()
                ix=np.flatnonzero(active);tf=forward.iloc[ix]
                if len(ix):
                    extra,heads=fit_features(pre,yy,pre.date_id.lt(cutoff(2016)).to_numpy(),tf,dom,loc,mp["common"])
                    stagefits["2018_prob"]=heads;models={}
                    for k in ("matched",*TAGS):
                        x=xx if k=="matched" else np.column_stack([xx,np.vstack(xxs[k])])
                        z=tf[STRUCT].to_numpy(float) if k=="matched" else np.column_stack([tf[STRUCT],extra[k]])
                        values=[]
                        for rid in range(3):
                            model=regression(x,yy[rid].net.to_numpy()[jj])
                            values.append(regr_predict(model,z));models[k,rid]=model
                        v=np.column_stack(values);output.loc[ix,k]=np.where(v.max(axis=1)>0,v.argmax(axis=1),-1)
                    stagefits["value"]=models
                else:state="no forward scale coverage"
            elif state=="fit":state="insufficient full-core ADR dates"
            buf=BytesIO();joblib.dump(stagefits,buf,compress=3);s.put(s.ROOT/f"AUX_FIT_{stem}.joblib",buf.getvalue())
            s.save_frame(s.ROOT/f"AUX_CALL_{stem}.parquet",output)
            s.save(s.ROOT/f"AUX_STATE_{stem}.json",dict(state=state,earlier_rows=counts,supported_forward=int(forward[dom].notna().sum())))
            print(stem,state,flush=True)


def seal():
    assert not list(s.ROOT.glob("FORWARD_*.parquet"))
    names=["AUXILIARY_REGISTRATION.json","AUX_MAPS.json"]
    names+=sorted(p.name for pat in ("AUX_CALL_*.parquet","AUX_FIT_*.joblib","AUX_STATE_*.json") for p in s.ROOT.glob(pat))
    assert len(names)==32
    s.seal("AUX_CALL_SEAL.json",names,{"forward_labels_joined":0})


def score():
    s.verify("AUX_CALL_SEAL.json")
    rows=[];infs=[];summary=[]
    for m in s.MARKETS:
        days=s.schedule(m);days=days[days.admitted&days.year.ge(2018)]
        for fr in s.FRAMES:
            y=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet")
            for dom in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):
                stem=f"{m}_{fr}_{dom}"
                state=s.load(s.ROOT/f"AUX_STATE_{stem}.json")
                if state["state"]!="fit":
                    summary.append(dict(market=m,frame=fr,domain=dom,method="",state=state["state"]))
                    continue
                c=pd.read_parquet(s.ROOT/f"AUX_CALL_{stem}.parquet");labs=arrays(c,y)
                books={k:compile_book(c,c[k].to_numpy(),labs) for k in ("matched",*TAGS)}
                ds={k:daily_book(b,days) for k,b in books.items()}
                for k,b in books.items():
                    chosen=b[b.selected];t=chosen[chosen.status.isin([1,2])&chosen.value.notna()]
                    summary.append(dict(market=m,frame=fr,domain=dom,method=k,state="fit",sessions=len(days),instructions=len(chosen),priced=len(t),
                        longs=int(t.side.eq(1).sum()),shorts=int(t.side.eq(-1).sum()),unpriced=int(chosen.value.isna().sum()),
                        known_net_per_session=t.value.sum()/len(days),stress_per_session=t.stress.sum()/len(days),
                        known_net_long_per_session=t.loc[t.side.eq(1),"value"].sum()/len(days),
                        known_net_short_per_session=t.loc[t.side.eq(-1),"value"].sum()/len(days)))
                    if k=="matched":continue
                    for control in ("cash","matched"):
                        tab=ds[k].copy()
                        if control=="matched":tab["value"]-=ds["matched"].value
                        g,i=block_stats(tab,2018,s.LAST)
                        unk=len(unknowns(b).symmetric_difference(unknowns(books["matched"]) if control=="matched" else set()))
                        rows.append(dict(market=m,frame=fr,domain=dom,method=k,control=control,gain=g,unknown_differences=unk,
                            positive_years=int((tab.groupby("year").value.mean()>0).sum())))
                        infs.append(i)
    r,crit=intervals(rows,infs)
    r["favorable"]=r.joint_low.gt(0)&r.positive_years.ge(3)&r.unknown_differences.eq(0)
    s.save_csv(s.ROOT/"AUXILIARY_ECONOMICS.csv",pd.DataFrame(summary));s.save_csv(s.ROOT/"AUXILIARY_CONTRASTS.csv",r)
    print("Auxiliary contrasts",len(r),"fully qualified pairs",int(r.groupby(["market","frame","domain","method"]).favorable.all().sum()),crit)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="register":register()
    elif action=="maps":maps()
    elif action=="seal":seal()
    elif action=="score":score()
    else:fit(action)
