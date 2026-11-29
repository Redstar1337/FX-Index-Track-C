"""Chronological one-position book, shared uncertainty, and earlier-only held gate."""
from io import BytesIO
import sys
import numpy as np
import pandas as pd
import joblib
import leg_sources as s
from leg_models import cutoff,date_number,regression,regr_predict
from leg_watch import HOLD_FEATURES,STRUCT

BOOKS=("cash","break","fade","retest","magnitude","price","structure","hash")
PRIM=("cash","price")


def arrays(calls,labels):
    pid=calls.pid.to_numpy()
    return {int(a):g.set_index("pid").reindex(pid).reset_index() for a,g in labels.groupby("route_id")}


def action_vector(c,f):
    if c=="cash":return np.full(len(f),-1,dtype=int)
    if c in s.ROUTES:return np.full(len(f),s.ROUTES.index(c),dtype=int)
    if c=="hash":
        a=f.structure.to_numpy().copy()
        rng=np.random.default_rng(29194)
        groups=f.groupby(["year","side",f.time_frac.ge(.5).rename("late")],sort=True).indices
        for ix in groups.values():a[ix]=rng.permutation(a[ix])
        return a.astype(int)
    return f[c].to_numpy(int)


def get_rows(a,dct):
    ids=np.flatnonzero(a>=0)
    parts=[]
    for r in range(3):
        ix=ids[a[ids]==r]
        if len(ix):
            p=dct[r].iloc[ix].copy();p["_index"]=ix;parts.append(p)
    return pd.concat(parts,ignore_index=True).sort_values("_index").reset_index(drop=True) if parts else dct[0].iloc[:0].copy().assign(_index=pd.Series(dtype=int))


def compile_book(f,actions,outcomes,exit_style="eod",held=None):
    trades=get_rows(actions,outcomes)
    if not len(trades):
        return trades.assign(selected=pd.Series(dtype=bool),value=pd.Series(dtype=float),end=pd.Series(dtype=float),chosen_exit=pd.Series(dtype=int))
    key=trades._index.to_numpy(int)
    which=np.zeros(len(trades),int)
    filled=trades.status.isin([1,2]).to_numpy()
    if exit_style=="now":which[filled]=1
    if exit_style=="one":which[filled]=2
    if exit_style=="learned" and held is not None:
        # The trained head can act at the held checkpoint only on witnessed, still-open states.
        which=np.where(filled&trades.held.eq(1).to_numpy(),held[key],0)
    v=np.choose(which,[trades.net,trades.held_now,trades.held_one])
    release=np.choose(which,[trades.release_i,trades.exit_now_i,trades.exit_one_i])
    # A missing standing state or an unresolved liquidation locks the rest of the session.
    release=np.where(np.isfinite(v)&np.isfinite(release)&(release>=0),trades.open_minute+release,
                     f.close_minute.to_numpy()[key]-1)
    selected=np.empty(len(trades),bool)
    last_day=-1;free=-1
    clock=trades.decision.to_numpy(int);days=trades.date_id.to_numpy(int)
    for i in range(len(trades)):
        if days[i]!=last_day:free=-1;last_day=days[i]
        selected[i]=clock[i]>free
        if selected[i]:free=int(release[i])
    trades["selected"]=selected;trades["value"]=v;trades["end"]=release;trades["chosen_exit"]=which
    return trades


def daily_book(trades,days):
    book=trades[trades.selected]
    result=pd.DataFrame({"date_id":days.date_id,"year":days.year}).set_index("date_id")
    result["value"]=book.groupby("date_id").value.sum()
    result["missing"]=book.value.isna().groupby(book.date_id).sum()
    result["orders"]=book.groupby("date_id").size()
    result["priced"]=book.value.notna().where(book.status.isin([1,2]),False).groupby(book.date_id).sum()
    return result.fillna(0).reset_index()


def unknowns(trades):
    subset=trades[trades.selected&trades.value.isna()]
    return set(zip(subset.pid,subset.route_id,subset.chosen_exit))


def block_stats(frame,first,last):
    origin=date_number(f"{first}-01-01")
    total=(date_number(last)-origin)//28+1
    days=frame.date_id.to_numpy(int)
    block=(days-origin)//28
    assert np.all((block>=0)&(block<total))
    values=frame.value.to_numpy(float)
    count=np.bincount(block,minlength=total)
    sums=np.bincount(block,weights=values,minlength=total)
    used=np.count_nonzero(count)
    gain=values.mean()
    i=(sums-gain*count)/len(values)*np.sqrt(used/(used-1))
    return float(gain),i


def intervals(contrasts,influences,onesided=False):
    d=pd.DataFrame(contrasts)
    ii=np.asarray(influences)
    se=np.linalg.norm(ii,axis=1)
    z=np.divide(ii,se[:,None],out=np.zeros_like(ii),where=se[:,None]>1e-14)
    rng=np.random.default_rng(29162)
    maxima=[]
    for _ in range(16):
        val=rng.choice([-1,1],size=(512,ii.shape[1]))@z.T
        maxima.extend((val if onesided else abs(val)).max(axis=1))
    crit=float(np.quantile(maxima,.95,method="higher"))
    d["se"]=se;d["joint_low"]=d.gain-crit*se;d["joint_high"]=d.gain+crit*se
    return d,crit


def compare_books(m,fr,days,f,yy,period):
    books={k:compile_book(f,action_vector(k,f),yy) for k in BOOKS}
    ds={k:daily_book(b,days) for k,b in books.items()}
    ref=ds["structure"]
    trg=books["structure"]
    priced=trg[trg.selected&trg.status.isin([1,2])&trg.value.notna()]
    weeks=pd.to_datetime(priced.date_id,unit="D").dt.strftime("%G-%V").nunique()
    rows=[];inf=[]
    for control in PRIM:
        x=ref.copy();x["value"]=ref.value-ds[control].value
        gain,i=block_stats(x,2017 if period=="rehearsal" else 2018,"2017-12-31" if period=="rehearsal" else s.LAST)
        a=unknowns(trg);b=unknowns(books[control])
        n_unknown=len(a.symmetric_difference(b))
        row=dict(market=m,frame=fr,control=control,gain=gain,eligible_sessions=len(x),priced_trades=len(priced),active_weeks=weeks,
            unresolved_differences=n_unknown,unknown_structure=len(a),negative_bps_per_unknown_to_erase=(-gain*len(x)/n_unknown) if n_unknown else np.nan)
        for year,part in x.groupby("year"):row[str(year)]=part.value.mean()
        rows.append(row);inf.append(i)
    return books,ds,rows,inf


def held_x(f,orders):
    a=f.set_index("pid").loc[orders.pid,STRUCT].reset_index(drop=True)
    for k in ("held_pnl_r","held_fav_r","held_adv_r","route_id"):a[k]=orders[k].to_numpy()
    a["risk_bps"]=1e4*orders.risk_px.to_numpy()/orders.entry_px.to_numpy()
    return a[HOLD_FEATURES].to_numpy(float)


def held_fit(m,fr,eligible):
    decision={"entry_gate":bool(eligible),"state":"entry_gate_not_earned","n":0}
    models=None
    if eligible:
        calls=pd.read_parquet(s.ROOT/f"OOF_{m}_{fr}.parquet").sort_values("decision").reset_index(drop=True)
        y=pd.read_parquet(s.ROOT/f"PRIOR_{m}_{fr}.parquet")
        tr=compile_book(calls,calls.structure.to_numpy(),arrays(calls,y))
        tr=tr[tr.selected&tr.held.eq(1)&tr[["net","held_now","held_one"]].notna().all(axis=1)].reset_index(drop=True)
        weeks=pd.to_datetime(tr.date_id,unit="D").dt.strftime("%G-%V").nunique()
        decision.update(n=len(tr),weeks=int(weeks),state="held_support_insufficient")
        if len(tr)>=100 and weeks>=10:
            parents=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet")
            x=held_x(parents,tr)
            models=[regression(x,tr[k].to_numpy()-tr.net.to_numpy()) for k in ("held_now","held_one")]
            decision["state"]="fitted"
    buf=BytesIO();joblib.dump({"models":models,"decision":decision},buf,compress=3)
    s.put(s.ROOT/f"HELD_{m}_{fr}.joblib",buf.getvalue())
    return decision


def gate():
    rows=[];inf=[]
    for m in s.MARKETS:
        days=pd.read_parquet(s.ROOT/f"SESSIONS_{m}.parquet")
        days=days[days.admitted&days.year.eq(2017)&days.date_id.lt(cutoff(2017))]
        for fr in s.FRAMES:
            f=pd.read_parquet(s.ROOT/f"CALL_{m}_{fr}.parquet")
            f=f[f.date_id.isin(days.date_id)].sort_values("decision").reset_index(drop=True)
            y=arrays(f,pd.read_parquet(s.ROOT/f"PRIOR_{m}_{fr}.parquet"))
            _,_,v,i=compare_books(m,fr,days,f,y,"rehearsal");rows+=v;inf+=i
    table,crit=intervals(rows,inf,True)
    disposition={}
    for (m,fr),g in table.groupby(["market","frame"]):
        earned=(g.priced_trades.ge(20)&g.active_weeks.ge(10)&g.unknown_structure.eq(0)&
                g.unresolved_differences.eq(0)&g.joint_low.gt(0)).all()
        disposition[f"{m}_{fr}"]=held_fit(m,fr,earned)
    s.save_csv(s.ROOT/"REHEARSAL_GATE.csv",table)
    s.save(s.ROOT/"HELD_GATE.json",{"cells":disposition,"critical":crit,"all_new_forward_outcomes_unopened":True})
    print(disposition,flush=True)


def freeze():
    assert not list(s.ROOT.glob("FORWARD_*.parquet"))
    s.verify("MODEL_CODE.json")
    files=["MODEL_CODE.json","HELD_GATE.json","REHEARSAL_GATE.csv","IMPLEMENTATION_REVIEW.json","OPUS_IMPLEMENTATION.txt",
           "REVIEW_ACTIONS.md","ENGINEERING_CHECKS.json"]
    for m in s.MARKETS:
        for fr in s.FRAMES:
            stem=f"{m}_{fr}"
            files.extend([f"FIT_{stem}.joblib",f"CALL_{stem}.parquet",f"OOF_{stem}.parquet",f"HELD_{stem}.joblib",f"PROB_FITS_{stem}.csv"])
            for dom in (["adr","bid_only"] if m=="GBPUSD" else ["adr"]):files.append(f"PCALL_{stem}_{dom}.parquet")
    s.seal("FORWARD_LOCK.json",files,{"new_forward_labels_joined":0,"primary_value_contrasts":16})


if __name__=="__main__":
    if sys.argv[1]=="gate":gate()
    else:freeze()
