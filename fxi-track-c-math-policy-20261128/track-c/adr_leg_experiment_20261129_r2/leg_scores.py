"""Scored forward books, protected path profiles, relative action and opportunity evidence."""
import sys
import numpy as np
import pandas as pd
import joblib
import leg_sources as s
from ledger import action_vector,arrays,compare_books,compile_book,daily_book,intervals,held_x,get_rows,block_stats,unknowns
from leg_models import regr_predict
import leg_attribution as attribution
import leg_probability as probability


def policy_metrics(m,fr,name,tr,days,f,book=True):
    use=tr[tr.selected] if book else tr
    outputs=[]
    for period in ("all","2018","2019","2020","2021","ex2020"):
        ds=days if period=="all" else days[days.year.ne(2020) if period=="ex2020" else days.year.eq(int(period))]
        ff=f[f.date_id.isin(ds.date_id)]
        t=use[use.date_id.isin(ds.date_id)]
        for side in ("both","long","short"):
            v=t if side=="both" else t[t.side.eq(1 if side=="long" else -1)]
            fills=v[v.status.isin([1,2])]
            priced=fills[fills.value.notna()]
            unresolved=v[v.value.isna()]
            known=v.value.sum()
            by=v.groupby("date_id").value.sum().reindex(ds.date_id,fill_value=0)
            bad=set(unresolved.date_id)
            exact=by[~by.index.isin(bad)]
            standing_finite=v[["standing_lo","standing_hi"]].notna().all(axis=1)
            outputs.append(dict(market=m,frame=fr,policy=name,accounting="one_position" if book else "independent",
                period=period,side=side,sessions=len(ds),parents=len(ff),instructions=len(v),fills=len(fills),priced_fills=len(priced),
                known_nonfills=int(v.status.eq(0).sum()),unresolved=len(unresolved),unresolved_sessions=len(bad),
                active_days=v.date_id.nunique(),cash_days=len(ds)-v.date_id.nunique(),priced_trade_days=priced.date_id.nunique(),
                confirmed_positive_sessions=int(exact.gt(0).sum()),possible_positive_sessions=int(exact.gt(0).sum())+len(bad),
                known_net_bps_per_session=known/len(ds),known_net_bps_per_parent=known/len(ff) if len(ff) else np.nan,
                net_bps_per_priced=priced.value.mean(),mean_net_r=(priced.value*priced.entry_px/(1e4*priced.risk_px)).mean(),
                positive_trades=int(priced.value.gt(0).sum()),negative_trades=int(priced.value.lt(0).sum()),
                zero_trades=int(priced.value.eq(0).sum()),average_winner=priced.loc[priced.value.gt(0),"value"].mean(),
                average_loser=priced.loc[priced.value.lt(0),"value"].mean(),p05_net_r=(priced.value*priced.entry_px/(1e4*priced.risk_px)).quantile(.05),
                fifth_pct_exact_day=exact.quantile(.05) if len(exact) else np.nan,
                known_stress_bps_per_session=v.stress.sum()/len(ds) if name not in ("early_exit","hold_one","learned_exit") else np.nan,
                standing_lower_subtotal_per_session=v.standing_lo.sum()/len(ds) if name not in ("early_exit","hold_one","learned_exit") else np.nan,
                standing_upper_subtotal_per_session=v.standing_hi.sum()/len(ds) if name not in ("early_exit","hold_one","learned_exit") else np.nan,
                unknown_standing=int((~standing_finite).sum()),
                erase_known_net_bps_per_unknown=(-known/len(unresolved)) if len(unresolved) else np.nan))
    return outputs


def path_profiles(m,fr,yy):
    rows=[]
    for aid,route in enumerate(s.ROUTES):
        y=yy[aid]
        for side,b in y.groupby("side"):
            fills=b[b.status.isin([1,2])]
            risk=1e4*fills.risk_px/fills.entry_px
            v=fills[fills.adr.notna()]
            row=dict(market=m,frame=fr,route=route,side=int(side),parents=len(b),fills=len(fills),
                known_nonfills=int(b.status.eq(0).sum()),unknown_entry_or_pending=int(b.status.isin([3,4]).sum()),
                invalidation_at_entry=int((b.reason.eq(1)&b.status.eq(0)).sum()),
                invalidation_in_delay=int((b.reason.eq(6)&b.status.eq(0)).sum()),
                possible_only_invalidation_in_delay=int((b.reason.eq(7)&b.status.eq(0)).sum()),
                gap_stops=int(fills.reason.eq(2).sum()),minute_stops=int(fills.reason.eq(3).sum()),
                scheduled_flat=int(fills.reason.eq(4).sum()),unpriced=int(fills.net.isna().sum()),
                fill_delay_from_parent_minutes=(fills.open_minute+fills.entry_i-fills.decision).median(),
                median_planned_risk_bps=risk.median(),risk_25bps=risk.quantile(.25),risk_75bps=risk.quantile(.75),
                adr_fills=len(v),median_risk_adr=(v.risk_px/v.adr).median(),median_mfe_lower_adr=(v.mfe_lo/v.adr).median(),
                mfe_upper_unbounded=int(np.isinf(v.mfe_hi).sum()),median_mae_before_possible_failure_adr=(v.mae_px/v.adr).median(),
                normal_bps_known_per_parent=b.net.sum()/len(b),median_positive_peak_efficiency=v[v.mfe_lo>0].peak_eff.median(),
                median_minutes_to_positive_close_peak_covered=v[v.peak_age>0].peak_age.median(),
                median_minutes_to_priced_exit=fills.cash_age.median(),common60_mean_bps=fills.free60.mean(),common60_known=fills.free60.notna().sum(),
                common_eod_mean_bps=fills.free_eod.mean(),common_eod_known=fills.free_eod.notna().sum(),
                median_common60_unprotected_mfe_adr=(v.loc[v.common60_complete.eq(1),"common60_mfe"]/v.loc[v.common60_complete.eq(1),"adr"]).median())
            for tag in ("010","020","025","030","050"):
                rr=v[v["first_"+tag].ge(0)]
                row["certified_"+tag]=len(rr)
                row["median_wait_"+tag]=(rr["first_"+tag]-rr.entry_i).median()
                row["median_adverse_before_"+tag]=(rr["prior_adverse_"+tag]/rr.adr).median()
                row["median_adverse_through_"+tag]=(rr["through_adverse_"+tag]/rr.adr).median()
                row["median_efficiency_at_close_"+tag]=rr["close_eff_"+tag].median()
            rows.append(row)
    return rows


def held_checks(m,fr,days,f,books,yy,parents):
    out=[];b=books["structure"]
    original=b[b.selected&b.status.isin([1,2])]
    at=original[original.held.eq(1)]
    for a,b0 in (("held_now","net"),("held_one","net"),("held_one","held_now")):
        known=at[a].notna()&at[b0].notna()
        delta=at.loc[known,a]-at.loc[known,b0]
        out.append(dict(market=m,frame=fr,alternative=a,control=b0,original_fills=len(original),observable_held=len(at),
            matched_priced=int(known.sum()),unknown_pairs=int((~known).sum()),mean_delta_bps=delta.mean(),
            losses_reduced=int(((at.loc[known,b0]<0)&(delta>0)).sum()),
            original_winners_retained=int(((at.loc[known,b0]>0)&(at.loc[known,a]>0)).sum()),
            original_winners=int((at.loc[known,b0]>0).sum()),delta_per_original_fill=delta.sum()/max(1,len(original))))
    book={}
    for label,mode in (("early_exit","now"),("hold_one","one")):
        book[label]=compile_book(f,f.structure.to_numpy(),yy,mode)
    gp=joblib.load(s.ROOT/f"HELD_{m}_{fr}.joblib")
    if gp["models"] is not None:
        tr=get_rows(f.structure.to_numpy(),yy)
        tr=tr[tr.held.eq(1)]
        answer=np.zeros(len(f),int)
        if len(tr):
            x=held_x(parents,tr)
            pay=np.column_stack([np.zeros(len(tr)),*[regr_predict(model,x) for model in gp["models"]]])
            answer[tr._index.to_numpy(int)]=pay.argmax(axis=1)
        book["learned_exit"]=compile_book(f,f.structure.to_numpy(),yy,"learned",answer)
    return out,book


def score():
    s.verify("FORWARD_LOCK.json")
    allmetrics=[];primary=[];influence=[];daily=[];paths=[];held=[];coverage=[]
    opportunities=[];matches=[];prob_scores=[];pformal=[];pinf=[];cal=[]
    for m in s.MARKETS:
        s.verify(f"FORWARD_SEAL_{m}.json")
        all_dates=pd.read_parquet(s.ROOT/f"SESSIONS_{m}.parquet")
        dates=all_dates[all_dates.year.ge(2018)&all_dates.admitted].copy()
        for fr in s.FRAMES:
            calls=pd.read_parquet(s.ROOT/f"CALL_{m}_{fr}.parquet")
            calls=calls[calls.year.ge(2018)].sort_values("decision").reset_index(drop=True)
            parents=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet").set_index("pid").loc[calls.pid].reset_index()
            lab=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet")
            yy=arrays(calls,lab)
            assert len(lab)==len(calls)*3 and yy[0].status.notna().all()
            books,ds,rows,inf=compare_books(m,fr,dates,calls,yy,"forward")
            primary+=rows;influence+=inf
            hh,extras=held_checks(m,fr,dates,calls,books,yy,parents)
            held+=hh
            for name,b in {**books,**extras}.items():
                allmetrics+=policy_metrics(m,fr,name,b,dates,calls)
                if name in ("break","retest","structure","price"):
                    allmetrics+=policy_metrics(m,fr,name,b,dates,calls,False)
                day=ds[name] if name in ds else daily_book(b,dates)
                daily.append(day.assign(market=m,frame=fr,policy=name))
                if name in ("structure","price","hash"):
                    s.save_frame(s.ROOT/f"BOOK_{m}_{fr}_{name}.parquet",b)
            paths+=path_profiles(m,fr,yy)
            attribution.analyze(m,fr,dates,books,parents,opportunities,matches)
            probability.score(m,fr,parents,yy,prob_scores,pformal,pinf,cal)
            for yr,grid in all_dates[all_dates.year.ge(2018)].groupby("year"):
                admitted=grid[grid.admitted];c=calls[calls.year.eq(yr)]
                coverage.append(dict(market=m,frame=fr,year=yr,scheduled_calendar_rows=len(grid),excluded=int((~grid.admitted).sum()),
                    eligible_sessions=len(admitted),parent_days=c.date_id.nunique(),parents=len(c),primary_adr_sessions=admitted.adr.notna().sum(),
                    strict_adr_sessions=admitted.strict.notna().sum(),bid_only_adr_sessions=admitted.bid_only.notna().sum(),adr_parents=c.adr.notna().sum()))
            print(m,fr,"scored",len(calls),flush=True)
    contrasts,critical=intervals(primary,influence)
    registry=[]
    for (m,fr),g in contrasts.groupby(["market","frame"]):
        st=g[[str(y) for y in range(2018,2022)]].gt(0).sum(axis=1)
        points=(g.gain.gt(0)&st.ge(3)).all()
        positive=points and g.joint_low.gt(0).all()
        exact=g.unresolved_differences.eq(0).all()
        mets=pd.DataFrame(allmetrics)
        r=mets[(mets.market==m)&(mets.frame==fr)&(mets.policy=="structure")&(mets.accounting=="one_position")&
               (mets.period=="all")&(mets.side=="both")].iloc[0]
        robust=exact and r.known_stress_bps_per_session>0 and r.unknown_standing==0 and r.standing_lower_subtotal_per_session>0
        tier="economic_research_lead" if positive and robust else "provisional_known_subtotal" if positive else "no_economic_lead"
        registry.append(dict(market=m,frame=fr,tier=tier,point_positive_and_stable=bool(points),complete=bool(exact),
            cash_net=g[g.control.eq("cash")].gain.iloc[0],cash_lower=g[g.control.eq("cash")].joint_low.iloc[0],
            price_lift=g[g.control.eq("price")].gain.iloc[0],price_lower=g[g.control.eq("price")].joint_low.iloc[0],
            priced=int(r.priced_fills),unknown=int(r.unresolved)))
    for name,df in (("PRIMARY_CONTRASTS",contrasts),("REGISTRY",pd.DataFrame(registry)),("ECONOMICS",pd.DataFrame(allmetrics)),
        ("PATH_PROFILES",pd.DataFrame(paths)),("HELD_COMPARISONS",pd.DataFrame(held)),("COVERAGE",pd.DataFrame(coverage))):
        s.save_csv(s.ROOT/(name+".csv"),df)
    s.save_frame(s.ROOT/"DAILY_BOOKS.parquet",pd.concat(daily,ignore_index=True))
    attribution.finish(opportunities,matches)
    ps=probability.finish(prob_scores,pformal,pinf,cal)
    s.save(s.ROOT/"RESULTS.json",dict(cells=len(registry),primary_comparisons=len(contrasts),critical=critical,
        economic_tiers=pd.Series([r["tier"] for r in registry]).value_counts().to_dict(),probability=ps,
        held_gates={k:v["state"] for k,v in s.load(s.ROOT/"HELD_GATE.json")["cells"].items()}))
    print(pd.DataFrame(registry)[["market","frame","tier","cash_net","price_lift","priced","unknown"]].to_string(index=False))


if __name__=="__main__":
    score()
