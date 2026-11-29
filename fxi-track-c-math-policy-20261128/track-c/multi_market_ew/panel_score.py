"""Evaluate the registered arm/cell matrix with a joint calendar-week bootstrap."""

import numpy as np
import pandas as pd

from bind_inputs import FRAMES, ROOT, SYMBOLS, YEARS, digest, load, save
from panel_market import save_csv

HYPOTHESES={"generic":["fibonacci","price","swing","ordinary"],
            "ew":["ew_fibonacci","price","ew_geometry","ew_ordinary"]}


def load_book():
    predictions=[]
    for year in YEARS:
        seal=load(ROOT/f"FORECAST_SEAL_{year}.json")
        for name,h in seal["files"].items():
            assert digest(ROOT/name)==h
        predictions.append(pd.read_parquet(ROOT/f"FORECASTS_{year}.parquet"))
    outcomes=[]
    for market in SYMBOLS:
        r=load(ROOT/f"SETTLEMENT_{market}.json")
        assert digest(ROOT/r["file"])==r["sha256"]
        quotes=pd.read_parquet(ROOT/r["file"])
        quotes.insert(0,"market",market)
        outcomes.append(quotes)
    p=pd.concat(predictions,ignore_index=True)
    y=pd.concat(outcomes,ignore_index=True)
    assert not p.duplicated(["market","frame","decision_ms","arm"]).any()
    eligible=p[p.eligible].copy()
    b=eligible.merge(y,on=["market","decision_ms"],how="left",validate="many_to_one",indicator=True)
    assert b["_merge"].eq("both").all() and len(b)==len(eligible)
    for measure in ("net","gross","spread","slip","fee"):
        b["book_"+measure]=np.select([b.side.eq(1),b.side.eq(-1)],
                                     [b["long_"+measure],b["short_"+measure]],default=0.)
    b["week"]=pd.to_datetime(b.decision_ms,unit="ms",utc=True).dt.strftime("%G-%V")
    return p,b


def arm_row(period,group):
    selected=group.side.ne(0)
    priced=selected & group.book_net.notna()
    supported=group.state.eq("supported")
    active=group.ew_state.eq("active")
    graded=group[group.up.notna() & supported]
    n=len(group)
    aggregate={k:float(group["book_"+k].sum()) for k in ("gross","spread","slip","fee","net")}
    np.testing.assert_allclose(aggregate["net"],aggregate["gross"]-aggregate["spread"]-aggregate["slip"]-aggregate["fee"],atol=1e-7)
    return {"period":period,"eligible":n,"prefix_supported":int(supported.sum()),"ew_basis":int(active.sum()),
            "forecast_graded":len(graded),"mid_up":int(graded.up.sum()),"mid_ties":int(graded.move.eq(0).sum()),
            "brier":(graded.p_up-graded.up).pow(2).mean(),"move_mae_bps":(graded.move_hat-graded.move).abs().mean(),
            "long":int(group.side.eq(1).sum()),"short":int(group.side.eq(-1).sum()),"flat":int((~selected).sum()),
            "orders":int(selected.sum()),"witnessed_fills":int((selected&group.entry_seen).sum()),"priced":int(priced.sum()),
            "unknown_entry":int((selected&~group.entry_seen).sum()),
            "unknown_exit_after_entry":int((selected&group.entry_seen&~group.exit_seen).sum()),
            "unresolved":int((selected&~priced).sum()),"participation_pct":100*selected.mean(),
            "known_net_bps_per_eligible":aggregate["net"]/n,"known_net_bps_per_priced":group.loc[priced,"book_net"].mean(),
            "active_orders":int((active & selected).sum()),"active_opportunity_net_bps":group.loc[active,"book_net"].sum()/max(1,int(active.sum())),
            **{"subtotal_bps_"+k:v for k,v in aggregate.items()}}


def main():
    raw,b=load_book()
    counts=raw[raw.arm.eq("price")].groupby(["market","frame","year","eligible","calendar_reason","state","ew_state"]).size()
    save_csv(ROOT/"COVERAGE.csv",counts.rename("clocks").reset_index())
    arms=[]
    for (market,frame,arm),g in b.groupby(["market","frame","arm"]):
        for period,sub in [(str(y),g[g.year.eq(y)]) for y in YEARS]+[("all",g)]:
            arms.append({"market":market,"frame":int(frame),"arm":arm,**arm_row(period,sub)})
    score=pd.DataFrame(arms)
    save_csv(ROOT/"SCORECARD.csv",score)
    comparisons=[]
    weeks=sorted(b.week.unique())
    weekly_num,weekly_den,keys=[],[],[]
    changed=[]
    for (market,frame),g in b.groupby(["market","frame"]):
        cash=g.pivot(index="decision_ms",columns="arm",values="book_net")
        side=g.pivot(index="decision_ms",columns="arm",values="side")
        meta=g[g.arm=="price"].set_index("decision_ms").loc[cash.index]
        triples=meta.ew_state.eq("active")
        measures={}
        for family,(main_arm,*controls) in HYPOTHESES.items():
            measures[(family,"absolute")]=cash[main_arm]
            for control in controls:
                diff=(cash[main_arm]-cash[control]).mask(side[main_arm].eq(side[control]),0.)
                measures[(family,"minus_"+control)]=diff
        measures[("descriptive","ew_minus_generic")]=(cash.ew_fibonacci-cash.fibonacci).mask(side.ew_fibonacci.eq(side.fibonacci),0.)
        for (family,name),v in measures.items():
            for period,mask in [(str(y),meta.year.eq(y)) for y in YEARS]+[("all",np.ones(len(meta),dtype=bool))]:
                sub=v[mask]
                comparisons.append({"market":market,"frame":int(frame),"family":family,"comparison":name,"period":period,
                                    "eligible":len(sub),"unresolved":int(sub.isna().sum()),"known_bps_per_eligible":sub.sum()/len(sub)})
            weekly=v.fillna(0).groupby(meta.week).sum().reindex(weeks,fill_value=0)
            num=meta.groupby("week").size().reindex(weeks,fill_value=0)
            weekly_num.append(weekly.to_numpy())
            weekly_den.append(num.to_numpy())
            keys.append((market,int(frame),family,name))
        diff=(side.ew_fibonacci!=side.ew_ordinary)
        assert not (diff & ~triples).any()
        assert (side.loc[~triples,"ew_fibonacci"]==side.loc[~triples,"swing"]).all()
        for control in ("ew_geometry","ew_ordinary","swing","fibonacci"):
            d=side.ew_fibonacci.ne(side[control])
            delta=(cash.ew_fibonacci-cash[control]).mask(~d,0.)
            changed.append({"market":market,"frame":int(frame),"control":control,"ew_active":int(triples.sum()),
                            "actions_changed":int(d.sum()),"active_actions_changed":int((d&triples).sum()),
                            "paired_unresolved":int(delta.isna().sum()),
                            "known_delta_bps_per_active":delta[triples].sum()/max(1,int(triples.sum()))})
    comp=pd.DataFrame(comparisons)
    save_csv(ROOT/"ANNUAL_CONTRASTS.csv",comp)
    save_csv(ROOT/"EW_ACTION_CHANGES.csv",pd.DataFrame(changed))
    den=np.column_stack(weekly_den)
    num=np.column_stack(weekly_num)
    rng=np.random.default_rng(20261128)
    ids=rng.integers(0,len(weeks),size=(2000,len(weeks)))
    weights=np.zeros((len(ids),len(weeks)),dtype=np.int32)
    np.add.at(weights,(np.arange(len(ids))[:,None],ids),1)
    draws=(weights@num)/(weights@den)
    observed=num.sum(axis=0)/den.sum(axis=0)
    sd=draws.std(axis=0,ddof=1)
    primary=np.array([k[2]!="descriptive" for k in keys])
    assert int(primary.sum())==64
    nonconstant=sd>1e-14
    selected=primary&nonconstant
    max_t=np.max(np.abs((draws[:,selected]-observed[selected])/sd[selected]),axis=1)
    critical=float(np.quantile(max_t,.95))
    total=comp[comp.period=="all"].set_index(["market","frame","family","comparison"])
    rows=[]
    for i,key in enumerate(keys):
        market,frame,family,name=key
        source=total.loc[key]
        np.testing.assert_allclose(source.known_bps_per_eligible,observed[i],atol=1e-12)
        lo,hi=np.quantile(draws[:,i],[.025,.975])
        margin=critical*sd[i] if nonconstant[i] else 0.
        rows.append({"market":market,"frame":frame,"family":family,"comparison":name,"eligible":int(source.eligible),
             "unresolved":int(source.unresolved),"known_bps_per_eligible":observed[i],"pointwise_low":lo,"pointwise_high":hi,
             "joint_low":observed[i]-margin if primary[i] else np.nan,"joint_high":observed[i]+margin if primary[i] else np.nan})
    ci=pd.DataFrame(rows)
    save_csv(ROOT/"INTERVALS.csv",ci)
    cells=[]
    for market in SYMBOLS:
        for frame in FRAMES:
            group=score[(score.market==market)&score.frame.eq(frame)]
            by_arm=group[group.period=="all"].set_index("arm")
            for family,(arm,*_) in HYPOTHESES.items():
                tests=ci[(ci.market==market)&ci.frame.eq(frame)&ci.family.eq(family)]
                positive=int(group[(group.period!="all")&group.arm.eq(arm)].known_net_bps_per_eligible.gt(0).sum())
                passed=bool(tests.joint_low.gt(0).all() and tests.unresolved.sum()==0 and positive>=3)
                a=by_arm.loc[arm]
                cells.append({"market":market,"frame":frame,"family":family,"calendar_eligible":int(a.eligible),
                    "prefix_supported":int(a.prefix_supported),"ew_basis":int(a.ew_basis),"orders":int(a.orders),
                    "priced":int(a.priced),"unresolved_orders":int(a.unresolved),"known_bps_per_eligible":a.known_net_bps_per_eligible,
                    "abs_joint_low":float(tests.loc[tests.comparison=="absolute","joint_low"].iloc[0]),
                    "abs_joint_high":float(tests.loc[tests.comparison=="absolute","joint_high"].iloc[0]),
                    "positive_years":positive,"advance":passed})
    cells=pd.DataFrame(cells)
    save_csv(ROOT/"DECISIONS.csv",cells)
    summary={"calendar_weeks":len(weeks),"scheduled_cell_clocks":len(raw)//7,"eligible_cell_clocks":len(b)//7,
             "market_clock_pairs":8,"annual_arm_predictions":224,"arm_forecast_rows":len(raw),"primary_tests":64,
             "bootstrap_draws":2000,"max_t_95":critical,"entry_decisions":len(cells),
             "gates_passed":int(cells.advance.sum()),"gate_passes":cells[cells.advance][["market","frame","family"]].to_dict("records")}
    save(ROOT/"RESULTS.json",summary)
    print(summary)


if __name__=="__main__":
    main()
