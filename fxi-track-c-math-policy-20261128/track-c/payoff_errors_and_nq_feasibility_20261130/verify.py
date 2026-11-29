"""Independently check the aggregate attribution against the parent's own book engine."""
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "ustech_5m_reward_risk_search_20261129"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10, equal_nan=True)


def main():
    lock = json.loads((HERE/"DESIGN_LOCK.json").read_bytes())
    for key, expected in lock["source_sha256"].items():
        assert digest(PARENT/key) == expected
    spec = importlib.util.spec_from_file_location("registered_economic_replay", PARENT/"economics/replay.py")
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)
    calls = pd.read_parquet(PARENT/"learn/2020_2021_FORECASTS.parquet").sort_values("t").reset_index(drop=True)
    paths = pd.concat([pd.read_parquet(PARENT/f"paths/PATHS_{y}.parquet") for y in (2020,2021)])
    dates = np.unique(calls.date_id)
    schedule = engine.build_schedule(dates, calls.date_id.to_numpy(), calls.t.to_numpy())
    book = engine.PathBook.from_rows(schedule, paths)
    years = pd.to_datetime(calls.date_id, unit="D").dt.year
    eligible = calls.eligible.to_numpy()
    bundle = {n:pd.read_csv(HERE/(n+".csv")) for n in ["PAYOFF_CLASSES","ERRORS","ECONOMICS","COUNTERFACTUALS","SINGLE_EDITS","CONCENTRATION"]}
    scores = pd.read_csv(PARENT/"reach/SCORES.csv").set_index("period")
    replay_count = 0
    rankings = 0
    class_counts = 0
    for policy, alias in (("ordinary","ordinary"),("augmented","plus")):
        actions = calls[alias+"_action"].to_numpy()
        orig = engine.replay(schedule,book,actions)
        assert not orig.unknown.any()
        for cost,field in (("normal","net_bps"),("stress","stress_bps")):
            L,S = book.net_bps.T[::-1] if cost=="normal" else book.stress_bps.T[::-1]
            known = np.isfinite(L) & np.isfinite(S)
            rank = np.sign(calls[alias+"_long_bps"].to_numpy()-calls[alias+"_short_bps"].to_numpy())
            for period in ("all","2020","2021"):
                scope = np.ones(len(calls),dtype=bool) if period=="all" else years.eq(int(period)).to_numpy()
                data = {k:df[df.model.eq(policy)&df.cost.eq(cost)&df.period.eq(period)] for k,df in bundle.items()}
                for label, extra in (("eligible",np.ones(len(calls),bool)),("nominated",actions!=0),
                                     ("accepted",np.isin(np.arange(len(calls)),orig.orders.row))):
                    mask = scope & eligible & extra
                    rows=data["PAYOFF_CLASSES"][data["PAYOFF_CLASSES"].cohort.eq(label)].set_index("long_short")
                    assert rows.rows.sum()==mask.sum() and rows.loc["unknown","rows"]==(mask & ~known).sum()
                    for name1,m1 in (("positive",L>0),("negative",L<0),("zero",L==0)):
                        for name2,m2 in (("positive",S>0),("negative",S<0),("zero",S==0)):
                            assert rows.loc[name1+"/"+name2,"rows"] == (mask & m1 & m2).sum()
                            class_counts+=1
                    mask &= known
                    delta=L[mask]-S[mask];sign=np.sign(delta);r=rank[mask]
                    credit=(1+r*sign)*.5
                    frame=pd.DataFrame({"date":calls.date_id[mask],"hit":credit,"weighted_hit":credit*abs(delta),"weight":abs(delta)})
                    date_means=frame.groupby("date").mean()
                    est=data["ERRORS"][data["ERRORS"].cohort.eq(label)].iloc[0]
                    near(est.equal_date_accuracy,date_means.hit.mean())
                    near(est.payoff_weighted_accuracy,date_means.weighted_hit.sum()/date_means.weight.sum())
                    if label=="eligible" and cost=="normal":
                        near(est.equal_date_accuracy,scores.loc[period,policy+"_side_accuracy_equal_day"])
                    rankings+=1
                accepted=orig.orders.row[scope[orig.orders.row]]
                old_pnl=getattr(orig.orders,field)[scope[orig.orders.row]]
                baseline=float(old_pnl.sum())
                eco=data["ECONOMICS"].iloc[0]
                near(eco.net_total_bp,baseline)
                assert eco.loser_other_side_positive+eco.loser_neither_side_positive==eco.losses
                near(eco.losing_bp_other_side_positive+eco.losing_bp_neither_positive,eco.total_losses_bp)
                near(eco.midpoint_gross_total_bp-eco.crossing_drag_bp-eco.commission_bp-eco.incremental_stress_bp,baseline)
                for hindsight,cf in data["COUNTERFACTUALS"].set_index("hindsight_change").iterrows():
                    alt=actions.copy()
                    for ix in np.flatnonzero(known & (actions!=0)):
                        if hindsight in ("veto_neither","both") and max(L[ix],S[ix])<=0: alt[ix]=0
                        elif hindsight in ("better_side","both") and L[ix]!=S[ix]: alt[ix]=1 if L[ix]>S[ix] else -1
                    rt=engine.replay(schedule,book,alt);keep=scope[rt.orders.row]
                    pay=getattr(rt.orders,field)[keep]
                    near(np.nansum(pay),cf.known_net_total_bp)
                    assert keep.sum()==cf.accepted and np.isnan(pay).sum()==cf.unknown
                    replay_count+=1
                changes={}
                for kind in ("pass","flip"):
                    gains=[]
                    for ix in accepted:
                        alt=actions.copy();alt[ix]=0 if kind=="pass" else -alt[ix]
                        rt=engine.replay(schedule,book,alt)
                        v=getattr(rt.orders,field)[scope[rt.orders.row]]
                        gains.append(v.sum()-baseline)
                        replay_count+=1
                    changes[kind]=np.array(gains)
                changes["better_of_pass_or_flip"]=np.fmax(changes["pass"],changes["flip"])
                for kind,values in changes.items():
                    row=data["SINGLE_EDITS"].set_index("edit").loc[kind]
                    near(np.nanmax(values),row.max_improvement_bp)
                    near(np.nanmedian(values),row.median_improvement_bp)
                    assert sum(baseline+values>=0)==row.edits_reaching_cash
    verified={"parent":lock["parent_sha256"],"strict_book_engine_sha256":lock["source_sha256"]["economics/replay.py"],
              "original_books_reproduced":2,"source_side_records":len(paths),"original_sessions":len(dates),
              "ranking_summaries_checked":rankings,"quadrant_cells_checked":class_counts,
              "parent_engine_counterfactual_replays":replay_count,"diagnostic_tables":{k:digest(HERE/(k+".csv")) for k in bundle}}
    output=HERE/"VERIFICATION.json"
    if output.exists():
        assert json.loads(output.read_bytes())==verified
    else:
        with output.open("x",encoding="utf8") as stream:json.dump(verified,stream,indent=2);stream.write("\n")
    print(verified["parent_engine_counterfactual_replays"],"parent-engine counterfactual replays checked")


if __name__ == "__main__":
    main()
