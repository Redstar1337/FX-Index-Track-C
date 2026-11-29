"""Attribute the errors in one archived USTech bracket without fitting a model."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "ustech_5m_reward_risk_search_20261129"
KEY = ["date_id", "t", "config_id"]
SIDES = {-1: "short", 1: "long"}
FIELDS = ["status", "release_t", "entry_t", "gross_bps", "sided_bps", "net_bps", "stress_bps", "event_mask"]
COSTS = {"normal": "net_bps", "stress": "stress_bps"}
POLICIES = {"ordinary": "ordinary", "augmented": "plus"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(parent):
    design = json.loads((HERE / "DESIGN_LOCK.json").read_bytes())
    assert digest(HERE / "PROTOCOL.md") == design["protocol_sha256"]
    assert digest(parent / "DELIVERY.json") == design["parent_sha256"]
    for name, expected in design["source_sha256"].items():
        assert digest(parent / name) == expected, name
    assert json.loads((parent / "learn/2019_SELECTION.json").read_bytes())["selected_config_ids"] == [8]
    calls = pd.read_parquet(parent / "learn/2020_2021_FORECASTS.parquet").sort_values(KEY).reset_index(drop=True)
    calls["year"] = pd.to_datetime(calls.date_id, unit="D").dt.year
    paths = pd.concat([pd.read_parquet(parent / f"paths/PATHS_{yr}.parquet", columns=[*KEY, "side", *FIELDS]) for yr in (2020, 2021)])
    assert calls.config_id.eq(8).all() and calls.t.is_unique and set(calls.year) == {2020, 2021}
    assert calls.t.is_monotonic_increasing and len(paths) == 2 * len(calls)
    for side, name in SIDES.items():
        one = paths[paths.side.eq(side)].drop(columns="side").rename(columns={f: name + "_" + f for f in FIELDS})
        calls = calls.merge(one, on=KEY, validate="one_to_one", sort=False)
    assert len(calls) == 34506 and calls.date_id.nunique() == 486 and calls.eligible.sum() == 33148
    for side in SIDES.values():
        assert np.array_equal(calls.eligible, calls[side + "_status"].ne(0))
    return calls, pd.read_parquet(parent / "economics/ORDER_BOOKS.parquet"), pd.read_parquet(parent / "economics/SESSION_BOOKS.parquet")


def replay(frame, actions):
    """Match the parent's strict release clock and end-of-day halt after an unknown."""
    date = frame.date_id.to_numpy()
    times = frame.t.to_numpy()
    statuses = frame[["short_status", "long_status"]].to_numpy()
    releases = frame[["short_release_t", "long_release_t"]].to_numpy()
    accepted = []
    prev_day, busy, unknown = -1, -1, False
    for i in np.flatnonzero(actions):
        if date[i] != prev_day:
            prev_day, busy, unknown = date[i], -1, False
        if unknown or times[i] <= busy:
            continue
        side = int(actions[i])
        column = int(side == 1)
        status = int(statuses[i, column])
        assert side in SIDES and status != 0
        unknown = status in (2, 3)
        busy = releases[i, column]
        accepted.append((i, side))
    ids = np.array([i for i, _ in accepted], dtype=int)
    signs = np.array([s for _, s in accepted], dtype=int)
    result = frame.iloc[ids][["year", "date_id", "t"]].copy()
    result["side"] = signs
    for field in FIELDS:
        result[field] = frame[["short_" + field, "long_" + field]].to_numpy()[ids, (signs == 1).astype(int)]
    return result


def check_book(frame, book, orders, sessions, policy):
    old = orders.loc[orders.policy.eq(policy)].sort_values("t")
    fields = ["t", "side", "date_id", "status", "entry_t", "release_t", "net_bps", "stress_bps", "gross_bps", "sided_bps"]
    np.testing.assert_allclose(book[fields], old[fields], rtol=0, atol=0, equal_nan=True)
    days = sessions[sessions.policy.eq(policy)].sort_values("date_id")
    assert np.array_equal(days.date_id, np.unique(frame.date_id)) and not days.unknown.any()
    by_day = book.groupby("date_id")[["net_bps", "stress_bps"]].sum().reindex(days.date_id, fill_value=0.)
    np.testing.assert_allclose(by_day, days[["net_bps", "stress_bps"]], rtol=0, atol=1e-11)


def sign_name(series):
    return np.select([series.gt(0), series.lt(0)], ["positive", "negative"], default="zero")


def decision_rows(frame, policy, field):
    x = frame[frame.eligible].copy()
    x["long"] = x["long_" + field]
    x["short"] = x["short_" + field]
    x["paired"] = np.isfinite(x.long) & np.isfinite(x.short)
    x["action"] = x[policy + "_action"]
    x["rank"] = np.sign(x[policy + "_long_bps"] - x[policy + "_short_bps"])
    x["best_side"] = np.maximum(x.long, x.short)
    x["best"] = np.maximum(0, x.best_side)
    x["delta"] = (x.long - x.short).abs()
    x["credit"] = (1 + x["rank"] * np.sign(x.long - x.short)) / 2
    x["chosen"] = np.select([x.action.eq(1), x.action.eq(-1)], [x.long, x.short], default=0.)
    x["side_cost"] = np.where(x.action.ne(0) & x.best_side.gt(0), x.best_side - x.chosen, 0.)
    x["entry_cost"] = np.where(x.action.ne(0) & x.best_side.le(0), -x.chosen, 0.)
    x["pass_cost"] = np.where(x.action.eq(0), x.best, 0.)
    x["regret"] = x.best - x.chosen
    x["rank_cost"] = x.delta * (1 - x.credit)
    lm, sm = x.long_event_mask.astype(int), x.short_event_mask.astype(int)
    x["multiple_first_events"] = ((lm & (lm-1)) != 0) | ((sm & (sm-1)) != 0)
    assert x["rank"].notna().all()
    x["quadrant"] = np.where(x.paired, np.char.add(np.char.add(sign_name(x.long), "/"), sign_name(x.short)), "unknown")
    both = x[x.paired]
    np.testing.assert_allclose(both.side_cost + both.entry_cost + both.pass_cost, both.regret, rtol=0, atol=1e-12)
    return x


def period_rows(frame):
    yield "all", frame
    for year in (2020, 2021):
        yield str(year), frame[frame.year.eq(year)]


def summarize_ranking(f):
    pair = f[f.paired]
    weights = 1 / pair.groupby("date_id").t.transform("size")
    average = lambda values: np.average(values, weights=weights) if len(values) else np.nan
    delta_mass = (weights * pair.delta).sum()
    weighted_credit = (weights * pair.delta * pair.credit).sum()
    return dict(rows=len(f), paired=len(pair), unknown=len(f)-len(pair), paired_dates=pair.date_id.nunique(),
                known_cash_unknown_first_event=int(pair.multiple_first_events.sum()),
                long_pay_missing=int(f.long.isna().sum()), short_pay_missing=int(f.short.isna().sum()),
                equal_date_accuracy=average(pair.credit), clock_accuracy=pair.credit.mean(),
                payoff_weighted_accuracy=weighted_credit/delta_mass if delta_mass else np.nan,
                avg_rank_mistake_bp=average(pair.rank_cost), avg_abs_side_gap_bp=average(pair.delta),
                avg_enter_neither_bp=average(pair.entry_cost), avg_wrong_side_profitable_bp=average(pair.side_cost),
                avg_missed_by_passing_bp=average(pair.pass_cost), avg_oracle_shortfall_bp=average(pair.regret),
                sum_enter_neither_bp=pair.entry_cost.sum(), sum_wrong_side_profitable_bp=pair.side_cost.sum(),
                sum_missed_by_passing_bp=pair.pass_cost.sum(), sum_hindsight_shortfall_bp=pair.regret.sum(),
                predicted_rank_ties=int(pair["rank"].eq(0).sum()), realized_ties=int(pair.delta.eq(0).sum()))


def summarize_paid(f, book, cost_field, days):
    pay = book[cost_field]
    w, losses = pay[pay>0], -pay[pay<0].sort_values()
    total_loss = losses.sum()
    wrong = f.loc[f.index.intersection(book.index)]
    counterpart = np.where(wrong.action.eq(1), wrong.short, wrong.long)
    known = wrong.paired
    return dict(sessions=days, accepted=len(book), priced=int(pay.notna().sum()), accepted_dates=book.date_id.nunique(),
                unknown=int(pay.isna().sum()), wins=len(w), losses=len(losses), net_win_rate=len(w)/pay.count() if pay.count() else np.nan,
                average_win_bp=w.mean(), average_loss_abs_bp=losses.mean(),
                breakeven_win_rate_fixed_sizes=losses.mean()/(losses.mean()+w.mean()) if len(losses) and len(w) else np.nan,
                midpoint_gross_total_bp=book.gross_bps.sum(), crossing_drag_bp=(book.gross_bps-book.sided_bps).sum(),
                commission_bp=(book.sided_bps-book.net_bps).sum(), incremental_stress_bp=(book.net_bps-pay).sum(),
                net_total_bp=pay.sum(), net_bp_per_priced=pay.mean(), net_bp_per_scheduled_session=pay.sum()/days,
                bp_needed_to_cash=max(0,-pay.sum()), gross_positive_net_nonpositive=int(((book.gross_bps>0)&(pay<=0)).sum()),
                loser_other_side_positive=int((known & wrong.chosen.lt(0) & (counterpart>0)).sum()),
                loser_neither_side_positive=int((known & wrong.chosen.lt(0) & wrong.best_side.le(0)).sum()),
                losing_bp_other_side_positive=-wrong.loc[known & wrong.chosen.lt(0) & (counterpart>0),"chosen"].sum(),
                losing_bp_neither_positive=-wrong.loc[known & wrong.chosen.lt(0) & wrong.best_side.le(0),"chosen"].sum(),
                total_losses_bp=total_loss, top1_loss_share=losses.head(1).sum()/total_loss if total_loss else np.nan,
                top3_loss_share=losses.head(3).sum()/total_loss if total_loss else np.nan,
                top5_loss_share=losses.head(5).sum()/total_loss if total_loss else np.nan)


def alternative(frame, a, x, kind):
    altered = a.copy()
    trade = x[x.paired & x.action.ne(0)]
    if kind in ("better_side", "both"):
        flip = ((trade.action == 1) & (trade.short > trade.long)) | ((trade.action == -1) & (trade.long > trade.short))
        where = trade.index[flip]
        altered[where] *= -1
    if kind in ("veto_neither", "both"):
        altered[trade.index[trade.best_side <= 0]] = 0
    return replay(frame, altered)


def exact_one_edits(frame, a, book, period, field):
    dates = set(frame.date_id)
    original = book[field].sum()
    records = []
    for i, row in book.iterrows():
        if row.date_id not in dates:
            continue
        indices = frame.index[frame.date_id.eq(row.date_id)]
        daily = frame.loc[indices].reset_index(drop=True)
        index = indices.get_loc(i)
        base = book.loc[book.date_id.eq(row.date_id),field].sum()
        for kind in ("pass", "flip"):
            actions = pd.Series(a).loc[indices].to_numpy(copy=True)
            actions[index] = 0 if kind == "pass" else -actions[index]
            changed = replay(daily, actions)
            if changed[field].isna().any():
                records.append((i, kind, np.nan))
            else:
                records.append((i, kind, changed[field].sum() - base))
    edits = pd.DataFrame(records, columns=["slot","kind","gain"])
    out = []
    for name, g in (("pass",edits[edits.kind.eq("pass")]),("flip",edits[edits.kind.eq("flip")]),
                    ("better_of_pass_or_flip",edits.groupby("slot",as_index=False).gain.max())):
        out.append(dict(period=period, edit=name, base_bp=original, tested=len(g), known=int(g.gain.count()),
                        positive_edits=int(g.gain.gt(0).sum()), edits_reaching_cash=int((original+g.gain).ge(0).sum()),
                        max_improvement_bp=g.gain.max(), median_improvement_bp=g.gain.median()))
    return out


def run(parent):
    frame, old_orders, old_days = load(parent)
    results = {k:[] for k in ["PAYOFF_CLASSES","ERRORS","ECONOMICS","CONCENTRATION","COUNTERFACTUALS","SINGLE_EDITS"]}
    for label, model in POLICIES.items():
        action = frame[model+"_action"].to_numpy(dtype=int)
        base = replay(frame, action)
        check_book(frame, base, old_orders, old_days, label)
        for cost, column in COSTS.items():
            x = decision_rows(frame, model, column)
            variants = {k:alternative(frame, action, x, k) for k in ("better_side","veto_neither","both")}
            for period, f in period_rows(x):
                summary = dict(model=label, cost=cost, period=period)
                schedule = frame if period == "all" else frame[frame.year.eq(int(period))]
                paid = base.loc[base.index.intersection(schedule.index)]
                cohorts = {"eligible":f, "nominated":f[f.action.ne(0)], "accepted":f.loc[f.index.intersection(paid.index)]}
                for cohort, sub in cohorts.items():
                    key = dict(**summary, cohort=cohort)
                    results["ERRORS"].append(dict(**key, **summarize_ranking(sub)))
                    classes = [i+"/"+j for i in ("positive","negative","zero") for j in ("positive","negative","zero")]
                    for cls in classes+["unknown"]:
                        g=sub[sub.quadrant.eq(cls)]
                        results["PAYOFF_CLASSES"].append(dict(**key, long_short=cls, rows=len(g), dates=g.date_id.nunique(),
                            long_actions=int(g.action.eq(1).sum()), short_actions=int(g.action.eq(-1).sum()), passes=int(g.action.eq(0).sum()),
                            mean_long_bp=g.long.mean(), mean_short_bp=g.short.mean()))
                    g = sub.loc[sub.paired & sub.rank_cost.gt(0),"rank_cost"].sort_values(ascending=False)
                    for name,top in (("top1",1),("top3",3),("top5",5),("top_10pct",max(1,int(np.ceil(len(g)*.1))))):
                        results["CONCENTRATION"].append(dict(**key, rank_errors=len(g), concentration=name, largest_count=min(top,len(g)),
                            sum_rank_cost_bp=g.sum(), share=g.head(top).sum()/g.sum() if len(g) else np.nan))
                results["ECONOMICS"].append(dict(**summary, **summarize_paid(f,paid,column,schedule.date_id.nunique())))
                for name, altered in variants.items():
                    ab=altered[altered.date_id.isin(schedule.date_id)]
                    results["COUNTERFACTUALS"].append(dict(**summary, hindsight_change=name, accepted=len(ab),
                        unknown=int(ab[column].isna().sum()), known_net_total_bp=ab[column].sum(),
                        gain_vs_original_bp=ab[column].sum()-paid[column].sum(),
                        same_decision_clocks=len(set(ab.t)&set(paid.t)), net_bp_per_scheduled_session=ab[column].sum()/schedule.date_id.nunique()))
                results["SINGLE_EDITS"].extend(dict(model=label,cost=cost,**row) for row in exact_one_edits(schedule,action,paid,period,column))
    return {name:pd.DataFrame(rows) for name,rows in results.items()}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,default=PARENT)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for name, table in run(args.parent).items():
        target=args.out/(name+".csv")
        data=table.to_csv(index=False,lineterminator="\n",float_format="%.15g").encode()
        if target.exists():
            assert target.read_bytes()==data,target
        else:
            with target.open("xb") as f:f.write(data)
        print(name,len(table))
