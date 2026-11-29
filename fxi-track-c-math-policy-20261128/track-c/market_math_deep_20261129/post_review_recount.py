"""Independent outcome-level checks on the post-review sensitivities."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def close(left, right):
    np.testing.assert_allclose(left, right, atol=4e-8, rtol=1e-5)


def save(number, rows):
    target = ROOT / "reviews" / f"{number:02d}_POST_RECOUNT.json"
    raw = (json.dumps(rows, indent=2) + "\n").encode()
    if target.exists():
        assert target.read_bytes() == raw
    else:
        with target.open("xb") as out:
            out.write(raw)
    print(number, len(rows))


def event():
    folder = ROOT / "event_calendar_review"
    frame = pd.read_parquet(folder / "ASSESSED.parquet")
    assert not frame.duplicated(["date", "market"]).any() and frame.date.max() < "2022-01-01"
    observed = frame.dropna(subset=["matched_price", "matched_calendar", "natural_price",
                                    "natural_calendar", "state_rate", "calendar_blind_rate", "expansion"])
    pairs = pd.read_csv(folder / "PAIRED_BRIER.csv")
    result = []
    for market, available in observed.groupby("market"):
        roster = frame[frame.market == market]
        assert roster.date.nunique() == 971 and roster.scheduled.sum() == 31
        for scope, z in (("all", available), ("event", available[available.scheduled.eq(1)]),
                         ("ordinary", available[available.scheduled.eq(0)])):
            for alg, ref in (("natural_calendar", "natural_price"), ("natural_calendar", "state_rate"),
                             ("matched_calendar", "matched_price")):
                old_loss = (z.expansion-z[ref])**2
                new_loss = (z.expansion-z[alg])**2
                gain = (old_loss-new_loss).mean()
                pub = pairs[(pairs.market == market) & (pairs.scope == scope) & (pairs.test == alg)
                            & (pairs.control == ref) & (pairs.assignment == "resolved")].iloc[0]
                close(gain, pub.gain)
                assert len(z) == pub.days
                result.append(dict(market=market, scope=scope, fit=alg, control=ref, resolved=len(z),
                                   coordinates=len(roster), gain=float(gain), lo=float(pub.low), hi=float(pub.high)))
    save(8, result)


def capacity():
    folder = ROOT / "physical_capacity_review"
    assert (folder / "SCORE_LOCK.json").exists()
    adverse = pd.read_csv(folder / "PRIMARY_ADVERSE.csv")
    exact = pd.read_csv(folder / "PRIMARY_RESOLVED.csv")
    results = []
    keys = ["date_id","t","side","geometry"]
    for market in ("EURUSD","GBPUSD","USA500","USTech"):
        marks = pd.read_parquet(ROOT / "06_physical_probability" / f"LABELS_{market}.parquet",
                                filters=[("geometry","==",3)], columns=keys+["deadline","mask"])
        pivot = marks.pivot(index=keys, columns="deadline", values="mask").reset_index()
        calls = pd.read_parquet(folder / f"CALLS_{market}.parquet", filters=[("year",">=",2018)])
        data = calls.merge(pivot, on=keys, validate="one_to_one")
        assert len(data) == len(calls)
        up = np.zeros(len(data), dtype=bool)
        down = up.copy()
        live = np.ones(len(data), dtype=bool)
        for horizon in (15,30,60):
            mask = data[horizon].to_numpy(dtype=np.int64)
            up, down, live = ((up|live)&((mask&1)>0), (down|live)&((mask&2)>0), live&((mask&4)>0))
        allowed = np.column_stack([up,down,live])
        grade = allowed.any(axis=1)
        unique = allowed.sum(axis=1) == 1
        assert np.array_equal(grade, data[60].to_numpy()>0)
        for rounds in (160,320):
            losses = {}
            for name in ("residual","direct"):
                p = data[[f"{name}_{rounds}_{i}" for i in range(3)]].to_numpy(dtype=float)
                p /= p.sum(axis=1, keepdims=True)
                losses[name] = (p*p).sum(axis=1)[:,None] + 1. - 2.*p
            delta = losses["direct"]-losses["residual"]
            worst = np.min(np.where(allowed[grade],delta[grade],np.inf),axis=1)
            known = delta[np.flatnonzero(unique),np.argmax(allowed[unique],axis=1)]
            for kind, publication, use, values in (("adverse",adverse,grade,worst),("resolved",exact,unique,known)):
                gain = pd.Series(values,index=data.date_id.to_numpy()[use]).groupby(level=0).mean().mean()
                row = publication[(publication.market==market)&(publication.rounds==rounds)].iloc[0]
                assert int(grade.sum())==row.paid_sides and int(unique.sum())==row.resolved_sides
                close(gain,row.gain)
                results.append(dict(market=market, rounds=rounds, assignment=kind, rows=int(use.sum()),
                                    gain=float(gain), lo=float(row.low), hi=float(row.high)))
    save(6,results)


def solver():
    folder = ROOT / "stack_solver_review"
    assert (folder / "SCORE_SEAL.json").exists()
    forecasts = pd.read_parquet(folder / "FORECASTS.parquet")
    pairs = pd.read_csv(folder / "PAIRED.csv")
    results = []
    for (market, clock, scope), view in forecasts.groupby(["market","frame","scope"]):
        actual = pd.read_parquet(ROOT / "17_combinations" / f"FORWARD_{market}.parquet",
                                 columns=["market","t","label"])
        c = view[view.feature_supported].merge(actual, on=["market","t"], validate="one_to_one")
        c = c[c.label.notna()].copy()
        outcome = np.eye(3)[c.label.to_numpy(int)]
        scores = {}
        for name in ("best_single","original_additive","converged_additive","original_full","converged_full"):
            p = c[[f"{name}_p{i}" for i in range(3)]].to_numpy()
            scores[name] = pd.Series(((p-outcome)**2).sum(axis=1), index=c.date_id).groupby(level=0).mean()
        for test, control in (("additive","best_single"),("full","additive")):
            series = {}
            for fitting in ("original","converged"):
                left = scores[control if control == "best_single" else f"{fitting}_{control}"]
                series[fitting] = left - scores[f"{fitting}_{test}"]
            series["converged_minus_original"] = series["converged"] - series["original"]
            for fitting, values in series.items():
                row = pairs[(pairs.market == market) & (pairs.scope == scope) & (pairs.frame == clock)
                            & (pairs.population == "all") & (pairs.test == test) & (pairs.control == control)
                            & (pairs.solver == fitting)].iloc[0]
                assert row.graded == len(c) and row.days == len(values)
                close(values.mean(), row.gain)
                results.append(dict(market=market, clock=int(clock), scope=scope, test=test,
                                    control=control, solver=fitting, resolved=len(c), gain=float(values.mean()),
                                    lo=float(row.low), hi=float(row.high)))
    save(17, results)


if __name__ == "__main__":
    for number in sys.argv[1:]:
        {"6": capacity, "8": event, "17": solver}[number]()
