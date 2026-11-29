"""Earlier-only equal-reach grid search, matched model fits, and frozen side actions."""
from io import BytesIO
import sys

import fibonacci_data as d
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ARMS = ("price", "continuous", *d.GRID)
HEADS = (("hgb", 15), ("hgb", 30), ("hgb", 60), ("linear", 60))
EQ = {15: "eq15", 30: "eq30", 60: "eqmask"}
OFFSETS = (-.12, -.09, -.06, -.03, .03, .06, .09, .12)
TRAIN = int(pd.Timestamp("2016-12-19").value//60_000_000_000)
GATE = int(pd.Timestamp("2017-12-18").value//60_000_000_000)
OPT = dict(max_iter=24, max_leaf_nodes=7, min_samples_leaf=65, learning_rate=.075, l2_regularization=5.,
           early_stopping=False, random_state=291110)


def key(family, horizon, arm, cls):
    return f"{family}_{horizon}_{arm}_{cls}"


def classes(v):
    a = np.asarray(v)
    return np.where(a == 1, 0, np.where(a == 2, 1, np.where(a == 4, 2, -1)))


def choose_grid(t, y):
    """Use chronological earlier Brier in an outcome-blind first-visit reach menu."""
    f = t[t.side_aligned.eq(1)].copy()
    labels = pd.Series(y, index=t.index).loc[f.index].to_numpy()
    earlier = f.year.le(2014).to_numpy() & (labels >= 0)
    rank = f.year.ge(2015).to_numpy() & (labels >= 0)
    assert earlier.any() and rank.any()
    early_counts = np.bincount(labels[earlier], minlength=3)
    base = (early_counts+.5)/(early_counts.sum()+1.5)
    truth = np.eye(3)[labels[rank]]
    exact = f[d.E].to_numpy()
    first_exact = d.visit_flags(f, exact).sum(axis=0)
    report = []
    winning = []
    for i, reference in enumerate(first_exact):
        rows = []
        for delta in OFFSETS:
            mask = d.visit_flags(f, exact[:, i:i+1]+delta).ravel()
            reached = int(mask.sum())
            difference = abs(reached-reference)/max(10, reference)
            local = labels[earlier & mask]
            density = (np.bincount(local, minlength=3)+20*base)/(len(local)+20)
            prob = np.where(mask[rank, None], density, base)
            loss = float(((prob-truth)**2).sum(axis=1).mean())
            rows.append(dict(level=i, delta=delta, exact_reach=int(reference), candidate_reach=reached,
                             difference=difference, within_reach=bool(difference <= .20),
                             conditional_2013_14=len(local), scored_2015_16=int(rank.sum()), rank_brier=loss))
        pool = [a for a in rows if a["within_reach"]]
        if not pool:
            minimum = min(a["difference"] for a in rows)
            pool = [a for a in rows if a["difference"] == minimum]
        win = min(pool, key=lambda a: (a["rank_brier"], OFFSETS.index(a["delta"])))
        winning.append(win["delta"])
        report.extend([dict(row, selected=row is win) for row in rows])
    return winning, pd.DataFrame(report)


def matrix(f, arm, shifts):
    current = f.position.to_numpy()
    change1 = f.change_one.to_numpy()
    change2 = f.change_two.to_numpy()
    clean = lambda a: np.where(np.isfinite(a), a, np.nan)
    base = f[d.PRICE].to_numpy("float64")
    if arm == "price":
        return clean(base)
    geometry = f[d.GEOMETRY].to_numpy("float64")
    if arm == "continuous":
        a, b, c = np.clip(current, -3, 3), np.clip(change1, -3, 3), np.clip(change2, -3, 3)
        extras = np.column_stack((a*a, a*a*a, b*b, b*b*b, c*c, c*c*c, a*b, a*c, b*c, a*a*b,
                                  abs(a)*f.swing_age.to_numpy(), a*f.b_depth.to_numpy()))
    else:
        levels = d.levels(f, arm, shifts)
        p = np.exp(-.5*((current[:, None]-levels)/d.TOLERANCE)**2)
        q = np.exp(-.5*((f.previous_position.to_numpy()[:, None]-levels)/d.TOLERANCE)**2)
        extras = np.column_stack((p, p-q))
    return clean(np.column_stack((base, geometry, extras)))


def prepare(x):
    med = pd.DataFrame(x).median().fillna(0).to_numpy()
    raw = np.where(np.isnan(x), med, x)
    sd = raw.std(axis=0)
    return med, raw.mean(axis=0), np.where(sd > 1e-10, sd, 1.)


def transform(x, pre):
    med, mean, sd = pre
    absent = np.isnan(x)
    return np.column_stack(((np.where(absent, med, x)-mean)/sd, absent))


def train_model(x, y, weights, family):
    if family == "hgb":
        est, pre = HistGradientBoostingClassifier(**OPT), None
    else:
        pre = prepare(x)
        x = transform(x, pre)
        est = LogisticRegression(C=.25, max_iter=350)
    assert np.unique(y).size == 3
    return est.fit(x, y, sample_weight=weights), pre


def probabilities(model, x):
    est, pre = model
    return est.predict_proba(x if pre is None else transform(x, pre))


def issued_actions(panel, p, gate):
    long = panel.side.eq(1).to_numpy()
    short = ~long
    l, s = panel.loc[long, d.CLOCK_KEY], panel.loc[short, d.CLOCK_KEY]
    np.testing.assert_array_equal(l.to_numpy(), s.to_numpy())
    assert (gate[long] == gate[short]).all()
    direction = p[:, 0]-p[:, 1]
    a, b = direction[long], direction[short]
    threshold = max(0., float(np.quantile(np.maximum(a, b)[gate[long]], .90)))
    choice = np.where((a > b) & (a > threshold), 1, np.where((b > a) & (b > threshold), -1, 0))
    return choice.astype("int8"), threshold


def fit(m, frame):
    tag = f"{m}_{frame}"
    d.verify("REGISTRATION.json")
    d.verify(f"FEATURES_{tag}.json")
    f = d.load(d.ROOT/f"FEATURES_{tag}.parquet")
    clocks = f[f.side.eq(1)].copy()
    first_visit = d.common_visits(clocks)
    clocks["first_visit"] = first_visit
    f = f.merge(clocks[d.CLOCK_KEY+["first_visit"]], on=d.CLOCK_KEY, validate="many_to_one")
    tr = f[f.mature_minute.lt(TRAIN)].copy()
    prior = d.load(d.wave.bound(d.WAVE, f"PRIOR_{tag}.parquet"), columns=d.KEY+list(EQ.values()))
    tr = tr.merge(prior, on=d.KEY, validate="one_to_one", how="left", indicator=True)
    assert tr._merge.eq("both").all()
    shifts, grid = choose_grid(tr, classes(tr.eqmask))
    for arm in d.GRID:
        measure = d.visit_flags(clocks, d.levels(clocks, arm, shifts))
        for k in range(6):
            clocks[f"visited_{arm}_{k}"] = measure[:, k]
    issued = f[f.year.ge(2017)].copy()
    gate = issued.year.eq(2017).to_numpy() & issued.mature_minute.lt(GATE).to_numpy()
    forward = issued.year.ge(2018).to_numpy()
    assert gate.any() and forward.any()
    calls = issued.loc[forward, d.KEY+[
        "year", "decision_minute", "mature_minute", "first_visit", "sign", "side_aligned", "swing_age",
    ]].copy()
    types = issued.side.eq(1).to_numpy()
    actions = issued.loc[forward & types, d.CLOCK_KEY+["year", "decision_minute", "first_visit"]].copy()
    heads, numbers, forecasts = {}, [], {}
    for arm in ARMS:
        Xt, Xf = matrix(tr, arm, shifts), matrix(issued, arm, shifts)
        for family, horizon in HEADS:
            y = classes(tr[EQ[horizon]])
            known = y >= 0
            w = d.wave.weights(tr.loc[known, "date_id"])
            model = train_model(Xt[known], y[known], w, family)
            heads[(arm, family, horizon)] = model
            p = probabilities(model, Xf)
            assert (p >= 0).all() and np.allclose(p.sum(axis=1), 1.)
            threshold = np.nan
            if horizon == 60:
                action, threshold = issued_actions(issued, p, gate)
                actions[f"{family}_{arm}"] = action[forward[types]]
            for cls in range(3):
                forecasts[key(family, horizon, arm, cls)] = p[forward, cls].astype("float32")
            numbers.append({
                "market": m, "frame": frame, "arm": arm, "family": family, "horizon": horizon,
                "training_sides": int(known.sum()), "training_days": int(tr.loc[known, "date_id"].nunique()),
                "last_mature_minute": int(tr.loc[known, "mature_minute"].max()),
                "f0": int((y == 0).sum()), "f1": int((y == 1).sum()), "f2": int((y == 2).sum()),
                "gate_action_score_cut": threshold, "gate_clocks": int((gate & types).sum()),
                "forward_clocks": len(actions), "forward_visit_clocks": int(actions.first_visit.sum()),
            })
        print(m, frame, arm, int(known.sum()), flush=True)

    paths = [f"MODEL_{tag}.joblib", f"CALLS_{tag}.parquet", f"ACTIONS_{tag}.parquet",
             f"REACH_{tag}.csv", f"TRAIN_{tag}.csv", f"VISITS_{tag}.parquet"]
    buf = BytesIO()
    joblib.dump({"models": heads, "shifts": shifts, "price": d.PRICE, "geometry": d.GEOMETRY}, buf, compress=3)
    with (d.ROOT/paths[0]).open("xb") as dst:
        dst.write(buf.getbuffer())
    d.write(paths[1], pd.concat((calls, pd.DataFrame(forecasts, index=calls.index)), axis=1))
    d.write(paths[2], actions)
    d.write(paths[3], grid)
    d.write(paths[4], pd.DataFrame(numbers))
    d.write(paths[5], clocks[d.CLOCK_KEY+["year", "confirm_minute", "first_visit"]+
                            [name for name in clocks if name.startswith("visited_")]])
    d.seal(f"CALLS_{tag}.json", paths, forward_labels_joined=0, models=len(heads),
           first_visit_clocks=int(actions.first_visit.sum()), issued_out_of_sample=len(actions),
           matched_learned_levels=int((grid.selected & grid.within_reach).sum()))


def lock():
    artifacts = ["REGISTRATION.json", "fibonacci_fit.py", "fibonacci_score.py"]
    for m in d.MARKETS:
        for frame in d.FRAMES:
            tag = f"{m}_{frame}"
            feat, call = f"FEATURES_{tag}.json", f"CALLS_{tag}.json"
            artifacts += [feat, call, *d.verify(feat)["files"], *d.verify(call)["files"]]
    d.seal("FORECAST_LOCK.json", artifacts, new_forward_labels_joined=0, reserve="2022-01-01")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["fit", market, frame] if market in d.MARKETS and int(frame) in d.FRAMES:
            fit(market, int(frame))
        case ["lock"]:
            lock()
        case _:
            raise ValueError("Use fit MARKET FRAME or lock")
