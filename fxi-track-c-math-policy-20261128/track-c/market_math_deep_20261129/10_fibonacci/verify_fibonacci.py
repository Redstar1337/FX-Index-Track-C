"""Independent cutoff, exact-price, first-visit, cost and score readback."""
from decimal import Decimal
import sys

import fibonacci_data as d
import joblib
import numpy as np
import pandas as pd
from pivot_inventory import inventory_pivots


def observed(tape, day):
    ix = tape.index.get_indexer(np.arange(day.open_minute, day.close_minute, dtype="int64")*60_000)
    index = np.maximum(ix, 0)
    seen = (ix >= 0) & tape.valid[index]
    x = tape.x
    if tape.market == "USTech":
        seen &= x["ask_open"][index] > x["bid_open"][index]
    keys = [f"{sid}_{label}" for sid in ("bid","ask") for label in ("open","high","low","close")]
    values = np.column_stack([x[k][index] for k in keys])
    values[~seen] = np.nan
    return values


def prefix_pivots(data, market, frame, open_minute, t):
    blocks = data[:t, :4].reshape(-1, frame, 4)
    missing = np.flatnonzero(np.any(~np.isfinite(blocks), axis=(1,2)))
    start = 1+int(missing.max()) if len(missing) else 0
    has = blocks[start:]
    prices = np.column_stack((has[:,0,0], has[:,:,1].max(axis=1), has[:,:,2].min(axis=1), has[:,-1,3]))
    places = 5 if market == "EURUSD" else 3
    rows = [[d.stamp(open_minute+(start+j+1)*frame), *[f"{px:.{places}f}" for px in fields]]
            for j, fields in enumerate(prices)]
    last = len(rows)-1
    # Append a future candle containing extreme changes. The prefix API must ignore it.
    future = [d.stamp(open_minute+t+frame), "90", "20000", "0.01", "125"]
    inv = inventory_pivots(rows, as_of=last, radii=(2,))
    assert inventory_pivots(rows+[future], as_of=last, radii=(2,)) == inv
    groups = {}
    for p in inv:
        groups.setdefault(p.index+2, []).append(p)
    stack = []
    ready = None
    for k, g in sorted(groups.items()):
        if len(g) != 1 or g[0].support[0].equal_extrema:
            stack.clear()
            ready = None
            continue
        point = g[0]
        if stack and stack[-1].polarity == point.polarity:
            extreme = max if point.polarity == "H" else min
            if point.price == stack[-1].price or point.price != extreme(point.price, stack[-1].price):
                continue
            stack[-1] = point
        else:
            stack = (stack+[point])[-3:]
        ready = k
    assert ready is not None and len(stack) == 3 and ready < last
    return stack, ready, start, prices


def physical_prices(rows):
    p0, a, b = (p.price for p in rows)
    step = a-p0
    l = [a-step*Decimal("0.382"), a-step*Decimal("0.618")]
    return [float(z) for z in l+[b+step*Decimal(q) for q in ("0.618","1","1.236","1.618")]]


def first_visits(basis_rows, point_prices, width, sign):
    common = []
    for offset in (0., 1/16, -1/16):
        candidates = np.array(point_prices) + sign*width*offset
        marks = np.full((len(basis_rows), 6), False)
        for k, level in enumerate(candidates):
            enters = basis_rows.close_bid.sub(level).abs().le((.04+1e-10)*width)
            outside = basis_rows.previous_bid.sub(level).abs().gt((.04+1e-10)*width)
            idx = np.flatnonzero(enters & outside)
            if len(idx):
                marks[idx[0], k] = True
        common.append(marks)
    return np.any(np.stack(common), axis=(0,2))


def sided(a, market, side):
    bo, bh, bl, bc, ao, ah, al, ac = a.T
    if market == "EURUSD":
        return np.array((bo, bl, bl, bh, bh, ao) if side == 1 else (-ao, -ah, -ah, -al, -al, -bo)).T
    op = (bo+ao)/2
    c = (bc+ac)/2
    lows = np.minimum.reduce([(bl+ah)/2, (bh+al)/2, op, c, al])
    highs = np.maximum.reduce([(bl+ah)/2, (bh+al)/2, op, c, bh])
    lo, hi = (bl+al)/2, (bh+ah)/2
    return np.array((op-.375, lo-.375, lows-.375, highs-.375, hi-.375, op+.375) if side == 1 else
                    (-op-.375, -hi-.375, -highs-.375, -lows-.375, -lo-.375, -op+.375)).T


def observed_outcome(raw, market, side, t, adr):
    x = sided(raw, market, side)
    begin = t+1
    fill = x[begin, 5]
    if not np.isfinite(fill):
        return [7, 7, 7, np.nan, np.nan]
    mid = (raw[t-1,3]+raw[t-1,7])/2
    width = np.log1p(.20*adr/mid)
    fav = fill*np.exp(side*width)
    stop = fill*np.exp(-side*width)
    masks = []
    for h in (15,30,60):
        cap = min(t+h, len(raw)-1)
        outcomes = set()
        for j, (op, worst, known_low, known_high, best, _) in enumerate(x[begin:cap+1], start=begin):
            if not np.isfinite(op):
                outcomes.update({1,2,4})
                break
            if op >= fav or op <= stop:
                outcomes.add(1 if op >= fav else 2)
                break
            if j == cap:
                outcomes.add(4)
                break
            if best >= fav:
                outcomes.add(1)
            if worst <= stop:
                outcomes.add(2)
            if known_high >= fav or known_low <= stop:
                break
        masks.append(sum(outcomes))
    finish = np.nan
    cap = min(t+60, len(raw)-1)
    for j in range(begin, cap+1):
        op, worst, _, _, best, _ = x[j]
        if not np.isfinite(op):
            break
        if op <= stop or op >= fav or j == cap:
            finish = op
            break
        if worst <= stop or best >= fav:
            finish = x[j+1, 0]
            break
    fee_rate, fixed, stress = (.00005, 0., .00001) if market == "EURUSD" else (0., .305, .125)
    def payoff(a, b):
        return 1e4*((b-a)-fee_rate*(abs(a)+abs(b))-2*fixed)/abs(a)
    return [*masks, payoff(fill, finish), payoff(fill+stress, finish-stress)]


def raw_paths(market, frame, tape):
    tag = f"{market}_{frame}"
    lead = d.load(d.ROOT/f"FEATURES_{tag}.parquet").query("year >= 2018 and side == 1")
    visits = d.load(d.ROOT/f"VISITS_{tag}.parquet")
    x = lead.merge(visits[d.CLOCK_KEY+["first_visit"]], on=d.CLOCK_KEY, validate="one_to_one")
    lbl = d.load(d.wave.bound(d.WAVE, f"FORWARD_{tag}.parquet"),
                 columns=d.KEY+["eq15","eq30","eqmask","net","stress"]).set_index(d.KEY)
    actions = d.load(d.ROOT/f"SCORED_ACTIONS_{tag}.parquet")
    swaps = actions[actions.hgb_exact.ne(actions.hgb_round)]
    selected = x.merge(swaps[d.CLOCK_KEY], on=d.CLOCK_KEY, validate="one_to_one")
    picks = []
    for scope in (x[x.first_visit], x[~x.first_visit], selected):
        for _, g in scope.groupby("year"):
            if len(g):
                picks.append(g.iloc[np.unique((np.linspace(.15,.85,4)*(len(g)-1)).astype(int))])
    picks = pd.concat(picks).drop_duplicates(d.CLOCK_KEY)
    days = d.wave.days(market).set_index("date_id")
    readback = []
    for r in picks.itertuples(index=False):
        day = days.loc[r.date_id]
        raw = observed(tape, day)
        items, confirm, start, bars = prefix_pivots(raw, market, frame, day.open_minute, int(r.t))
        ids = [p.index+start for p in items]
        assert ids == [r.p0_i, r.a_i, r.b_i]
        assert confirm+start == r.confirmed_i
        assert day.open_minute+(1+confirm+start)*frame == r.confirm_minute < r.decision_minute
        np.testing.assert_allclose([float(p.price) for p in items], [r.p0,r.a,r.b], atol=1e-10)
        expected = physical_prices(items)
        np.testing.assert_allclose(expected, [getattr(r,f"level_px_{i}") for i in range(6)], atol=1e-10)
        basis = x[x.confirm_minute.eq(r.confirm_minute)].sort_values("t")
        actual = first_visits(basis, expected, r.span, int(r.sign))
        np.testing.assert_array_equal(actual, basis.first_visit)
        for side in (-1,1):
            path = observed_outcome(raw, market, side, int(r.t), r.adr14)
            saved = lbl.loc[(r.date_id, r.t, side)].to_numpy("float64")
            np.testing.assert_allclose(path, saved, rtol=1e-9, atol=1e-8)
            readback.append({
                "market": market, "frame": frame, "utc": d.stamp(r.decision_minute), "side": side,
                "basis_known": d.stamp(r.confirm_minute), "p0": r.p0, "a": r.a, "b": r.b, "adr14": r.adr14,
                "first_visit": r.first_visit, "eq15": path[0], "eq30": path[1], "eq60": path[2],
                "normal_bp": path[3], "stress_bp": path[4],
            })
    return readback


def average_dates(dates, arr):
    valid = np.isfinite(arr)
    day, ix, counts = np.unique(dates[valid], return_inverse=True, return_counts=True)
    return day, np.bincount(ix, weights=arr[valid])/counts


def verify_primary():
    book = pd.read_csv(d.ROOT/"PRIMARY_INTERVALS.csv")
    nblock = (np.datetime64("2021-12-31")-np.datetime64("2018-01-01")).astype(int)//28+1
    vectors = [[],[],[]]
    for (m, frame), rows in book.groupby(["market","frame"], sort=False):
        tag = f"{m}_{frame}"
        a = d.load(d.ROOT/f"CALLS_{tag}.parquet").query("first_visit")
        y = d.load(d.wave.bound(d.WAVE, f"FORWARD_{tag}.parquet"), columns=d.KEY+["eqmask"])
        z = a.merge(y,on=d.KEY,validate="one_to_one")
        bits = ((z.eqmask.to_numpy("int8")[:,None] >> np.arange(3)) & 1).astype(bool)
        assert bits.any(axis=1).all()
        good = bits.sum(axis=1)==1
        for row in rows.itertuples(index=False):
            probs = lambda arm: z[[f"{row.model}_60_{arm}_{i}" for i in range(3)]].to_numpy("float64")
            p, q = probs(row.challenger), probs(row.benchmark)
            v = np.array([((q-truth)**2-(p-truth)**2).sum(axis=1) for truth in np.eye(3)]).T
            estimates = (np.where(good,v[np.arange(len(bits)),bits.argmax(axis=1)],np.nan),
                         np.min(np.where(bits,v,np.inf),axis=1), np.max(np.where(bits,v,-np.inf),axis=1))
            for k, (tag, loss) in enumerate(zip(("exact","worst","best"), estimates, strict=True)):
                dates, loss = average_dates(z.date_id.to_numpy(), loss)
                avg = loss.mean()
                block_ids = (dates-np.datetime64("2018-01-01").astype(int))//28
                levels = len(np.unique(block_ids))
                weights = np.bincount(block_ids, weights=loss-avg, minlength=nblock)/len(loss)*np.sqrt(levels/(levels-1))
                vectors[k].append(weights)
                np.testing.assert_allclose([avg,np.linalg.norm(weights)],[getattr(row,tag+"_gain"),getattr(row,tag+"_se")],atol=1e-12)
    for j, (kind, arr) in enumerate(zip(("exact","worst","best"), vectors, strict=True)):
        mat = np.stack(arr)
        sd = np.linalg.norm(mat, axis=1)
        z = np.divide(mat, sd[:,None],out=np.zeros_like(mat),where=sd[:,None]>1e-15)
        multiplier = np.random.default_rng(291110+j).choice([-1.,1.], size=(8192,nblock))
        critical = np.quantile(np.abs(multiplier@z.T).max(axis=1),.95,method="higher")
        np.testing.assert_allclose(critical, book[kind+"_family_critical"],atol=1e-11)
        for side, name in ((-1,"low"),(1,"high")):
            np.testing.assert_allclose(book[kind+"_gain"]+side*critical*sd,book[kind+"_"+name],atol=1e-11)
    return len(book)


def verify_actions():
    from fibonacci_fit import ARMS, matrix, transform

    info = pd.read_csv(d.ROOT/"ACTIONS.csv")
    total = 0
    verdicts = 0
    for (m, fr), g in info.groupby(["market","frame"]):
        a = d.load(d.ROOT/f"SCORED_ACTIONS_{m}_{fr}.parquet")
        p = d.load(d.ROOT/f"CALLS_{m}_{fr}.parquet")
        train = pd.read_csv(d.ROOT/f"TRAIN_{m}_{fr}.csv", float_precision="round_trip").query("horizon == 60").set_index(["family","arm"])
        model = raw = None
        for family in ("hgb","linear"):
            for arm in ARMS:
                col = f"{family}_60_{arm}"
                sharp = p.assign(margin=p[col+"_0"].astype("float64")-p[col+"_1"].astype("float64"))
                axis = sharp.pivot(index=d.CLOCK_KEY,columns="side",values="margin").reindex(
                    pd.MultiIndex.from_frame(a[d.CLOCK_KEY]))
                threshold = train.loc[(family,arm),"gate_action_score_cut"]
                left, right = axis[1].to_numpy(),axis[-1].to_numpy()
                def choice(one, two):
                    return np.where(np.maximum(one,two)>threshold,np.sign(one-two),0)
                prediction = choice(left,right)
                want = a[f"{family}_{arm}"].to_numpy()
                differs = prediction != want
                if differs.any():
                    if model is None:
                        model = joblib.load(d.ROOT/f"MODEL_{m}_{fr}.joblib")
                        raw = d.load(d.ROOT/f"FEATURES_{m}_{fr}.parquet")
                    sample = a.loc[differs,d.CLOCK_KEY].merge(raw,on=d.CLOCK_KEY,validate="one_to_many")
                    X = matrix(sample, arm, model["shifts"])
                    est, pre = model["models"][(arm,family,60)]
                    q = est.predict_proba(X if pre is None else transform(X,pre))
                    ss = sample.assign(diff=q[:,0]-q[:,1]).pivot(index=d.CLOCK_KEY,columns="side",values="diff")
                    ss = ss.reindex(pd.MultiIndex.from_frame(a.loc[differs,d.CLOCK_KEY]))
                    prediction[differs] = choice(ss[1].to_numpy(),ss[-1].to_numpy())
                np.testing.assert_array_equal(prediction,want,err_msg=f"{m}/{fr}/{family}/{arm}")
                verdicts += len(want)
        for r in g.itertuples(index=False):
            z = a[a.first_visit] if r.cohort == "visits" else a
            trial, control = z[f"{r.family}_{r.challenger}"].to_numpy(), z[f"{r.family}_{r.benchmark}"].to_numpy()
            both = z[["net_short", "net_long"]].to_numpy()
            delta = np.array([
                (0 if i == 0 else both[j, int(i == 1)])-(0 if k == 0 else both[j, int(k == 1)])
                if i != k else 0 for j, (i,k) in enumerate(zip(trial,control,strict=True))
            ])
            assert ((trial!=control) & np.isnan(delta)).sum() == r.unpriced_changed
            assert ((trial!=control) & np.isfinite(delta)).sum() == r.priced_changed
            np.testing.assert_allclose(np.nansum(delta), r.normal_known_sum_bp, atol=1e-10)
            total += 1
    return total, verdicts


def verify_reach():
    from fibonacci_fit import TRAIN

    n = 0
    for m in d.MARKETS:
        for fr in d.FRAMES:
            x = d.load(d.ROOT/f"FEATURES_{m}_{fr}.parquet").query("mature_minute < @TRAIN and side_aligned == 1")
            z = pd.read_csv(d.ROOT/f"REACH_{m}_{fr}.csv")
            for r in z[z.selected].itertuples(index=False):
                level = x[f"r{r.level}"]
                for gap, expected in ((0,r.exact_reach),(r.delta,r.candidate_reach)):
                    eligible = (x.position-level-gap).abs().le(.0400000001) & (x.previous_position-level-gap).abs().gt(.0400000001)
                    assert x.loc[eligible,"confirm_minute"].nunique() == expected
                menu = z[z.level.eq(r.level)]
                feasible = menu[menu.within_reach]
                if len(feasible):
                    assert r.within_reach and r.rank_brier == feasible.rank_brier.min()
                else:
                    assert r.difference == menu.difference.min()
                n += 1
    return n


def run():
    lock = d.verify("FORECAST_LOCK.json")
    result = d.verify("SCORES.json")
    assert lock["utc"] < result["utc"]
    raw = []
    for m in d.MARKETS:
        tape = d.wave.source.Tape(m)
        for fr in d.FRAMES:
            raw.extend(raw_paths(m,fr,tape))
        del tape
    a, (b, choices), reach = verify_primary(), verify_actions(), verify_reach()
    d.write("SOURCE_TRACES.csv", pd.DataFrame(raw))
    d.seal("VERIFICATION.json", ["verify_fibonacci.py","SOURCE_TRACES.csv","SCORES.json"],
           verified_sided_source_paths=len(raw), verified_primary_intervals=a, verified_action_contrasts=b,
           verified_frozen_choices=choices, verified_reach_coefficients=reach,
           prefix_checks="borrowed inventory on literal closed rows and appended-future invariance",
           reserve="2022-01-01")
    print(len(raw), "sided raw paths,", a, "primary intervals,", b, "action contrasts", flush=True)


def deliver():
    d.verify("VERIFICATION.json")
    names = [p.name for p in d.ROOT.iterdir() if p.is_file() and p.name != "DELIVERY.json"]
    assert "REPORT.md" in names and not any(n.endswith(".partial") for n in names)
    d.seal("DELIVERY.json", sorted(names), experiment=10, outcome="completed", reserve="2022-01-01")


if __name__ == "__main__":
    if "--deliver" in sys.argv:
        deliver()
    else:
        run()
