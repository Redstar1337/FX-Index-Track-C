"""Predeclared paired scoring, joint four-week inference and dispositions."""
import sys
import history as h
import estimate as est
import numpy as np
import pandas as pd
from scipy.stats import t as student

T0 = pd.Timestamp("2018-01-01", tz="UTC").value // 1_000_000
N_BLOCKS = 52


def units(frame, metric):
    groups = {
        "gbm_martingale": [("gbm0", "local")],
        "gbm_drift": [("gbm_drift", "gbm0"), ("gbm_drift", "local")],
        "collatz": [("collatz", "scramble"), ("collatz", "local"),
                    ("offset", "offperm"), ("offset", "local")],
        "zeta_spectrum": [("zeta", x) for x in ("grid", "surrogate", "shift", "decay", "local")],
        "benford": [(kind + "_benford", other if other == "local" else kind + "_" + other)
                    for kind in h.DIGITS for other in ("empirical", "uniform", "local")],
    }
    if frame == 15:
        groups["zeta_spectrum"].append(("wallzeta", "wallgrid"))
    if metric == "net":
        for name, comparisons in groups.items():
            primary = list(dict.fromkeys(x for x, _ in comparisons))
            groups[name] = [(arm, "cash") for arm in primary] + comparisons
    return groups


def annual_rows(frame, name, array, good):
    years = frame.year.to_numpy()
    return {str(y): float(np.mean(array[good & (years == y)])) if (good & (years == y)).any() else np.nan
            for y in range(2018, 2022)}


def summarize(g, observed, roster, lower, f):
    valid = roster & observed
    n = int(valid.sum())
    if n == 0:
        raise ValueError("Empty matched comparison")
    d = g[valid]
    mu = float(np.mean(d))
    block = ((f.decision_ms.to_numpy() - T0) // (28*h.DAY)).astype(int)
    assert np.all((block >= 0) & (block < N_BLOCKS))
    counts = np.bincount(block[valid], minlength=N_BLOCKS)
    sums = np.bincount(block[valid], weights=d, minlength=N_BLOCKS)
    b = np.count_nonzero(counts)
    influence = (sums - mu * counts) / n * np.sqrt(b / (b-1))
    se = float(np.linalg.norm(influence))
    lo = mu - student.ppf(.975, b-1) * se
    years = annual_rows(f, "", g, valid)
    ex = valid & f.year.ne(2020).to_numpy()
    gap = roster & ~observed
    lowerpoint = float((d.sum() + lower[gap].sum()) / roster.sum())
    values = dict(paired=n, roster=int(roster.sum()), missing=int(gap.sum()), clusters=int(b), gain=mu,
                  se=se, point_low=lo, point_high=2*mu-lo, missing_bound=lowerpoint,
                  positive_years=sum(v > 0 for v in years.values()), ex2020_gain=float(np.mean(g[ex])), **years)
    return values, influence


def constituents(f, arms):
    points = {}
    y = f.endpoint.to_numpy()
    klass = f.direction.to_numpy()
    known = np.isfinite(y)
    classes = np.where(known, klass, 0).astype(int)
    onehot = np.eye(3)[classes]
    b = f.s0.to_numpy()
    for arm in arms:
        p = f[[arm + "." + key for key in ("down", "tie", "up")]].to_numpy()
        q = f[[arm + "." + key for key in ("q10", "q50", "q90")]].to_numpy()
        error = y[:, None] - q
        qloss = np.maximum(h.QUANT * error, (h.QUANT - 1) * error).mean(axis=1) / b
        brier = ((p - onehot)**2).sum(axis=1)
        points[arm] = dict(p=p, q=q, brier=brier, quantile=qloss)
    return points


def policy(f, arm):
    action = (np.zeros(len(f), int) if arm == "cash"
              else f[arm+".action"].fillna(0).to_numpy(int))
    result = np.select([action == 1, action == -1], [f.long.to_numpy(), f.short.to_numpy()], default=0.)
    return action, result


def economic_rows(f, market, frame, period):
    rows, support = [], {}
    for arm in (*est.ARMS, "cash"):
        action, pay = policy(f, arm)
        for side, sign in (("both", None), ("long", 1), ("short", -1)):
            use = action != 0 if sign is None else action == sign
            priced = use & np.isfinite(pay)
            entries = use & f.entry_seen.fillna(False).to_numpy(bool)
            weeks = pd.to_datetime(f.loc[use, "decision_ms"], unit="ms", utc=True).dt.strftime("%G-%V")
            years = f.loc[use, "year"].nunique()
            signed_mid = action[priced] * f.gross.to_numpy()[priced]
            total = float(pay[priced].sum())
            rows.append(dict(market=market, frame=frame, period=period, arm=arm, side=side, eligible=len(f),
                supported=int(f.s0.notna().sum()), orders=int(use.sum()), priced=int(priced.sum()),
                missing_entry=int((use & ~entries).sum()), unresolved_exit=int((entries & ~priced).sum()),
                weeks=int(weeks.nunique()), years=int(years), known_net_bps_per_eligible=total/len(f),
                net_bps_per_priced=np.mean(pay[priced]) if priced.any() else np.nan,
                gross_mid_bps_per_priced=np.mean(signed_mid) if priced.any() else np.nan,
                mean_implied_cost_bps=np.mean(signed_mid - pay[priced]) if priced.any() else np.nan,
                winning_fraction=np.mean(pay[priced] > 0) if priced.any() else np.nan))
            if sign is None:
                support[arm] = (weeks.nunique() >= (4 if period == "rehearsal" else 16) and
                                (period == "rehearsal" or years >= 3) and np.all(priced == use))
    return rows, support


def load_panel(market, frame, phase):
    data = h.read_dataset("INPUT", market)
    data = data[data.frame.eq(frame)].reset_index(drop=True)
    keep = data.year.ge(2018) if phase == "forward" else h.good_period(data, 2017, 2017)
    base = data.loc[keep, ["decision_ms", "year", "slot"]]
    y = h.read_dataset("FORWARD" if phase == "forward" else "PRIOR", market)
    y = y[y.frame.eq(frame)].drop(columns=["year", "frame"])
    p = pd.read_parquet(h.ROOT / f"CALL_{market}_{frame}.parquet").drop(columns=["year", "slot"])
    return base.merge(y, on="decision_ms", how="left", validate="one_to_one").merge(
        p, on="decision_ms", how="left", validate="one_to_one")


def check_cell(market, frame, containers):
    rows, scores, economics, timing, history, coverage, memberships, influences = containers
    f = load_panel(market, frame, "forward")
    pre = load_panel(market, frame, "rehearsal")
    pre_rows, pre_ok = economic_rows(pre, market, frame, "rehearsal")
    post_rows, post_ok = economic_rows(f, market, frame, "forward")
    economics.extend(pre_rows + post_rows)
    for year in range(2018, 2022):
        part, _ = economic_rows(f[f.year.eq(year)], market, frame, str(year))
        economics.extend(part)
    available = f.s0.notna().to_numpy()
    known = f.endpoint.notna().to_numpy()
    klass = f.direction.to_numpy()
    quant = h.QUANT
    points = constituents(f, (*est.ARMS, *est.RAW_ARMS))
    def add(metric, group, arm, control, g, ok, roster, bound, support):
        val, influence = summarize(g, ok, roster, bound, f)
        i = len(rows)
        rows.append(dict(market=market, frame=frame, metric=metric, idea=group, arm=arm, control=control,
                         support=bool(support), **val))
        influences.append(influence)
        memberships.setdefault((market, frame, metric, group), []).append(i)

    for arm, v in points.items():
        for period in ("all", "2018", "2019", "2020", "2021", "ex2020"):
            active = available & known
            if period == "ex2020":
                active &= f.year.ne(2020).to_numpy()
            elif period != "all":
                active &= f.year.eq(int(period)).to_numpy()
            p, q = v["p"][active], v["q"][active]
            observed = f.endpoint.to_numpy()[active]
            scores.append(dict(market=market, frame=frame, period=period, arm=arm, n=int(active.sum()),
                brier=v["brier"][active].mean(), quantile=v["quantile"][active].mean(),
                accuracy=np.mean(p.argmax(axis=1) == klass[active]),
                interval80=np.mean((observed >= q[:, 0]) & (observed <= q[:, 2])),
                observed_tie=np.mean(klass[active] == 1), predicted_tie=p[:, 1].mean(),
                observed_up=np.mean(klass[active] == 2), predicted_up=p[:, 2].mean(),
                width80_bps=(q[:, 2] - q[:, 0]).mean()))
    for metric in ("brier", "quantile", "net"):
        for group, pairs in units(frame, metric).items():
            for a, c in pairs:
                if metric == "net":
                    aa, pa = policy(f, a)
                    ac, pc = policy(f, c)
                    same = aa == ac
                    g = np.where(same, 0, pa - pc)
                    ok = np.isfinite(g)
                    bound = np.full(len(f), -np.inf)
                    add(metric, group, a, c, g, ok, np.ones(len(f), bool), bound,
                        pre_ok[a] and post_ok[a] and ok.all())
                    continue
                a_v, c_v = points[a], points[c]
                g = c_v[metric] - a_v[metric]
                if metric == "brier":
                    pa, pc = a_v["p"], c_v["p"]
                    bound = (((pc**2-pa**2).sum(axis=1))[:, None] - 2*(pc-pa)).min(axis=1)
                else:
                    bound = -(np.maximum(quant, 1-quant)*np.abs(c_v["q"]-a_v["q"])).mean(axis=1)/f.s0.to_numpy()
                add(metric, group, a, c, g, known, available, bound, True)

    for q in (95, 90, 97.5):
        k = h.level_name(q)
        t = f["threshold" + k].to_numpy()
        y = f.event_magnitude.to_numpy()
        labels = (y > t).astype(int)
        saw = np.isfinite(y)
        a = f["event_" + k + "_wigner"].to_numpy()
        eligible = np.isfinite(a)
        for arm in ("wigner", "exponential", "excitation", "flexible"):
            prob = f["event_" + k + "_" + arm].to_numpy()
            active = eligible & saw
            timing.append(dict(market=market, frame=frame, threshold=q, arm=arm, n=int(active.sum()),
                missing=int((eligible & ~saw).sum()), events=int(labels[active].sum()), observed=labels[active].mean(),
                mean_forecast=prob[active].mean(), brier=np.mean((labels[active] - prob[active])**2)))
        for c in ("flexible", "exponential", "excitation"):
            pc = f["event_" + k + "_" + c].to_numpy()
            gain = (pc-labels)**2 - (a-labels)**2
            bound = np.minimum(pc*pc-a*a, (1-pc)**2-(1-a)**2)
            add("event_brier", "zeta_spacing", "wigner_"+k, c+"_"+k, gain, saw, eligible, bound, True)

    for time, part in f.groupby("year"):
        s = part.s0.notna()
        coverage.append(dict(market=market, frame=frame, year=time, eligible=len(part), forecast=int(s.sum()),
            endpoint_known=int((s & part.endpoint.notna()).sum()), entry_and_exit_known=int((s & part.long.notna()).sum()),
            event95_eligible=int(part.event_95_wigner.notna().sum()),
            event95_observed=int((part.event_95_wigner.notna() & part.event_magnitude.notna()).sum())))
    inp = h.read_dataset("INPUT", market)
    z = inp[inp.frame.eq(frame) & inp.common & inp.year.ge(2018)]
    count = z[[f"standard_{side}{d}" for side in ("p", "n") for d in range(1, 10)]].sum().to_numpy().reshape(2, 9).sum(axis=0)
    history.append(dict(market=market, frame=frame, windows=len(z), median_decade_span=z.span.median(),
        at_least_two_decades=(z.span >= 2).mean(), average_zero_share=z.zero_part.mean(),
        smallest_nonzero_count=(z.n_pos + z.n_neg).min(), digit1=count[0]/count.sum(),
        pooled_digit_TV=.5*np.abs(count/count.sum() - h.BEN).sum(),
        median_gp_history=z.n_contig.median(), smallest_gp_history=z.n_contig.min()))


def finish():
    h.verify_seal("FORECAST_SEAL.json")
    rows, scores, economics, event, hist, coverage, memberships, influences = [], [], [], [], [], [], {}, []
    for m in h.MARKETS:
        for f in h.FRAMES:
            check_cell(m, f, (rows, scores, economics, event, hist, coverage, memberships, influences))
    contrasts = pd.DataFrame(rows)
    matrix = np.array(influences)
    se = contrasts.se.to_numpy()
    standardized = np.divide(matrix, se[:, None], out=np.zeros_like(matrix), where=se[:, None] > 1e-15)
    signs = np.random.default_rng(28081).choice([-1, 1], size=(8192, N_BLOCKS))
    critical = float(np.quantile(np.max(abs(signs @ standardized.T), axis=1), .95, method="higher"))
    contrasts["joint_low"] = contrasts.gain - critical*se
    contrasts["joint_high"] = contrasts.gain + critical*se
    registry = []
    for (m, f, metric, idea), ids in memberships.items():
        group = contrasts.iloc[ids]
        first = group.iloc[0]
        supported = group.support.all()
        stable = ((group.positive_years >= 3) & (group.gain > 0) & (group.missing_bound > 0)).all()
        if not supported:
            tier = "unsupported_or_incomplete"
        elif stable and (group.joint_low > 0).all():
            tier = "lead"
        elif stable and first.point_low > 0:
            tier = "watch"
        else:
            tier = "not_selected"
        registry.append(dict(market=m, frame=f, metric=metric, idea=idea, tier=tier, principal=first.control,
            principal_arm=first.arm, principal_gain=first.gain, principal_point_low=first.point_low,
            min_joint_low=group.joint_low.min(), min_missing_bound=group.missing_bound.min(),
            min_positive_years=group.positive_years.min(), min_ex2020_gain=group.ex2020_gain.min(),
            control_comparisons=len(ids)))
    registry = pd.DataFrame(registry)
    for file, data in [("REGISTRY", registry), ("CONTRASTS", contrasts), ("FORECAST_SCORES", scores),
        ("ECONOMICS", economics), ("EVENT_SCORES", event), ("INPUT_DIAGNOSTICS", hist), ("COVERAGE", coverage)]:
        h.save_csv(h.ROOT / (file + ".csv"), pd.DataFrame(data))
    h.save(h.ROOT/"RESULTS.json", dict(registered_claims=len(registry), matched_comparisons=len(rows),
        shared_four_week_blocks=N_BLOCKS, draws=len(signs), critical=critical,
        tiers={k:int(v) for k,v in registry.tier.value_counts().items()}))
    print("Scored", len(rows), "contrasts", registry.tier.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    finish()
