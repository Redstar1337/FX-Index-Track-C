"""Score locked first-passage, survival and activity-mark forecasts."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations

import zeta_inputs as d
import zeta_models as m
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PERIODS = ("all", 2018, 2019, 2020, 2021)
DRAWS, BLOCK, SEED = 4000, 28, 291129141
TINY = 1e-15
ORIGIN = d.old.old.OUT_FIRST // 1440
EARLY_AGE = [0, 1, 3, 8, 16, 32, 64, 128, 512, np.inf]
KEYS = ("SCORECARD", "PAIRED", "RANKS", "SUPPORT_BY_AGE", "COVERAGE", "CALIBRATION", "CLOCK_MATCH",
        "INTERVAL_WEIGHTS")


def csv(name, rows):
    path = d.ROOT / (name + ".csv")
    if path.exists():
        raise FileExistsError(path)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def meta(market, frame, clock, family):
    return {"market": market, "frame": frame, "clock": clock, "family": family}


class Evidence:
    def __init__(self, rows):
        self.rows = rows
        self.day, self.day_ix = np.unique(rows.day.to_numpy(), return_inverse=True)
        self.year = rows.year.to_numpy()
        self.possible = d.masks_to_categories(rows.possible_mask)
        self.exists = self.possible.any(1)
        self.unique = self.possible.sum(1) == 1
        self.first = self.possible.argmax(1)
        self.mark = rows.mark.to_numpy(dtype=int)
        self.marked = self.unique & (self.mark >= 0)
        self.range = np.arange(len(rows))
        later = (np.cumsum(self.possible[:, ::-1], axis=1)[:, ::-1] > 0)
        before = (np.cumsum(self.possible, axis=1) > 0)
        self.deadlines = {n: (before[:, n//5-1], later[:, n//5]) for n in (15, 30, 60)}

    def average(self, scalar, sel):
        choose = self.day_ix[sel]
        count = np.bincount(choose, minlength=len(self.day))
        total = np.bincount(choose, weights=scalar[sel], minlength=len(self.day))
        good = count > 0
        return pd.Series(total[good]/count[good], index=self.day[good])

    def count(self, sel):
        return pd.Series(np.bincount(self.day_ix[sel], minlength=len(self.day)), index=self.day)


def losses(e, p, joint):
    logp = np.log(np.clip(p, TINY, 1.))
    actual = -logp[e.range, e.first]
    vectors = {"timing": (actual, e.unique, np.sum(p*p, axis=1) + 1. - 2.*p[e.range, e.first])}
    for deadline, (hit, no_hit) in e.deadlines.items():
        p_hit = p[:, :deadline//5].sum(1).clip(TINY, 1.-TINY)
        resolved = hit ^ no_hit
        residual = np.where(hit, -np.log(p_hit), -np.log1p(-p_hit))
        vectors[f"hit{deadline}"] = (residual, resolved, (p_hit-hit)**2)
    if joint is not None:
        r = e.mark.clip(0)
        p_branch = np.clip(joint[e.range, r, e.first], TINY, 1.)
        q_gate = joint[:, 1, :].sum(1).clip(TINY, 1.-TINY)
        valid = e.mark >= 0
        vectors["joint_mark_time"] = (-np.log(p_branch), e.marked,
                                      np.sum(joint*joint, axis=(1, 2)) + 1. - 2.*p_branch)
        vectors["activity_mark"] = (-np.where(e.mark == 1, np.log(q_gate), np.log1p(-q_gate)),
                                    valid, (q_gate-e.mark)**2)
    return vectors


def arm_metrics(e, p, joint, metadata, arm):
    record = []
    for name, (ll, supported, bs) in losses(e, p, joint).items():
        if arm.startswith("placebo_") and name not in ("timing", "joint_mark_time", "activity_mark"):
            continue
        for yr in PERIODS:
            mask = supported if yr == "all" else supported & (e.year == yr)
            observed = int(mask.sum())
            record.append({**metadata, "arm": arm, "outcome": name, "year": yr, "issued": len(p) if yr == "all" else int((e.year == yr).sum()),
                           "resolved": observed, "equal_date_log_loss": e.average(ll, mask).mean(),
                           "equal_episode_log_loss": ll[mask].mean() if observed else np.nan,
                           "brier": e.average(bs, mask).mean()})
    return record


def gain(e, ap, bp, aj, bj, metadata, test, control, mode, power):
    if mode == "timing":
        diff = np.log(ap.clip(TINY, 1.)) - np.log(bp.clip(TINY, 1.))
        expected = diff[e.range, e.first]
        known = e.unique
        possible = e.exists
        worst = np.min(np.where(e.possible, diff, np.inf), 1)
        best = np.max(np.where(e.possible, diff, -np.inf), 1)
    elif mode == "joint_mark_time":
        k = (e.range, e.mark.clip(0), e.first)
        expected = np.log(aj[k].clip(TINY, 1.))-np.log(bj[k].clip(TINY, 1.))
        known = possible = e.marked
        worst = best = expected
    else:
        deadline = int(mode.removeprefix("hit"))
        hit, survive = e.deadlines[deadline]
        a, b = [x[:, :deadline//5].sum(1).clip(TINY, 1.-TINY) for x in (ap,bp)]
        pos, neg = np.log(a/b), np.log1p(-a)-np.log1p(-b)
        expected = np.where(hit, pos, neg)
        known, possible = hit ^ survive, hit | survive
        worst = np.where(hit & survive, np.minimum(pos, neg), expected)
        best = np.where(hit & survive, np.maximum(pos, neg), expected)
    return {"meta": {**metadata, "test": test, "control": control, "outcome": mode, "hypothesis": power},
            "g": e.average(expected, known), "l": e.average(worst, possible), "u": e.average(best, possible),
            "known": e.count(known), "possible": e.count(possible)}


def intervals(rows):
    table = []
    for yr in PERIODS:
        a = ORIGIN if yr == "all" else d.old.old.minute(f"{yr}-01-01")//1440
        b = d.old.old.minute(d.old.LAST)//1440 if yr in ("all", 2021) else d.old.old.minute(f"{yr+1}-01-01")//1440-1
        lo, hi = (a-ORIGIN)//BLOCK, (b-ORIGIN)//BLOCK
        n = hi-lo+1
        draws = np.random.default_rng(SEED + (0 if yr == "all" else yr)).multinomial(n, np.full(n, 1./n), size=DRAWS)
        sums, counts = [np.zeros((n, len(rows))) for _ in range(2)]
        reporting, families = [], defaultdict(list)
        for ix, row in enumerate(rows):
            cut = lambda v: v.loc[(v.index>=a) & (v.index<=b)]
            val = cut(row["g"])
            blocks = (val.index.to_numpy(dtype=int)-ORIGIN)//BLOCK-lo
            sums[:, ix] = np.bincount(blocks, weights=val, minlength=n)
            counts[:, ix] = np.bincount(blocks, minlength=n)
            nblock = int(np.count_nonzero(counts[:, ix]))
            reporting.append({**row["meta"], "year": yr, "gain": val.mean(), "days": len(val), "blocks": nblock,
                              "known": int(cut(row["known"]).sum()), "issued": int(cut(row["possible"]).sum()),
                              "worst_ambiguous": cut(row["l"]).mean(), "best_ambiguous": cut(row["u"]).mean(),
                              "lo95": np.nan, "hi95": np.nan})
            if nblock >= 8:
                label = row["meta"]
                families[(label["family"], label["hypothesis"], label["outcome"])].append(ix)
        count = draws @ counts
        replicate = np.divide(draws @ sums, count, out=np.full((DRAWS, len(rows)), np.nan), where=count>0.)
        for col in families.values():
            boot = replicate[:, col]
            if yr == "all":
                gain0 = np.array([reporting[i]["gain"] for i in col])
                err = np.nanstd(boot, axis=0, ddof=1)
                diff = err > 0
                q = np.nanpercentile(np.nanmax(np.abs((boot[:, diff]-gain0[diff])/err[diff]), axis=1), 95.) if diff.any() else 0.
                lo, hi = gain0-q*err, gain0+q*err
            else:
                lo, hi = np.nanquantile(boot, [.025, .975], axis=0)
            for j, low, high in zip(col, lo, hi, strict=True):
                reporting[j].update(lo95=low, hi95=high)
        table.extend(reporting)
    return table


def interval_metrics(e, p, metadata, arm):
    eligible, true, _ = m.risk(e.rows)
    survive = np.cumsum(p[:, ::-1], axis=1)[:, ::-1][:, :-1]
    risk = np.divide(p[:, :-1], survive, out=np.full((len(p), d.NSTEP), np.nan), where=survive>0)
    known = risk.ravel()[eligible].clip(TINY, 1.-TINY)
    ll = -np.where(true == 1, np.log(known), np.log1p(-known))
    per = np.flatnonzero(eligible)//d.NSTEP
    loss, freq = (np.bincount(per, weights=weights, minlength=len(p)) for weights in (ll, None))
    per_episode = np.divide(loss, freq, out=np.full(len(p), np.nan), where=freq > 0)
    reports = []
    for yr in PERIODS:
        ep = (freq > 0) if yr == "all" else ((freq > 0) & (e.year == yr))
        expand = np.ones(len(ll), bool) if yr == "all" else e.year[per] == yr
        if ep.any():
            reports.append({**metadata, "arm": arm, "year": yr, "episodes": int(ep.sum()),
                            "risk_intervals": int(expand.sum()), "equal_interval_log_loss": ll[expand].mean(),
                            "equal_episode_interval_log_loss": per_episode[ep].mean(),
                            "equal_date_episode_interval_log_loss": e.average(per_episode, ep).mean()})
    return reports


def support(rows, meta0):
    r = rows.copy()
    r["issued_known"] = r.ready & r.possible_mask.gt(0)
    single = ((r.possible_mask.to_numpy(dtype=int) & (r.possible_mask.to_numpy(dtype=int)-1)) == 0)
    r["exact"] = single & r.issued_known
    r["survive60"] = r.ready & r.possible_mask.eq(1 << d.NSTEP)
    r["ambiguous"] = r.issued_known & ~r.exact
    by_year, by_age = [], []
    fr = d.masks_to_categories(r.possible_mask)
    for yr in PERIODS:
        g = r if yr == "all" else r.loc[r.year.eq(yr)]
        use = g.ready.to_numpy()
        f = fr[g.index.to_numpy()]
        summary = {}
        for h in (15,30,60):
            target = h//5
            known = f[:, :target].any(1) ^ f[:, target:].any(1)
            summary[f"known{h}"] = int((use & known).sum())
        by_year.append({**meta0, "year": yr, "eligible": len(g), "issued": int(use.sum()),
                        "no_break_or_price": int((~use).sum()), "identified_bin": int(g.exact.sum()),
                        "ambiguous_bin": int(g.ambiguous.sum()), "known_no_hit60": int(g.survive60.sum()),
                        "complete_activity_mark": int((g.ready & g.mark.ge(0)).sum()),
                        "exact_project_on_issued": int((g.ready & g.known_project).sum()), **summary})
        g = g.loc[g.ready]
        age = pd.cut(g.age0, EARLY_AGE, right=False)
        for interval, sub in g.groupby(age, observed=True):
            by_age.append({**meta0, "year": yr, "age_at_issue": str(interval), "issued": len(sub),
                           "exact": int(sub.exact.sum()), "survive60": int(sub.survive60.sum())})
    return by_year, by_age


def reliability(e, p, metadata, arm):
    out = []
    for h, (hit, survive) in e.deadlines.items():
        q = p[:, :h//5].sum(1)
        for k in range(10):
            use = (np.minimum(9, (q*10).astype(int)) == k) & (hit ^ survive)
            if use.any():
                out.append({**metadata, "arm": arm, "deadline": h, "bin_low": k/10.,
                            "n": int(use.sum()), "forecast": e.average(q, use).mean(),
                            "observed": e.average(hit, use).mean()})
    return out


def ranks(scores, info):
    records = []
    for family in ("linear", "boost", "mixture"):
        for yr in PERIODS:
            for target in ("timing", "joint_mark_time"):
                q = {r["arm"]:r["equal_date_log_loss"] for r in scores
                     if r["family"] == family and r["year"] == yr and r["outcome"] == target}
                if "zeta" not in q:
                    continue
                null = np.array([q[f"placebo_{k:02d}"] for k in range(d.NPLACEBO)])
                records.append({**info, "family": family, "year": yr, "outcome": target,
                                "rank_of_50": int((null < q["zeta"]).sum()+1),
                                "better_than_of_49": int((null > q["zeta"]).sum()),
                                "zeta_loss": q["zeta"], "ordinary_loss": q["ordinary"],
                                "best_matched_loss": null.min(), "median_matched_loss": np.median(null)})
    return records


def grade(tape, frame, clock, bank, choice, source):
    market = tape.market
    tag = d.tag(market, frame, clock)
    calls = d.pq.read_table(d.ROOT / f"CALLS_{tag}.parquet", use_threads=False).to_pandas()
    labels = d.labels(tape, calls, "out")
    d.parquet(f"LABELS_{tag}.parquet", pd.concat((calls[["decision", "maturity", "day"]], labels), axis=1))
    merged = pd.concat((calls, labels), axis=1)
    rows = merged.loc[merged.ready].reset_index(drop=True)
    evidence = Evidence(rows)
    fit = joblib.load(d.ROOT / f"FIT_{tag}.joblib")
    with np.load(d.ROOT / f"BASE_{tag}.npz", allow_pickle=False) as b:
        raw = {key:b[key] for key in b.files}
    expected = d.read(d.ROOT / f"HASHES_{tag}.json")["branches"]
    scores, paired, interval, reliab = [], [], [], []
    q0, qz, verified = {}, {}, {}
    for family, arm, p, joint in m.predict(rows, raw, fit, bank, choice, source if clock == "physical" else None):
        artifact = f"{family}.{arm}"
        proof = {"marginal": d.hash_values(p)}
        if joint is not None:
            assert np.allclose(joint.sum(1), p, rtol=0, atol=1e-13)
            proof["joint"] = d.hash_values(joint)
        assert expected[artifact] == proof, artifact
        assert np.allclose(p.sum(1), 1., rtol=0, atol=1e-13)
        verified[artifact] = proof
        detail = meta(market, frame, clock, family)
        scores.extend(arm_metrics(evidence, p, joint, detail, arm))
        if arm in ("ordinary", "zeta", "earlier_selected"):
            interval.extend(interval_metrics(evidence, p, detail, arm))
        if arm in ("ordinary", "zeta"):
            reliab.extend(reliability(evidence, p, detail, arm))
        if arm == "ordinary":
            q0[family] = (p, joint)
        elif arm == "zeta":
            qz[family] = (p, joint)
            parent, j0 = q0[family]
            targets = ("timing", "hit15", "hit30", "hit60")
            if family == "mixture":
                targets += ("joint_mark_time",)
            for target in targets:
                paired.append(gain(evidence, p, parent, joint, j0, detail, arm, "ordinary", target, "representation"))
            if family == "transfer" and frame != 5:
                off = rows.elapsed.mod(d.STRIDE[5]).ne(0).to_numpy()
                eo = Evidence(rows.loc[off].reset_index(drop=True))
                posterior = p[off]
                paired.append(gain(eo, posterior, parent[off], None, None, detail, arm, "ordinary",
                                   "timing", "off_20minute_source_lattice"))
        else:
            named, jz = qz[family]
            for target in ("timing", "joint_mark_time") if family == "mixture" else ("timing",):
                paired.append(gain(evidence, named, p, jz, joint, detail, "zeta", arm, target, "specificity"))
            if arm == "earlier_selected":
                base, j0 = q0[family]
                paired.append(gain(evidence, p, base, joint, j0, detail, arm, "ordinary", "timing", "earlier_search"))
    assert verified == expected
    simple = {"market": market, "frame": frame, "clock": clock}
    q, a = support(merged, simple)
    verify = {"tag": tag, "n_distributions": len(verified), "exact_hash_readback": True}
    trace = d.read(d.ROOT / f"TRAIN_{tag}.json")
    trace = {k:v for k,v in trace.items() if k.startswith("sample_")}
    example = rows.loc[rows.decision.eq(trace["sample_decision"])].iloc[0]
    trace.update(**simple, possible_mask=int(example.possible_mask), mark=int(example.mark),
                 decision_utc=pd.Timestamp(int(example.decision), unit="m", tz="UTC").isoformat())
    print(f"Scored {tag}: {len(rows):,} episodes, {int(evidence.unique.sum()):,} exact bins, {len(verified)} hashes", flush=True)
    return merged, scores, paired, interval, reliab, q, a, ranks(scores, simple), trace, verify


def exact_clocks(market, tables):
    report = []
    comparisons = [((a, "physical"), (b, "physical")) for a, b in combinations(d.FRAMES, 2)]
    comparisons.extend(((f, "physical"), (f, "variance")) for f in d.FRAMES if (f, "variance") in tables)
    for first, second in comparisons:
        a = tables[first].set_index("decision")
        b = tables[second].set_index("decision")
        agree = a.index.intersection(b.index)
        x, y = a.loc[agree], b.loc[agree]
        keys = ["maturity", "anchor", "barrier_bps", "break_clock", "possible_mask"]
        pd.testing.assert_frame_equal(x[keys], y[keys])
        both = x.ready & y.ready
        report.append({"market":market, "frame_a":first[0], "frame_b":second[0], "clock_a":first[1], "clock_b":second[1],
                       "shared_decisions":len(agree),
                       "shared_ready":int(both.sum()), "shared_same_outcome_mask":True,
                       "off_frame_a":len(a)-len(agree), "off_frame_b":len(b)-len(agree)})
    return report


def register():
    d.seal("SCORER_SEAL.json", [d.ROOT / "zeta_score.py"], block_days=BLOCK, draws=DRAWS, forward_labels=0)


def score():
    for key in ("DESIGN_SEAL.json", "FEATURE_LOCK.json", "MODEL_SEAL.json", "SCORER_SEAL.json", "FORECAST_LOCK.json"):
        d.verify(key)
    d.sources()
    bank = d.library()
    choices = d.read(d.ROOT / "EARLIER_SEARCH.json")["choices"]
    source = joblib.load(d.ROOT / "FIT_EURUSD_5_physical.joblib")
    s, p, e, r, coverage, age, order, traces, verify, clocks = ([] for _ in range(10))
    for market in d.MARKETS:
        tape = d.old.old.Tape(market)
        assert tape.receipt == d.read(d.ROOT / f"SOURCE_{market}.json")["tape"]
        packs = {}
        for frame, clock in d.tags(market):
            table, *outputs = grade(tape, frame, clock, bank, choices, source)
            packs[(frame,clock)] = table
            for key, vals in zip((s,p,e,r,coverage,age,order), outputs[:7], strict=True):
                key.extend(vals)
            traces.append(outputs[-2])
            verify.append(outputs[-1])
        clocks.extend(exact_clocks(market, packs))
    for output, values in zip(KEYS, (s,intervals(p),order,age,coverage,r,clocks,e), strict=True):
        csv(output, values)
    d.save(d.ROOT / "PROBABILITY_EXAMPLES.json", traces)
    d.save(d.ROOT / "VERIFICATION.json", {"status":"PASS", "cells":verify,
           "total_reproduced_distribution_batches":sum(v["n_distributions"] for v in verify),
           "prefix_checks": sum(len(d.read(d.ROOT / f"SOURCE_{market}.json")["prefix_traces"]) for market in d.MARKETS),
           "reserve_opened":False})
    files = [d.ROOT / f"{name}.csv" for name in KEYS] + sorted(d.ROOT.glob("LABELS_*.parquet"))
    d.seal("SCORE_SEAL.json", files + [d.ROOT/"PROBABILITY_EXAMPLES.json",d.ROOT/"VERIFICATION.json"],
           forecast_lock_sha256=d.digest(d.ROOT / "FORECAST_LOCK.json"), reserve_opened=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "score"))
    with threadpool_limits(limits=1):
        {"register":register,"score":score}[parser.parse_args().stage]()
