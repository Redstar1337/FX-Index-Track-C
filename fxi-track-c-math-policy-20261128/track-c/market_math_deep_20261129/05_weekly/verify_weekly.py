"""Independently read the source clocks, ruler prefixes, future bounds and paired intervals."""
import sys

import weekly_data as d
import numpy as np
import pandas as pd


def source_prefix(source, row, day):
    if source is None:
        name = row.series
        rec = next(v for v in d.read(d.US/f"{name}_ANCESTRY.json") if v[0] == row.session)
        price = np.log(np.array([float(rec[2]), float(rec[3])]))
        return price, "adjusted daily source"
    openings = np.arange(int(day.open_minute), int(row.decision_minute))
    if row.series in d.NATIVE:
        values = source.reindex(openings)
        assert np.isfinite(values[["high", "low"]]).all().all()
        price = [values.high.max(), values.low.min()]
        return price, "native trade minutes"
    slots = openings*60_000
    ids = source.index.get_indexer(slots)
    if row.frame != "1D" or ((ids >= 0).all() and source.valid[ids].all()):
        assert (ids >= 0).all() and source.valid[ids].all()
        return [source.x["bid_high"][ids].max(), source.x["bid_low"][ids].min()], "paired Bid minute extrema"
    # Qualified daily rule can bridge missing minute intervals via archived hourly candles.
    m = row.series.split("_")[0]
    if row.series == "GBPUSD_bid":
        path = d.wave.source.source_files(m)[3]
        f = d.read_frame(path, filters=[("session", "==", row.session)]).iloc[0]
        field = "h1" if f.bid_h1_supported else "m1"
        assert f[f"bid_{field}_supported"]
        return [f[f"bid_{field}_high"], f[f"bid_{field}_low"]], "verified Bid-only daily"
    paths = d.wave.source.source_files(m)
    raw = paths[2] if m in d.wave.source.FX else paths[0]
    f = d.read_frame(raw, filters=[("session", "==", row.session)]).iloc[0]
    if m in d.wave.source.FX:
        hi, lo = ([f.bid_h1_high, f.bid_h1_low] if pd.notna(f.verified_h1_range) else [f.day_high, f.day_low])
    else:
        prefix = "candidate" if m == "USTech" and pd.notna(f.candidate_h1_m1_range_unqualified) else "m1"
        hi, lo = [f[f"{prefix}_bid_{edge}_ticks"]/1000 for edge in ("high", "low")]
    return [hi, lo], "qualified full-session source"


def bounds(past, forward, prefix_hi, prefix_lo, w_hi, w_lo, adr, intraday):
    remainder = forward.copy()
    if intraday and len(remainder):
        first = remainder.index[0]
        if remainder.loc[first, "grade_hi"] < prefix_hi-1e-9 or remainder.loc[first, "grade_lo"] > prefix_lo+1e-9:
            remainder.loc[first, ["grade_hi", "grade_lo"]] = np.nan
    w = remainder[["grade_hi", "grade_lo"]].dropna()
    up = (max(w_hi, w.grade_hi.max())-w_hi)/adr
    down = (w_lo-min(w_lo, w.grade_lo.min()))/adr
    exact = len(w) == len(remainder)
    barrier = 1 if max(up, down) >= .5 else 0 if exact else -1
    return up, down, up+down, up+down if exact else np.inf, barrier


def raw_audit():
    day = d.read_frame(d.ROOT/"DAYS.parquet")
    checkpoints = d.read_frame(d.ROOT/"CHECKPOINTS.parquet").query("week >= '2018-01-01'")
    scored = d.read_frame(d.ROOT/"OUTCOMES_forward.parquet")
    x = checkpoints.merge(scored, on=d.KEY, validate="one_to_one")
    result = []
    for name, b in day.groupby("series", sort=False):
        b = b.reset_index(drop=True)
        cases = x[x.series.eq(name)]
        picks = []
        for _, g in cases[cases.available].groupby("checkpoint"):
            for _, selected in g.groupby("horizon"):
                for _, known in selected.groupby(selected.state.eq("complete")):
                    picks.append(known.iloc[len(known)//2])
        priced = [row for row in picks if row.stop_index >= 0]
        if name in d.NATIVE:
            source, _ = d.native.bars(name)
        elif name in d.EQ:
            source = None
        else:
            source = d.wave.source.Tape(name.split("_")[0])
        for r in priced:
            s = b.iloc[int(r.day_index)]
            delta = {"1h": 60, "4h": 240, "1D": s.close_minute-s.open_minute}[r.frame]
            assert r.decision_minute == s.open_minute+delta
            assert r.mature_minute == b.iloc[int(r.stop_index)].close_minute
            price, origin = source_prefix(source, r, s)
            np.testing.assert_allclose(price, [r.prefix_hi, r.prefix_lo], atol=1e-9)
            g = b[(b.week == r.week) & (b.index < r.day_index)]
            assert len(g) == r.ordinal-1 and g.gradeable_day.all()
            lags = b.iloc[int(r.day_index)-14:int(r.day_index)].daily_width
            np.testing.assert_allclose(r.adr14, lags.mean(), atol=1e-11)
            assert len(lags) == 14 and lags.notna().all()
            w_hi = max(r.prefix_hi, g.grade_hi.max())
            w_lo = min(r.prefix_lo, g.grade_lo.min())
            np.testing.assert_allclose([w_hi, w_lo], [r.w_hi, r.w_lo], atol=1e-11)
            if np.isfinite(r.awr14):
                old = pd.Timestamp(r.week)-pd.Timedelta(weeks=14)
                earlier = b[(b.week >= str(old.date())) & (b.week < r.week)]
                groups = list(earlier.groupby("week"))
                assert len(groups) == 14 and earlier.gradeable_day.all()
                value = np.mean([u.grade_hi.max()-u.grade_lo.min() for _, u in groups])
                np.testing.assert_allclose(value, r.awr14, atol=1e-11)
                assert int(earlier.close_minute.max()) == r.awr_asof < s.open_minute
            follow = b.iloc[int(r.day_index)+(r.frame == "1D"):int(r.stop_index)+1]
            v = bounds(g, follow, r.prefix_hi, r.prefix_lo, w_hi, w_lo, r.adr14, r.frame != "1D")
            np.testing.assert_allclose(v, [r.extension_up, r.extension_down, r.y_lo, r.y_hi, r.barrier], atol=1e-10)
            result.append({
                "series": name, "week": r.week, "session": r.session, "checkpoint": r.checkpoint, "horizon": r.horizon,
                "decision_utc": pd.to_datetime(int(r.decision_minute), unit="m", utc=True).isoformat(),
                "source_prefix": origin, "adr14": r.adr14, "awr14": r.awr14,
                "wtd_high": w_hi, "wtd_low": w_lo, "prefix_high": r.prefix_hi, "prefix_low": r.prefix_lo,
                "up_adr14": v[0], "down_adr14": v[1], "target_lo": v[2], "target_hi": v[3], "barrier": v[4],
                "state": r.state,
            })
        del source
        unavailable = cases[~cases.available]
        assert unavailable.y_lo.isna().all() and unavailable.barrier.eq(-1).all()
    return pd.DataFrame(result)


def calc_delta(control, trial, at):
    e0, e1 = at-control, at-trial
    return .80*(np.maximum(e0, 0)-np.maximum(e1, 0)) + .20*(np.maximum(-e0, 0)-np.maximum(-e1, 0))


def verify_intervals():
    p = pd.read_csv(d.ROOT/"PRIMARY_INTERVALS.csv")
    f = d.read_frame(d.ROOT/"CALLS.parquet").query("phase == 'forward'")
    y = d.read_frame(d.ROOT/"OUTCOMES_forward.parquet")
    f = f.merge(y, on=d.KEY, validate="one_to_one")
    vectors = [[], [], []]
    floor = np.datetime64("2018-01-01")
    nblock = (np.datetime64("2021-12-31")-floor).astype(int)//28+1
    for item in p.itertuples(index=False):
        pk, qk = item.challenger+"_q80", item.baseline+"_q80"
        g = f[(f.series == item.series) & (f.checkpoint == item.checkpoint) & (f.horizon == item.horizon)].dropna(
            subset=[pk, qk, "y_lo"])
        lo, hi = g.y_lo.to_numpy(), g.y_hi.to_numpy()
        trial, control = g[pk].to_numpy(), g[qk].to_numpy()
        complete = np.isfinite(hi)
        at = calc_delta(control, trial, lo)
        extremes = np.vstack((at, calc_delta(control, trial, np.maximum(lo, trial)),
                              calc_delta(control, trial, np.maximum(lo, control))))
        values = [np.where(complete, at, np.nan), np.where(complete, at, extremes.min(axis=0)),
                  np.where(complete, at, extremes.max(axis=0))]
        weeks = g.week.to_numpy("datetime64[D]")
        for index, (tag, arr) in enumerate(zip(("exact", "worst", "best"), values, strict=True)):
            is_known = np.isfinite(arr)
            n = is_known.sum()
            ids = (weeks[is_known]-floor).astype(int)//28
            v = arr[is_known]
            m = v.mean() if n else np.nan
            k = len(np.unique(ids))
            mass = np.bincount(ids, weights=v-m, minlength=nblock) / n * np.sqrt(k/(k-1)) if k >= 2 else np.zeros(nblock)
            vectors[index].append(mass)
            np.testing.assert_allclose([m, np.linalg.norm(mass)], [getattr(item, tag+"_gain"), getattr(item, tag+"_se")], atol=2e-12)
    for i, (tag, v) in enumerate(zip(("exact", "worst", "best"), vectors, strict=True)):
        z = np.stack(v)
        norms = np.linalg.norm(z, axis=1)
        zs = np.divide(z, norms[:, None], out=np.zeros_like(z), where=norms[:, None] > 1e-15)
        signs = np.random.default_rng(291105+i).choice([-1., 1.], size=(8192, nblock))
        critical = np.quantile(np.abs(signs @ zs.T).max(axis=1), .95, method="higher")
        np.testing.assert_allclose(critical, p[tag+"_family_critical"], atol=1e-12)
        if p[tag+"_low"].notna().any():
            selected = p[tag+"_low"].notna()
            np.testing.assert_allclose(p.loc[selected, tag+"_gain"]-critical*norms[selected],
                                       p.loc[selected, tag+"_low"], atol=1e-12)
            np.testing.assert_allclose(p.loc[selected, tag+"_gain"]+critical*norms[selected],
                                       p.loc[selected, tag+"_high"], atol=1e-12)
    return len(p)


def fixtures():
    g = pd.DataFrame({"grade_hi":[102., 105., np.nan], "grade_lo":[99., 98., np.nan]})
    np.testing.assert_equal(bounds(None, g, 102, 99, 104, 98.5, 2., True), (.5, .25, .75, np.inf, 1))
    np.testing.assert_equal(bounds(None, g.dropna(), 102, 99, 106, 97., 2., True), (0., 0., 0., 0., 0))
    bad = g.dropna().copy()
    bad.loc[0, "grade_hi"] = 100
    np.testing.assert_equal(bounds(None, bad, 102, 99, 106, 97., 2., True), (0., 0., 0., np.inf, -1))
    return ["exact_zero", "censored_with_witnessed_barrier", "conflicting_intraday_remainder"]


def run():
    design = d.verify("REGISTRATION.json")
    lock = d.verify("FORECAST_LOCK.json")
    marked = d.verify("OUTCOMES_forward.json")
    result = d.verify("SCORES.json")
    assert design["utc"] < lock["utc"] < marked["utc"] < result["utc"]
    assert lock["new_forward_labels_joined"] == 0
    fixtures_checked = fixtures()
    raw = raw_audit()
    comparisons = verify_intervals()
    assert comparisons == result["primary_tests"]
    d.write("SOURCE_TRACES.csv", raw)
    d.seal("VERIFICATION.json", ["verify_weekly.py", "SOURCE_TRACES.csv", "SCORES.json"],
           exact_primary_intervals=comparisons, raw_checkpoints=len(raw), path_fixtures=fixtures_checked,
           outer_source_test="literal closed UTC minutes, as-of week windows and retained limits",
           reserve="2022-01-01")
    print("verified", comparisons, "primary intervals", len(raw), "source paths", flush=True)


def deliver():
    d.verify("VERIFICATION.json")
    files = [p.name for p in d.ROOT.iterdir() if p.is_file() and p.name != "DELIVERY.json"]
    assert "REPORT.md" in files and not any(s.endswith(".partial") for s in files)
    d.seal("DELIVERY.json", sorted(files), experiment=5, outcome="completed", reserve="2022-01-01")


if __name__ == "__main__":
    if "--deliver" in sys.argv:
        deliver()
    else:
        run()
