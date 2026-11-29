"""Independent source-path and score readback for experiment 04."""
import sys

import remaining_adr as r
import numpy as np
import pandas as pd

from path_bounds import FIELDS, HEADS, PROBES, one_path


def reference(x, fr, adr, inc):
    """Adjudicate the two admissible survival prefixes separately."""
    stop = min(x[:fr, 2]) - inc
    delay, future = x[fr], x[fr+1:]
    fields = {k: np.nan for k in FIELDS}
    fields["stop_signed"] = stop
    cancel = 1 if delay[2] <= stop else 2 if future[0, 0] <= stop else 0
    if cancel:
        fields.update(status=1, cancel_reason=cancel)
    elif np.isnan(delay[0]) or np.isnan(future[0, 0]):
        fields["status"] = 2
    else:
        fields["status"] = 3
    if fields["status"] != 3:
        for head in HEADS:
            fields[f"{head}_lo"] = 0.
            fields[f"{head}_hi"] = np.inf if fields["status"] == 2 else 0.
        return fields

    fill = future[0, 6]
    liquid = future[0, 0]
    last = len(future)-1
    fields.update(fill_signed=fill, deadline_dist=(future[last, 0]-fill)/adr)
    ends = {}
    for edge, low, high, final in (("lo", 2, 4, False), ("hi", 3, 5, True)):
        event, reason = next(
            ((j, 4 if np.isnan(a[0]) else 2 if a[0] <= stop else 3)
             for j, a in enumerate(future) if
             (np.isnan(a[0]) or a[0] <= stop or (j < last and a[low] <= stop))),
            (last, 1),
        )
        ends[edge] = event, reason
        opened_through = event + (reason != 4)
        opened = future[:opened_through, 0]
        closed = future[:event]
        crossing_open = opened[opened > stop]
        crossing_high = future[:event + (final and reason == 3), high]
        upper_price = max(np.r_[fill, crossing_open, crossing_high])
        close = closed[:, 1]
        travel = np.cumsum(abs(np.diff(np.r_[liquid, close])))
        displacement = close-liquid
        adverse_for_clean = np.maximum.accumulate((fill-closed[:, low])/adr)
        clean = ((displacement >= .5*travel) & (travel > 0) & (adverse_for_clean <= .125 + 1e-10))
        lo_level = 3 if edge == "lo" else 2
        adverse_marks = np.r_[fill, opened, closed[:, lo_level]]
        if final and reason == 3:
            adverse_marks = np.r_[adverse_marks, future[event, 2]]
        head_values = {"cross": (upper_price-fill)/adr, "close": max(np.r_[0., (close-fill)/adr]),
                       "clean": max(np.r_[0., (close[clean]-fill)/adr]),
                       "adverse": (fill-min(adverse_marks))/adr, "chop": max(np.r_[0., travel-abs(displacement)])/adr}
        if final and reason == 4:
            head_values.update(cross=np.inf, adverse=np.inf)
            if event < last:
                head_values.update(close=np.inf, chop=np.inf)
                if len(adverse_for_clean) == 0 or adverse_for_clean[-1] <= .125 + 1e-10:
                    head_values["clean"] = np.inf
        if not final:
            cross_tick = np.r_[np.flatnonzero((opened-fill)/adr >= .25-1e-10),
                               np.flatnonzero((crossing_high-fill)/adr >= .25-1e-10)]
            if cross_tick.size:
                fields["cross25_age"] = min(cross_tick)
            close_tick = (close-fill)/adr >= .25-1e-10
            if close_tick.any():
                fields["close25_age"] = 1 + np.flatnonzero(close_tick)[0]
            if (close_tick & clean).any():
                fields["clean25_age"] = 1 + np.flatnonzero(close_tick & clean)[0]
        for head, value in head_values.items():
            fields[f"{head}_{edge}"] = value
    a, why_a = ends["lo"]
    b, why_b = ends["hi"]
    fields.update(end_reason=why_b, last_observed_age=b-(why_b == 4))
    if why_a in (2, 3):
        fields["first_possible_fail"] = a
    if why_b in (2, 3):
        fields["first_certain_fail"] = b
        fields["adverse_lo"] = max(fields["adverse_lo"], (fill-stop)/adr)
    return fields


def fixtures():
    x = np.tile([100., 100., 99.8, 99.8, 100.2, 100.2, 100.1], (66, 1))
    x[:5, 2:4] = 97.
    traces = {"flat": x}
    same = x.copy()
    same[6, 2:6] = [96., 96., 103., 103.]
    traces["same_minute_cross_and_stop"] = same
    delay = x.copy()
    delay[5, 2:4] = 96.
    traces["latency_cancel"] = delay
    late = x.copy()
    late[-1, 0] = 103.
    traces["deadline_opening_cross"] = late
    no_late = x.copy()
    no_late[-1] = np.nan
    traces["missing_deadline_opening"] = no_late
    clean = x.copy()
    clean[6:9, 1] = [100.8, 101.7, 102.8]
    clean[6:9, 4:6] = [[100.9, 100.9], [101.8, 101.8], [102.9, 102.9]]
    traces["clean_gradual_close"] = clean
    broken = clean.copy()
    broken[6, 2:4] = 98.4
    broken[7] = np.nan
    traces["gap_after_adverse_budget"] = broken
    for name, arr in traces.items():
        expected = reference(arr, 5, 10., .1)
        row = one_path(arr, 5, 5, 10., .1)
        np.testing.assert_allclose(row, [expected[k] for k in FIELDS], atol=1e-12, err_msg=name)
    assert reference(same, 5, 10., .1)["cross_hi"] >= .25
    assert reference(same, 5, 10., .1)["close_hi"] < .25
    assert reference(delay, 5, 10., .1)["status"] == 1
    assert reference(late, 5, 10., .1)["cross25_age"] == 59
    assert reference(no_late, 5, 10., .1)["close_hi"] == 0.
    assert reference(clean, 5, 10., .1)["clean25_age"] == 3
    assert reference(broken, 5, 10., .1)["clean_hi"] == 0.
    return list(traces)


def convert(tape, a, b, side):
    minutes = np.arange(a, b+1)*60_000
    indexes = tape.index.get_indexer(minutes)
    quotef = tape.data.reindex(minutes)
    v = (indexes >= 0) & tape.valid[np.maximum(indexes, 0)]
    if tape.market == "USTech":
        v &= quotef.ask_open.gt(quotef.bid_open).to_numpy()
    numeric = quotef[["bid_open", "bid_high", "bid_low", "bid_close",
                      "ask_open", "ask_high", "ask_low", "ask_close"]].to_numpy()
    bo, bh, bl, bc, ao, ah, al, ac = numeric.T
    if tape.market == "EURUSD":
        values = [bo, bc, bl, bl, bh, bh, ao] if side == 1 else [-ao, -ac, -ah, -ah, -al, -al, -bo]
    else:
        o, c = (bo+ao)/2, (bc+ac)/2
        intersections = np.vstack((o, c, (bh+al)/2, (bl+ah)/2))
        least_low = np.minimum(intersections.min(axis=0), al)
        least_high = np.maximum(intersections.max(axis=0), bh)
        possible_low = (bl+al)/2
        possible_high = (bh+ah)/2
        values = ([o, c, possible_low, least_low, least_high, possible_high, o+.75] if side == 1 else
                  [-o, -c, -possible_high, -least_high, -least_low, -possible_low, -o+.75])
        values = [value-.375 for value in values]
    out = np.column_stack(values)
    out[~v] = np.nan
    return out, numeric, v


def source_traces(market):
    tape = r.prior.source.Tape(market)
    source_receipt = r.load(r.ROOT / f"OUTCOMES_forward_{market}.json")["tape"]
    assert tape.receipt == source_receipt
    session = r.rulers(market).query("admitted").set_index("date_id")
    increment = r.prior.source.numbers(market)[0]
    results = []
    for frame in r.FRAMES:
        tag = f"{market}_{frame}"
        outcomes = r.read_table(r.ROOT / f"OUTCOMES_forward_{tag}.parquet")
        forecasts = r.read_table(r.ROOT / f"ISSUED_{tag}.parquet",
                                 columns=r.KEY+["common", "decision_minute", "project_clock", "has_macd"])
        waves = r.read_table(r.WAVE / f"FEATURES_{tag}.parquet", columns=r.RANGE_COLUMNS,
                             filters=[("year", ">=", 2018)])
        x = outcomes.merge(forecasts, on=r.KEY, validate="one_to_one")
        x = x.merge(waves, on=r.KEY, validate="one_to_one")
        cases = [
            ("cancel_latency", x.cancel_reason.eq(1)), ("cancel_open", x.cancel_reason.eq(2)),
            ("unknown_fill", x.status.eq(2)), ("stop_open", x.end_reason.eq(2)),
            ("stop_in_minute", x.end_reason.eq(3)), ("missing_path", x.end_reason.eq(4)),
            ("close_and_clean", x.common & x.clean_lo.ge(.25)),
            ("cross_only", x.common & x.cross_lo.ge(.25) & x.close_hi.lt(.25)),
            ("ambiguous_cross", x.common & x.cross_lo.lt(.25) & x.cross_hi.ge(.25)),
            ("ambiguous_clean", x.common & x.clean_lo.lt(.25) & x.clean_hi.ge(.25)),
            ("survives_full", x.end_reason.eq(1) & x.common),
        ]
        for reason, keep in cases:
            entries = x[keep]
            if entries.empty:
                continue
            picks = entries.iloc[np.unique(np.linspace(len(entries)*.1, len(entries)*.9, 3).astype(int))]
            for row in picks.itertuples(index=False):
                d = session.loc[row.date_id]
                cutoff = min(row.decision_minute + 60, d.close_minute-1)
                path, raw, valid = convert(tape, row.decision_minute-frame, cutoff, row.side)
                expected = reference(path, frame, d.adr, increment)
                np.testing.assert_allclose([getattr(row, k) for k in FIELDS],
                                           [expected[k] for k in FIELDS], rtol=1e-10, atol=1e-12, err_msg=reason)
                if row.common:
                    _, prefix, observed = convert(tape, d.open_minute, row.decision_minute-1, row.side)
                    assert observed.all()
                    day_span = prefix[:, 1].max()-prefix[:, 2].min()
                    midpoint = (prefix[-1, 3]+prefix[-1, 7])/2
                    np.testing.assert_allclose([row.span_bps, row.used10, row.used14, row.used20],
                                               [1e4*day_span/midpoint, day_span/d.adr10, day_span/d.adr, day_span/d.adr20],
                                               atol=1e-9)
                c, values, columns, _, _ = r.project.tape(market, frame)
                j = np.searchsorted(c, row.decision_minute)
                exact_clock = j < len(c) and c[j] == row.decision_minute
                assert bool(row.project_clock) == exact_clock
                if exact_clock:
                    assert bool(row.has_macd) == np.isfinite(values[j, int(row.side == -1), columns.index("macd")])
                results.append({
                    "market": market, "frame": frame, "trace": reason, "session": str(d.session),
                    "decision_utc": pd.Timestamp(row.decision_minute, unit="m", tz="UTC").isoformat(),
                    "side": row.side, "adr14": d.adr, "source_minutes": len(path), "valid_minutes": int(valid.sum()),
                    "historical_bid_entry_open": raw[frame+1, 0], "historical_ask_entry_open": raw[frame+1, 4],
                    "status": row.status, "execution_fill_price": row.side*row.fill_signed,
                    "structural_stop_price": row.side*row.stop_signed, "end_reason": row.end_reason,
                    **{k: expected[k] for k in FIELDS[12:]},
                })
    return results


def daily_numpy(date, values):
    known = np.isfinite(values)
    u, ids, count = np.unique(date[known], return_inverse=True, return_counts=True)
    return u, np.bincount(ids, weights=values[known])/count


def independent_scores():
    primary = pd.read_csv(r.ROOT / "PRIMARY_INTERVALS.csv", dtype={"probe": str})
    inputs = {}
    vectors = [[], [], []]
    first_day = np.datetime64("2018-01-01").astype(int)
    for item in primary.itertuples(index=False):
        tag = f"{item.market}_{item.frame}"
        if tag not in inputs:
            p = r.read_table(r.ROOT / f"ISSUED_{tag}.parquet").query("common")
            y = r.read_table(r.ROOT / f"OUTCOMES_forward_{tag}.parquet")
            inputs[tag] = p.merge(y, on=r.KEY, validate="one_to_one")
        x = inputs[tag]
        limits = PROBES[item.head]
        p = x[[f"{item.head}_{item.challenger}_{i}" for i in (1, 2, 3)]].to_numpy("float64")
        q = x[[f"{item.head}_{item.benchmark}_{i}" for i in (1, 2, 3)]].to_numpy("float64")
        lo = (x[f"{item.head}_lo"].to_numpy()[:, None] >= np.array(limits)-1e-10).sum(axis=1)
        hi = (x[f"{item.head}_hi"].to_numpy()[:, None] >= np.array(limits)-1e-10).sum(axis=1)
        if item.probe == "0.25":
            y_candidates = (np.array([[0.], [1.]]),)
            p, q = p[:, 1:2], q[:, 1:2]
            lo, hi = (lo >= 2).astype(int), (hi >= 2).astype(int)
        else:
            y_candidates = (np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., 1., 1.]]),)
        delta = np.array([((q-y)**2-(p-y)**2).mean(axis=1) for y in y_candidates[0]]).T
        accepted = (np.arange(delta.shape[1])[None] >= lo[:, None]) & (np.arange(delta.shape[1])[None] <= hi[:, None])
        vals = [np.where(lo == hi, delta[np.arange(len(lo)), lo], np.nan),
                np.min(np.where(accepted, delta, np.inf), axis=1),
                np.max(np.where(accepted, delta, -np.inf), axis=1)]
        for arr, all_vectors, label in zip(vals, vectors, ("resolved", "worst", "best"), strict=True):
            dates, daily = daily_numpy(x.date_id.to_numpy(), arr)
            mean = daily.mean()
            np.testing.assert_allclose(mean, getattr(item, f"{label}_gain"), atol=2e-13)
            grp = (dates-first_day)//28
            size = (np.datetime64("2021-12-31").astype(int)-first_day)//28+1
            count = (np.bincount(grp, minlength=size) > 0).sum()
            anom = np.bincount(grp, weights=daily-mean, minlength=size)
            influence = anom/len(daily)*np.sqrt(count/(count-1))
            all_vectors.append(influence)
            np.testing.assert_allclose(np.linalg.norm(influence), getattr(item, f"{label}_se"), atol=2e-13)
    for index, (label, arr) in enumerate(zip(("resolved", "worst", "best"), vectors, strict=True)):
        values = np.stack(arr)
        sigmas = np.linalg.norm(values, axis=1)
        normalized = np.divide(values, sigmas[:, None], out=np.zeros_like(values), where=sigmas[:, None]>1e-15)
        signs = np.random.default_rng(291104+index).choice([-1., 1.], size=(8192, values.shape[1]))
        critical = np.quantile(np.abs(signs @ normalized.T).max(axis=1), .95, method="higher")
        np.testing.assert_allclose(critical, primary[f"{label}_family_critical"], atol=2e-13)
        for operator, stem in ((1, "high"), (-1, "low")):
            expected = primary[f"{label}_gain"] + operator*critical*sigmas
            np.testing.assert_allclose(expected, primary[f"{label}_{stem}"], atol=2e-13)
    return len(primary)


def run():
    lock = r.verify("FORECAST_LOCK.json")
    scores = r.verify("SCORES.json")
    assert lock["forward_labels_joined"] == 0 and lock["utc"] < scores["utc"]
    for market in r.MARKETS:
        outcome = r.verify(f"OUTCOMES_forward_{market}.json")
        assert lock["utc"] < outcome["utc"] < scores["utc"]
    constructed = fixtures()
    tables = [row for market in r.MARKETS for row in source_traces(market)]
    contrasts = independent_scores()
    r.write_frame("RAW_TRACES.csv", pd.DataFrame(tables))
    r.seal("VERIFICATION.json", ["RAW_TRACES.csv", "verify_remaining.py", "SCORES.json"],
           constructed_paths=constructed, raw_paths=len(tables), primary_intervals_rederived=contrasts,
           source_prefix_rulers_and_project_exact_clock=True, reserve_start="2022-01-01")
    print(f"Verified {len(tables)} source paths, {len(constructed)} fixtures, {contrasts} primary intervals", flush=True)


def deliver():
    r.verify("VERIFICATION.json")
    files = [p.name for p in r.ROOT.iterdir() if p.is_file() and p.name != "DELIVERY.json"]
    assert "REPORT.md" in files and not any(n.endswith(".partial") for n in files)
    r.seal("DELIVERY.json", sorted(files), experiment=4, outcome="completed_reused_development",
           reserve_start="2022-01-01", last_session="2021-12-20")


if __name__ == "__main__":
    if "--deliver" in sys.argv:
        deliver()
    else:
        run()
