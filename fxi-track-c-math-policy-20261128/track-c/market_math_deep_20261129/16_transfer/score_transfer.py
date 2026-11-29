"""Join forward outcomes after the calls are sealed and grade paired forecasts."""

from build_transfer import (
    DAILY, FRAMES, HEADS, MARKETS, MIN, ROOT, START_2018, STOP, c, labels, read_json, seal, verify, write_json,
    write_table,
)
from fit_transfer import MODELS, attach_identity, call_file, label_position, predict, read_prefix, tag
import joblib
import numpy as np
import pandas as pd

SCORE_COVARIATES = (
    "source_spread_bps", "bar_range_bps", "return_1_bps", "tr20_bps", "closevol5_bps",
    "macd", "rads_level", "ema174_distance",
)
TESTS = {
    "all": (
        ("native", "seasonal"), ("native", "price"), ("elapsed", "native"), ("higher", "native"),
        ("clock_zero", "native"), ("market_zero", "native"), ("pool_full", "native"),
        ("pool_size", "native"), ("hold_market", "native"), ("hold_clock", "native"),
    ),
    "clock_common": (
        ("clock_zero", "native"), ("clock_native_same_t", "native"), ("clock_native_same_t", "clock_zero"),
    ),
    "clock_distinct": (("clock_zero", "native"), ("pool_full", "native"), ("hold_clock", "native")),
    "market_common": (("market_zero", "native"), ("hold_market", "native"), ("pool_size", "native")),
    "higher_present": (("higher", "native"),),
    "exact24": (("exact24_native", "native"), ("higher", "native"), ("market_zero", "native"), ("pool_full", "native")),
    "daily_non24": (("higher", "native"), ("market_zero", "native"), ("pool_full", "native")),
}
ADVERSE_ARMS = {"clock_zero", "clock_native_same_t", "market_zero", "pool_full", "pool_size", "hold_market", "hold_clock",
                "higher", "exact24_native"}


def outcome_file(m, width):
    return f"FORWARD_LABELS_{m}_{width}.parquet"


def groups(f):
    # Chronological NY17 or cash session date was inherited from the schedule.
    year = pd.to_datetime(f.date_id.to_numpy(), unit="D").year.to_numpy()
    return {"period": np.ones(len(f), dtype=bool), **{str(y): year == y for y in sorted(set(year))}}


def rosters(f, width):
    valid = np.ones(len(f), dtype=bool)
    z = {
        "all": valid,
        "market_common": f.same_market_pair_tu_scheduled.to_numpy(),
        "higher_present": f.higher_t.to_numpy() >= 0,
    }
    if width != DAILY:
        z["clock_common"] = f.common_clock_scheduled.to_numpy()
        z["clock_distinct"] = ~z["clock_common"]
    else:
        z["exact24"] = f.u.to_numpy() - f.t.to_numpy() == 1440
        z["daily_non24"] = (f.u.to_numpy() > 0) & ~z["exact24"]
    return z


def count_vec(ix, mask, length):
    return np.bincount(ix[mask], minlength=length)


def add_vec(ix, x, mask, length):
    return np.bincount(ix[mask], weights=x[mask], minlength=length)


def average(total, n):
    return np.divide(total, n, out=np.full(len(total), np.nan), where=n > 0)


def mean_on_days(a, filter_days):
    z = a[filter_days]
    good = np.isfinite(z)
    return z[good].mean() if good.any() else np.nan


def get_census(f, market, width, phase, partition, scopes):
    rows = []
    q_complete = f.complete.to_numpy()
    resolved = np.isfinite(f.up.to_numpy())
    move = f.delta_bps.to_numpy()
    px = {k: f[k].to_numpy() for k in SCORE_COVARIATES}
    for scope, scope_mask in scopes.items():
        for year, yr_mask in partition.items():
            g = scope_mask & yr_mask
            seen = g & q_complete
            grade = g & resolved
            active = grade & q_complete
            got_higher = g & (f.higher_t.to_numpy() >= 0)
            out = {
                "market": market, "frame_min": width, "phase": phase, "scope": scope, "year": year,
                "status": "resolved" if active.any() else ("unresolved" if g.any() else "no_scheduled_rows"),
                "eligible": int(g.sum()), "sessions": np.unique(f.date_id.to_numpy()[g]).size,
                "feature_supported": int(seen.sum()), "missing_features": int((g & ~q_complete).sum()),
                "target_resolved": int(grade.sum()), "missing_target": int((g & ~resolved).sum()),
                "graded_features_and_target": int(active.sum()), "eligible_with_higher_clock": int(got_higher.sum()),
                "both_clock_features": int((g & f.common_clock_observed.to_numpy()).sum()),
                "both_market_features": int((g & f.same_market_pair_tu_observed.to_numpy()).sum()),
                "exact_unchanged": int((active & (move == 0)).sum()),
                "up": float(f.up.to_numpy()[active].mean()) if active.any() else np.nan,
                "abs10": float(f.abs10.to_numpy()[active].mean()) if active.any() else np.nan,
            }
            for key, values in px.items():
                k = seen & np.isfinite(values)
                out[key + "_supported"] = int(k.sum())
                out[key + "_median"] = float(np.median(values[k])) if k.any() else np.nan
            rows.append(out)
    return rows


def scores_in_cell(f, market, width, phase, partition, scopes, day, day_ix, by_day):
    rows = []
    n_days = len(day)
    for head in HEADS:
        y = f[head].to_numpy(float)
        known = np.isfinite(y)
        for arm in MODELS:
            column = f"{head}__{arm}"
            structural = column not in f
            p = f[column].to_numpy(float) if not structural else np.full(len(f), np.nan)
            forecast = np.isfinite(p)
            raw_loss = (p - y) ** 2
            raw_nll = np.where(y == 1, -np.log(p), -np.log1p(-p))
            for scope, sm in scopes.items():
                legal = np.ones(len(f), dtype=bool)
                if arm == "clock_native_same_t":
                    legal &= f.common_clock_scheduled.to_numpy()
                if arm == "exact24_native":
                    legal &= f.u.to_numpy() - f.t.to_numpy() == 1440
                grade = sm & known & forecast
                n = count_vec(day_ix, grade, n_days)
                brier = average(add_vec(day_ix, raw_loss, grade, n_days), n)
                nll = average(add_vec(day_ix, raw_nll, grade, n_days), n)
                rate = average(add_vec(day_ix, y, grade, n_days), n)
                probability = average(add_vec(day_ix, p, grade, n_days), n)
                if np.any(n > 0):
                    keep = n > 0
                    by_day.append(pd.DataFrame({
                        "market": market, "frame_min": width, "phase": phase, "head": head, "scope": scope,
                        "arm": arm, "date_id": day[keep], "rows": n[keep], "brier": brier[keep],
                        "log_loss": nll[keep], "event_rate": rate[keep], "mean_probability": probability[keep],
                    }))
                for year, ym in partition.items():
                    target_days = count_vec(day_ix, ym & sm, n_days) > 0
                    issued = ym & sm & legal & forecast
                    evaluation = ym & grade
                    p_mean = mean_on_days(probability, target_days)
                    actual = mean_on_days(rate, target_days)
                    state = "graded"
                    if not evaluation.any():
                        state = "unsupported_arm" if structural else ("no_scheduled_rows" if not (ym & sm & legal).any()
                                                                       else ("no_resolved_labels" if issued.any() else "no_calls"))
                    rows.append({
                        "market": market, "frame_min": width, "phase": phase, "head": head, "scope": scope,
                        "arm": arm, "year": year, "status": state, "eligible": int((ym & sm & legal).sum()),
                        "issued": int(issued.sum()), "known": int(evaluation.sum()),
                        "ungraded_issued": int((issued & ~known).sum()), "graded_days": int(np.count_nonzero(target_days & (n > 0))),
                        "brier": mean_on_days(brier, target_days), "log_loss": mean_on_days(nll, target_days),
                        "mean_prediction": p_mean, "event_rate": actual, "calibration_gap": p_mean - actual,
                    })
    return rows


def contrasts_in_cell(f, market, width, phase, scopes, day, day_ix):
    local, all_series, prep = [], [], []
    n_days = len(day)
    for head in HEADS:
        y = f[head].to_numpy(float)
        known = np.isfinite(y)
        for scope, scope_mask in scopes.items():
            for test, control in TESTS[scope]:
                if width == 10 and test == "hold_clock":
                    # Ten minutes are excluded from the full pool, so the two fitted arms coincide.
                    continue
                a, b = f"{head}__{test}", f"{head}__{control}"
                if a not in f or b not in f:
                    continue
                p, q = f[a].to_numpy(float), f[b].to_numpy(float)
                share = scope_mask & np.isfinite(p) & np.isfinite(q)
                resolved = share & known
                if not share.any():
                    continue
                n = count_vec(day_ix, resolved, n_days)
                d0 = q**2 - p**2
                d1 = (1 - q)**2 - (1 - p)**2
                d = np.where(y == 1, d1, d0)
                obs = average(add_vec(day_ix, d, resolved, n_days), n)
                ident = {
                    "market": market, "frame_min": width, "phase": phase, "head": head, "scope": scope,
                    "test": test, "control": control, "paired_issued": int(share.sum()),
                    "paired_graded": int(resolved.sum()), "paired_missing": int((share & ~known).sum()),
                    "scope_covers_entire_cell": bool(scope_mask.all()),
                }
                series_items = [("resolved", obs)]
                if test in ADVERSE_ARMS and scope in ("all", "clock_common", "exact24"):
                    both = count_vec(day_ix, share, n_days)
                    lower = average(add_vec(day_ix, np.where(known, d, np.minimum(d0, d1)), share, n_days), both)
                    upper = average(add_vec(day_ix, np.where(known, d, np.maximum(d0, d1)), share, n_days), both)
                    series_items.extend((("lower_assignment", lower), ("upper_assignment", upper)))
                for assignment, values in series_items:
                    ok = np.isfinite(values)
                    local.append({**ident, "assignment": assignment})
                    all_series.append(pd.Series(values[ok], index=day[ok]))
                    if assignment == "resolved":
                        paired_nll = np.where(y == 1, np.log(p) - np.log(q), np.log1p(-p) - np.log1p(-q))
                        nd = average(add_vec(day_ix, paired_nll, resolved, n_days), n)
                        prep.append({**ident, "mean_paired_nll_gain": mean_on_days(nd, np.ones(n_days, dtype=bool)),
                                     "exactly_equal_probabilities": int((share & (p == q)).sum())})
    return local, all_series, prep


def verify_trace(tape, market, y):
    obj = read_json(ROOT / f"PREFIX_TRACE_{market}.json")
    latest = []
    model_dict = joblib.load(ROOT / "MODELS.joblib")
    for trace in obj["checks"]:
        if "t_minute" not in trace:
            latest.append(trace)
            continue
        width = trace["frame"]
        t = trace["t_minute"]
        u = trace["mature_minute"]
        raw_clocks = np.arange(t - width, t, dtype=np.int64) * MIN
        ip = tape.index.get_indexer(raw_clocks)
        assert (ip >= 0).all() and tape.valid[ip].all()
        for k, px in (
            ("open_bid", tape.x["bid_open"][ip[0]]), ("high_bid", tape.x["bid_high"][ip].max()),
            ("low_bid", tape.x["bid_low"][ip].min()), ("close_bid", tape.x["bid_close"][ip[-1]]),
            ("close_ask", tape.x["ask_close"][ip[-1]]),
        ):
            trace[k] = float(px)
        assert trace["source_close_bid"] == trace["close_bid"]
        x = attach_identity(read_prefix(market, width, lower=t, upper=t + 1), market, width)
        calls = pd.read_parquet(ROOT / call_file(market, width), filters=[("t", "==", t)], use_threads=False)
        yi, ok = label_position(y.t.to_numpy(), np.array([t]))
        assert ok[0] and y.u.iloc[yi[0]] == u
        trace["label_gross_move_bps"] = None
        if np.isfinite(y.delta_bps.iloc[yi[0]]):
            endpoint = tape.index.get_indexer(np.array([u - 1]) * MIN)[0]
            assert endpoint >= 0 and tape.valid[endpoint]
            target_bid = tape.x["bid_close"][endpoint]
            target_ask = tape.x["ask_close"][endpoint]
            start_tick_sum = np.rint(trace["close_bid"] * tape.unit) + np.rint(trace["close_ask"] * tape.unit)
            end_tick_sum = np.rint(target_bid * tape.unit) + np.rint(target_ask * tape.unit)
            gain = 1e4 * np.log(end_tick_sum / start_tick_sum)
            np.testing.assert_allclose(gain, y.delta_bps.iloc[yi[0]], rtol=1e-7, atol=1e-7)
            trace.update({"label_gross_move_bps": gain, "target_close_bid": target_bid, "target_close_ask": target_ask})
        for head in HEADS:
            check = predict(x, model_dict[tag(market, width, "native")].get(head))
            match = calls[f"{head}__native"].to_numpy()
            np.testing.assert_allclose(check, match, rtol=0, atol=0, equal_nan=True)
            trace[f"native_{head}_probability"] = float(match[0]) if np.isfinite(match[0]) else None
        latest.append(trace)
    return latest


def phase_data(calls, earlier, forward, phase):
    f = calls[calls.t.lt(START_2018) if phase == "gate" else calls.t.ge(START_2018)].copy()
    y = earlier if phase == "gate" else forward
    ix, match = label_position(y.t.to_numpy(), f.t.to_numpy())
    assert match.all() and np.array_equal(y.u.to_numpy()[ix], f.u.to_numpy())
    for key in (*HEADS, "delta_bps"):
        f[key] = y[key].to_numpy()[ix]
    return f


def run():
    verify("SCORE_REGISTRATION.json")
    verify("FORECAST_LOCK.json")
    coverage, metrics, by_day, traces, census, elapsed, fit_changes = [], [], [], [], [], [], []
    registries = {"gate": ([], []), "forward": ([], [])}
    outputs = []
    for market in MARKETS:
        tape = c.source.Tape(market)
        proof = read_json(ROOT / f"SOURCE_{market}.json")
        assert tape.receipt == proof["safe_tape"]
        y, early = {}, {}
        for width in (1, DAILY):
            calls = pd.read_parquet(ROOT / call_file(market, width), columns=["t", "u"], use_threads=False)
            f = calls.loc[calls.t.ge(START_2018)]
            assert f.t.is_unique and (f.u.lt(STOP)).all()
            y[width] = labels(tape, f.t.to_numpy(), f.u.to_numpy())
            file = outcome_file(market, width)
            write_table(file, y[width])
            outputs.append(file)
            early[width] = pd.read_parquet(ROOT / f"EARLY_LABELS_{market}_{width}.parquet", use_threads=False)
        traces.extend(verify_trace(tape, market, y[1]))
        del tape
        identity = []
        for width in FRAMES:
            print("score", market, width, flush=True)
            calls = pd.read_parquet(ROOT / call_file(market, width), use_threads=False)
            split = DAILY if width == DAILY else 1
            for phase in registries:
                f = phase_data(calls, early[split], y[split], phase)
                if not len(f):
                    continue
                phase_partitions = groups(f)
                scopes = rosters(f, width)
                day, day_ix = np.unique(f.date_id.to_numpy(), return_inverse=True)
                coverage.extend(get_census(f, market, width, phase, phase_partitions, scopes))
                metrics.extend(scores_in_cell(f, market, width, phase, phase_partitions, scopes, day, day_ix, by_day))
                plans, series, difference = contrasts_in_cell(f, market, width, phase, scopes, day, day_ix)
                registries[phase][0].extend(plans)
                registries[phase][1].extend(series)
                fit_changes.extend(difference)
                if width == DAILY:
                    link = f.assign(elapsed_min=np.where(f.u > 0, f.u - f.t, -1),
                                    resolved=np.isfinite(f.up), year=pd.to_datetime(f.date_id, unit="D").dt.year)
                    dt = link.groupby(["year", "elapsed_min"]).agg(scheduled=("t", "size"),
                              complete=("complete", "sum"), resolved=("resolved", "sum")).reset_index()
                    elapsed.append(dt.assign(market=market, phase=phase))
                if phase == "forward" and width != DAILY:
                    identity.append({"clock": width, "rows": len(f), "known": int(f.up.notna().sum())})
        base = next(k for k in identity if k["clock"] == 1)
        for grid, selected in (
            ("declared_intraday", [k for k in identity if k["clock"] != 10]),
            ("with_held_10m", identity),
        ):
            census.append({
                "market": market, "scope": grid, "clock_rows": sum(z["rows"] for z in selected),
                "distinct_physical_targets": base["rows"], "redundant_clock_targets": sum(z["rows"] for z in selected) - base["rows"],
                "clock_rows_resolved": sum(z["known"] for z in selected), "distinct_resolved": base["known"],
            })
    for filename, data in (
        ("COVERAGE.csv", pd.DataFrame(coverage)), ("SCORES.csv", pd.DataFrame(metrics)),
        ("DAILY_LINKS.csv", pd.concat(elapsed, ignore_index=True)), ("TARGET_IDENTITY.csv", pd.DataFrame(census)),
        ("PAIRED_LOG_LOSS_AND_IDENTITY.csv", pd.DataFrame(fit_changes)),
        ("DAY_SCORES.parquet", pd.concat(by_day, ignore_index=True)),
    ):
        write_table(filename, data)
        outputs.append(filename)
    all_checks = []
    for phase, (headers, series) in registries.items():
        all_checks.append(c.interval_table(headers, series, phase))
    write_table("PAIRED_BRIER.csv", pd.concat(all_checks, ignore_index=True))
    write_json("TRACES.json", {"checks": traces, "paired_causal_times": True, "exact_forward_label_tu_joins": True,
                                "probability_readback": "exact float32 reproduction from sealed model and prefixes"})
    outputs.extend(("PAIRED_BRIER.csv", "TRACES.json"))
    seal("SCORE_LOCK.json", ("SCORE_REGISTRATION.json", "FORECAST_LOCK.json", *outputs),
         scope="development reuse through 2021-12-20", reserve_rows_scored=0)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "register":
        verify("FIT_REGISTRATION.json")
        seal("SCORE_REGISTRATION.json", ("FIT_REGISTRATION.json", "score_transfer.py"),
             new_forward_targets_joined=0, simultaneous_brier=True)
    else:
        run()
