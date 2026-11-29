"""Join reserved-safe outcomes after the lock, then score and rank the sequence forecasts."""

from build_primes import (
    CUT, FIT_CUT, KEY, MARKETS, MOMENTUM, ORIGINS, ROOT, TICK, archive, c, exact_quotes, seal, table, verify, save,
)
from fit_primes import (
    AGES, BANDS, FIBONACCI, ORDINARY_ARMS, PRIMES, call_file, sequence_columns,
)
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

CHALLENGES = (
    ("smooth_clock", "historical"), ("price", "smooth_clock"), ("ordinary", "price"),
    ("fib", "ordinary"), ("prime", "ordinary"), ("prime_given_fib", "fib"),
    ("prime_without_overlap", "ordinary"), ("prime_shift_one", "ordinary"),
)
PRIME_ARMS = {"prime", "prime_given_fib", "prime_without_overlap", "prime_shift_one"}
EPS = 1e-12


def forward_paths(tape, rows):
    assert rows.part.eq("forward").all() and (rows.u < CUT).all()
    result = []
    step = np.arange(TICK, dtype=np.int64)
    for start in range(0, len(rows), 40_000):
        z = rows.iloc[start:start + 40_000]
        date = z.t.to_numpy(np.int64)
        matrix = date[:, None] + step
        price = exact_quotes(tape, matrix.ravel()).mean(axis=1).reshape(len(z), TICK)
        move = 1e4 * np.log(price / z.path_anchor.to_numpy()[:, None])
        threshold = z.barrier_bps.to_numpy()[:, None]
        first_gap = np.where(~np.isfinite(move), step, TICK).min(axis=1)
        hit = np.abs(move) >= threshold
        first_hit = np.where(hit, step, TICK).min(axis=1)
        hit_before_gap = first_hit < first_gap
        gap_first = first_gap < first_hit
        mark = move[np.arange(len(z)), first_hit.clip(0, TICK - 1)]
        label = np.where(gap_first, np.nan, hit_before_gap.astype(float))
        state = np.select(
            [gap_first, hit_before_gap & (mark > 0), hit_before_gap],
            ["unresolved_gap_first", "upper_witness", "lower_witness"], default="no_hit"
        )
        witness = np.where(hit_before_gap, first_hit + 1, np.where(gap_first, first_gap + 1, 0))
        observed = np.where(hit_before_gap, first_hit + 1, first_gap)
        result.append(z[[*KEY, "part", "year", "t", "u"]].assign(
            outcome_state=state, hit=label, first_witness_offset=witness, preceding_exact_minutes=observed
        ))
    return pd.concat(result, ignore_index=True)


def assert_raw_trace(tape, f):
    traces = []
    clocks, values, names, _, _ = archive.tape(tape.market, 5)
    for origin, g in f.groupby("origin", sort=True):
        eligible = g.loc[g.part.eq("forward") & g.hit.eq(1) & g.age.gt(0)].head(2)
        for row in eligible.to_dict("records"):
            t, origin_t, n = int(row["t"]), int(row["origin_minute"]), int(row["age"])
            session_start = t - row["ny_elapsed"]
            minutes = np.arange(session_start, t + row["first_witness_offset"], dtype=np.int64)
            where = np.searchsorted(tape.index.to_numpy(), minutes * 60_000)
            assert np.array_equal(tape.index.to_numpy()[where], minutes * 60_000)
            assert tape.valid[where].all()
            midpoint = (tape.x["bid_close"][where] + tape.x["ask_close"][where]) / 2
            anchor = midpoint[origin_t - session_start - 1]
            assert t - origin_t == TICK * n
            assert anchor == row["path_anchor"] and row["max_known_quote_minute"] == t - 1
            rel = 1e4 * np.log(midpoint[origin_t - session_start - 1:] / anchor)
            before = rel[:TICK * n + 1]
            assert np.max(np.abs(before)) < row["barrier_bps"]
            np.testing.assert_allclose(before[-1] / row["barrier_bps"], row["move_from_anchor"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.max(before) / row["barrier_bps"], row["max_seen_from_anchor"], rtol=1e-12, atol=1e-12)
            at = np.flatnonzero(np.abs(rel[TICK * n + 1:]) >= row["barrier_bps"])
            assert len(at) and at[0] + 1 == row["first_witness_offset"]
            if origin == "opening_range_break":
                o = origin_t - session_start
                lo, hi = midpoint[:30].min(), midpoint[:30].max()
                np.testing.assert_allclose([lo, hi], [row["first_break_lower"], row["first_break_upper"]], rtol=0, atol=0)
                earlier_watch = midpoint[34:o - 1:5]
                assert ((earlier_watch >= lo) & (earlier_watch <= hi)).all()
                assert anchor < lo or anchor > hi
            else:
                assert origin_t - session_start == TICK
            if row["momentum_exact_clock"]:
                ix = np.searchsorted(clocks, t)
                assert clocks[ix] == t
                np.testing.assert_allclose(
                    values[ix, 0, [names.index(k) for k in MOMENTUM]],
                    np.asarray([row[k] for k in MOMENTUM]), equal_nan=True, rtol=0, atol=0
                )
            traces.append({
                "market": tape.market, "origin": origin, "day": row["day"], "age": n, "origin_minute": origin_t,
                "forecast_minute": t, "maturity_minute": int(row["u"]), "threshold_bps": row["barrier_bps"],
                "origin_midpoint": anchor, "decision_midpoint": row["last_midpoint"],
                "maximum_observed_midpoint_excursion_bps": float(np.max(np.abs(before))),
                "witness_offset": int(at[0] + 1), "witness_move_bps": float(rel[TICK * n + 1 + at[0]]),
                "archived_momentum_exact_match": bool(row["momentum_exact_clock"]),
            })
    return traces


def logs(probability, y):
    p = probability.clip(EPS, 1 - EPS)
    return np.where(y == 1., -np.log(p), -np.log1p(-p))


def score_group(g, model, seq, meta):
    y = g.hit.to_numpy(float)
    age = g.age.to_numpy(int)
    raw = y >= 0
    clustered = g.date_id.to_numpy(int)
    ids, date_ix = np.unique(clustered, return_inverse=True)
    number = len(ids)
    years = pd.to_datetime(ids, unit="D").year.to_numpy()
    dates = {str(v): years == v for v in np.unique(years)}
    selectors = {"period": np.ones(number, dtype=bool), **dates}
    counts = np.bincount(date_ix[raw], minlength=number)
    event = np.bincount(date_ix[raw], weights=y[raw], minlength=number)

    def group_average(values, mask=raw):
        den = np.bincount(date_ix[mask], minlength=number)
        score = np.bincount(date_ix[mask], weights=values[mask], minlength=number)
        return np.divide(score, den, out=np.full(number, np.nan), where=den > 0)

    daily_event = group_average(y)
    binary = np.isin(age, list(set(FIBONACCI) & set(PRIMES)))
    forecasts = {k: g[k + "_p"].to_numpy(float) for k in ORDINARY_ARMS}
    scores, series, summary, placebo, ranks = [], [], [], [], []
    action = {}
    for name, pr in forecasts.items():
        loss = logs(pr, y)
        brier = (pr - y) ** 2
        dayloss = group_average(loss)
        daily_brier = group_average(brier)
        daily_p = group_average(pr)
        action[name] = dayloss
        for year, day_pick in selectors.items():
            take = day_pick & (counts > 0)
            rows = day_pick[date_ix]
            usable = rows & raw
            if not take.any():
                continue
            scores.append({
                **meta, "year": year, "arm": name, "active_intervals": int(rows.sum()), "known_intervals": int(usable.sum()),
                "known_days": int(take.sum()), "missing_label": int((rows & ~raw).sum()), "hit_intervals": int(event[take].sum()),
                "episode_equal_log_loss": float(dayloss[take].mean()), "interval_weighted_log_loss": float(loss[usable].mean()),
                "Brier": float(daily_brier[take].mean()), "mean_probability": float(daily_p[take].mean()),
                "weighted_event_rate": float(daily_event[take].mean()), "calibration_gap": float((daily_p[take] - daily_event[take]).mean()),
            })
    for test, control in CHALLENGES:
        p, q = forecasts[test].clip(EPS, 1 - EPS), forecasts[control].clip(EPS, 1 - EPS)
        d0 = np.log1p(-p) - np.log1p(-q)
        d1 = np.log(p) - np.log(q)
        d = np.where(y == 1., d1, d0)
        masks = {"resolved": group_average(d)}
        if test in PRIME_ARMS:
            include = np.ones(len(y), dtype=bool)
            masks["lower_assignment"] = group_average(np.where(raw, d, np.minimum(d0, d1)), include)
            masks["upper_assignment"] = group_average(np.where(raw, d, np.maximum(d0, d1)), include)
        for assignment, samples in masks.items():
            known = np.isfinite(samples)
            summary.append({
                **meta, "test": test, "control": control, "assignment": assignment, "known_intervals": int(raw.sum()),
                "missing_label_intervals": int((~raw).sum()), "interval_gain": float(d[raw].mean()),
            })
            series.append(pd.Series(samples[known], index=ids[known]))
        if test in PRIME_ARMS:
            for scope, sub in (("prime_and_fibonacci_age", binary), ("all_other_ages", ~binary)):
                values = group_average(d, raw & sub)
                scores.append({
                    **meta, "year": "period", "arm": f"{test}_gain_over_{control}", "scope": scope,
                    "known_intervals": int((raw & sub).sum()), "known_days": int(np.isfinite(values).sum()),
                    "episode_equal_log_loss": float(np.nanmean(values)) if np.isfinite(values).any() else np.nan,
                })
    base = {"ordinary": g.ordinary_logit.to_numpy(), "fib": g.fib_logit.to_numpy()}
    for reference, true in (("ordinary", "prime"), ("fib", "prime_given_fib")):
        baseline = float(np.nanmean(action[reference]))
        true_score = float(np.nanmean(action[true]))
        points = []
        for name, a in model["placebos"].items():
            z = expit(base[reference] + a[reference]["age_offset"][age])
            values = group_average(logs(z, y))
            loss = float(np.nanmean(values))
            points.append(loss)
            placebo.append({
                **meta, "reference": reference, "placebo": name, "loss": loss,
                "gain": baseline - loss, "true_prime_loss": true_score, "true_prime_gain": baseline - true_score,
                "earlier_density_error": seq[name]["earlier_rms_weighted_density_error"],
                **{"y" + year: float(baseline_year - np.nanmean(values[mask])) for year, mask in dates.items()
                   if np.isfinite(values[mask]).any()
                   for baseline_year in (np.nanmean(action[reference][mask]),)},
            })
        loss_vector = np.asarray(points)
        rank = int((loss_vector < true_score - EPS).sum()) + 1
        ranks.append({
            **meta, "reference": reference, "rank_out_of_50": rank, "placebos_beaten": int((loss_vector > true_score + EPS).sum()),
            "equal_placebos": int((np.abs(loss_vector - true_score) <= EPS).sum()),
            "empirical_equal_or_better_tail": (1 + int((loss_vector <= true_score + EPS).sum())) / (1 + len(points)),
            "prime_gain": baseline - true_score, "placebo_gain_median": baseline - np.median(loss_vector),
            "best_placebo_gain": baseline - loss_vector.min(), "worst_placebo_gain": baseline - loss_vector.max(),
        })
    return scores, summary, series, placebo, ranks


def age_support(f):
    out = f.assign(
        graded=f.hit.notna(), known_hit=f.hit.eq(1),
        macd_observed=f.macd.notna(), rads_observed=f.rads_level.notna(), ema_observed=f.ema174_distance.notna()
    )
    agg = out.groupby(["market", "origin", "part", "age"]).agg(
        active=("t", "size"), distinct_days=("date_id", "nunique"), known=("graded", "sum"), hits=("known_hit", "sum"),
        exact_archive_match=("momentum_exact_clock", "sum"), macd=("macd_observed", "sum"),
        rads=("rads_observed", "sum"), ema174=("ema_observed", "sum"),
    ).reset_index()
    agg["prime"] = agg.age.isin(PRIMES)
    agg["fibonacci"] = agg.age.isin(FIBONACCI)
    return agg


def episode_matrix(f, m):
    episode = pd.read_csv(ROOT / f"EPISODES_{m}.csv")
    phase = np.select([episode.date.between("2017-01-01", "2017-12-16"),
                       episode.date.between("2018-01-01", "2021-12-20")], ["gate", "forward"], default="purged")
    episode["part"] = phase
    roster = episode.loc[episode.part.isin(("gate", "forward"))].copy()
    known = f.assign(
        witnessed=f.hit.eq(1), unresolved=f.hit.isna(), observed_zero=f.hit.eq(0),
    ).groupby(["market", "date_id", "origin"], sort=False).agg(
        calls=("t", "size"), known_hits=("witnessed", "sum"), unresolved=("unresolved", "sum"), known_zero=("observed_zero", "sum")
    ).reset_index()
    roster = roster.merge(known, on=["market", "date_id", "origin"], how="left", validate="one_to_one")
    assert roster.known_hits.fillna(0).le(1).all() and roster.unresolved.fillna(0).le(1).all()
    assert roster.calls.fillna(0).eq(roster.active_scheduled).all()
    roster["fully_observed_no_hit"] = roster.calls.gt(0) & roster.calls.eq(roster.known_zero)
    return roster


def both_times(f):
    out = []
    for (market, phase), z in f.groupby(["market", "part"], sort=True):
        a, b = (z.loc[z.origin.eq(k)] for k in ORIGINS)
        observed = np.intersect1d(a.t, b.t)
        known = np.intersect1d(a.loc[a.hit.notna(), "t"], b.loc[b.hit.notna(), "t"])
        out.append({
            "market": market, "phase": phase, "scheduled_clock_rows": len(a), "range_break_clock_rows": len(b),
            "distinct_physical_utc_timestamps": z.t.nunique(), "common_utc_timestamps": len(observed),
            "common_graded_utc_timestamps": len(known), "shared_ny_dates": len(np.intersect1d(a.date_id, b.date_id)),
        })
    return out


def run():
    verify("FIT_REGISTRATION.json")
    verify("FORECAST_LOCK.json")
    models = joblib.load(ROOT / "MODELS.joblib")
    sequence = c.load(ROOT / "SEQUENCES.json")["selected"]
    scores, all_pair, test_vectors, ranks, placebo, paths, age, ep, shared, audits = [], [], [], [], [], [], [], [], [], []
    for market in MARKETS:
        calls = pd.read_parquet(ROOT / call_file(market), use_threads=False)
        earlier = pd.read_parquet(ROOT / f"EARLIER_{market}.parquet", use_threads=False).query("part == 'gate'")
        tape = c.source.Tape(market)
        assert tape.receipt == c.load(ROOT / f"SOURCE_{market}.json")["safe_tape"]
        forward = forward_paths(tape, calls.loc[calls.part.eq("forward")])
        link = pd.concat((earlier, forward), ignore_index=True)
        label_cols = [*KEY, "hit", "outcome_state", "first_witness_offset", "preceding_exact_minutes"]
        f = calls.merge(link[label_cols], how="inner", on=KEY, validate="one_to_one")
        assert len(f) == len(calls) == len(link) and f.age.between(0, 63).all()
        audits.extend(assert_raw_trace(tape, f))
        del tape
        paths.append(forward)
        age.append(age_support(f))
        ep.append(episode_matrix(f, market))
        shared.extend(both_times(f))
        for (origin, part), group in f.groupby(["origin", "part"]):
            meta = {"market": market, "origin": origin, "phase": part}
            a, b, d, e, j = score_group(group, models[origin], sequence, meta)
            scores.extend(a)
            all_pair.extend(b)
            test_vectors.extend(d)
            placebo.extend(e)
            ranks.extend(j)
        print("scored", market, len(f), flush=True)
    bands = []
    for phase in ("gate", "forward"):
        rows, vectors = zip(*((a, b) for a, b in zip(all_pair, test_vectors, strict=True) if a["phase"] == phase), strict=True)
        bands.append(c.interval_table(rows, vectors, phase))
    panel = pd.concat(ep, ignore_index=True)
    status = panel.groupby(["market", "origin", "part", "origin_status"]).size().rename("market_sessions").reset_index()
    outputs = {
        "FORWARD_PATHS.parquet": pd.concat(paths, ignore_index=True),
        "SCORES.csv": pd.DataFrame(scores), "PAIRED_LOG_LOSS.csv": pd.concat(bands, ignore_index=True),
        "PLACEBO_SCORES.csv": pd.DataFrame(placebo), "RANKS.csv": pd.DataFrame(ranks),
        "AGE_SUPPORT.csv": pd.concat(age, ignore_index=True), "EPISODE_COVERAGE.parquet": panel,
        "ORIGIN_COVERAGE.csv": status, "CROSS_ORIGIN_TIME.csv": pd.DataFrame(shared),
    }
    for name, frame in outputs.items():
        table(name, frame)
    save("RAW_TRACES.json", {"checks": audits, "pure_forward_price_settlement_after_forecast_lock": True})
    seal("SCORE_LOCK.json", ("FORECAST_LOCK.json", *outputs, "RAW_TRACES.json"),
         uncertainty="shared simultaneous 28-calendar-day multiplier blocks", reserve_rows=0)


if __name__ == "__main__":
    run()
