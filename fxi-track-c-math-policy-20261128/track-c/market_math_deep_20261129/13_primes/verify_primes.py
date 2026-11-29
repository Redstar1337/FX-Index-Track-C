"""Validate the exact clocks, null sequence construction and persisted score arithmetic."""

from build_primes import CUT, FIT_CUT, KEY, MARKETS, ROOT, TICK, c, save, seal, verify
from fit_primes import AGES, BANDS, FIBONACCI, PRIMES, call_file, sequence_columns
from math import isqrt
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit


def independently_validate_sequences():
    specification = c.load(ROOT / "SEQUENCES.json")
    real = tuple(specification["prime"])
    assert real == tuple(i for i in range(2, 64) if len([d for d in range(2, isqrt(i) + 1) if i % d == 0]) == 0)
    assert tuple(specification["fibonacci"]) == FIBONACCI
    fake = [tuple(v["anchors"]) for v in specification["selected"].values()]
    assert len(fake) == 49 == len(set(fake)) and real not in fake
    for synthetic in fake:
        assert set(real) & set(FIBONACCI) == set(synthetic) & set(FIBONACCI)
        assert sorted(np.diff(real)) == sorted(np.diff(synthetic))
        for a, b in BANDS:
            p, q = [tuple(i for i in s if a <= i <= b) for s in (real, synthetic)]
            assert len(p) == len(q) and p[0] == q[0] and p[-1] == q[-1]
            assert sorted(np.diff(p)) == sorted(np.diff(q))
            for mod in (2, 3):
                assert sum(i % mod == 0 for i in p) == sum(i % mod == 0 for i in q)
    raw = sequence_columns(real)
    altered = np.array([sequence_columns(v) for v in fake])
    return {
        "null_sequences_rechecked": len(fake),
        "ages_where_any_placebo_feature_can_differ": AGES[np.any(raw != altered, axis=(0, 2))].tolist(),
        "ages_where_any_placebo_anchor_can_differ": AGES[np.any(raw[:, 0] != altered[:, :, 0], axis=0)].tolist(),
        "exact_prime_fibonacci_intersection": sorted(set(real) & set(FIBONACCI)),
        "max_earlier_absolute_exposure_difference": max(v["earlier_max_density_error"] for v in specification["selected"].values()),
    }


def independent_log(p, y):
    q = np.minimum(np.maximum(p, 1e-12), 1 - 1e-12)
    return -(y * np.log(q) + (1-y) * np.log(1-q))


def reconstruct(market, forward, phase, reference, test, reports, ranks, model):
    a = forward.dropna(subset=["hit"])
    y = a.hit.to_numpy()
    age = a.age.to_numpy(int)
    p = a[test + "_p"].to_numpy()
    q = a[reference + "_p"].to_numpy()
    z = a[reference + "_logit"].to_numpy()
    date = a.date_id.to_numpy()
    report = reports.loc[
        reports.market.eq(market) & reports.origin.eq(a.origin.iloc[0]) & reports.phase.eq(phase)
        & reports.test.eq(test) & reports.assignment.eq("resolved")
    ].iloc[0]
    nll_p = independent_log(p, y)
    nll_q = independent_log(q, y)
    true_score = pd.Series(nll_p, index=date).groupby(level=0).mean().mean()
    point = pd.Series(nll_q - nll_p, index=date).groupby(level=0).mean().mean()
    np.testing.assert_allclose(point, report.gain, atol=1e-13, rtol=1e-10)
    assert report.known_intervals == len(a)
    scores = []
    for v in model["placebos"].values():
        r = expit(z + v[reference]["age_offset"][age])
        score = pd.Series(independent_log(r, y), index=date).groupby(level=0).mean().mean()
        scores.append(score)
    rank = int((np.asarray(scores) < true_score - 1e-12).sum()) + 1
    row = ranks.loc[ranks.market.eq(market) & ranks.origin.eq(a.origin.iloc[0])
                    & ranks.phase.eq(phase) & ranks.reference.eq(reference)].iloc[0]
    assert rank == row.rank_out_of_50
    return len(a)


def run():
    for name in ("REGISTRATION.json", "FIT_REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json"):
        verify(name)
    sequence = independently_validate_sequences()
    levels = pd.read_csv(ROOT / "FIT_SUPPORT.csv")
    assert levels.last_maturity.lt(FIT_CUT).all()
    forward = pd.read_parquet(ROOT / "FORWARD_PATHS.parquet", use_threads=False)
    assert forward.part.eq("forward").all() and forward.u.lt(CUT).all() and not forward.duplicated(KEY).any()
    score = pd.read_csv(ROOT / "PAIRED_LOG_LOSS.csv")
    ranks = pd.read_csv(ROOT / "RANKS.csv")
    models = joblib.load(ROOT / "MODELS.joblib")
    distinct_dates = set()
    counters, clipped = 0, 0
    for market in MARKETS:
        receipt = verify(f"SOURCE_{market}.json")
        raw_fit = pd.read_csv(ROOT / f"SCALE_{market}.csv")
        assert raw_fit.mature.lt(FIT_CUT).all()
        np.testing.assert_allclose(np.quantile(raw_fit.max_move_bps, .6), receipt["threshold_market_bps"], rtol=1e-12)
        tape = receipt["safe_tape"]
        assert pd.Timestamp(tape["latest_decoded_normalized_minute"]) < pd.Timestamp("2022-01-01", tz="UTC")
        f = pd.read_parquet(ROOT / call_file(market), use_threads=False)
        assert f.age.between(0, 63).all()
        assert (f.u - f.t).eq(TICK).all() and (f.t - f.origin_minute).eq(TICK * f.age).all()
        assert (f.max_known_quote_minute < f.t).all() and (f.remaining_near > 0).all() and "hit" not in f
        distinct_dates |= set(f.loc[f.part.eq("forward"), "date_id"])
        known = pd.read_parquet(ROOT / f"EARLIER_{market}.parquet", use_threads=False).query("part == 'gate'")
        future = forward.loc[forward.market.eq(market)]
        targets = pd.concat((known, future), ignore_index=True)
        z = f.merge(targets[[*KEY, "hit", "outcome_state"]], on=KEY, validate="one_to_one")
        assert len(z) == len(f)
        for (d, k), r in z.groupby(["date_id", "origin"], sort=False):
            events = r.hit.eq(1) | r.hit.isna()
            assert events.sum() <= 1
            if events.any():
                assert r.loc[events, "age"].iloc[0] == r.age.max()
            assert r.age.min() == 0
        for (origin, phase), a in z.groupby(["origin", "part"], sort=True):
            for control, test in (("ordinary", "prime"), ("fib", "prime_given_fib")):
                clipped += reconstruct(market, a, phase, control, test, score, ranks, models[origin])
                counters += 1
    check = c.load(ROOT / "RAW_TRACES.json")
    assert len(check["checks"]) == 16
    save("VERIFICATION.json", {
        "source_raw_traces": len(check["checks"]), "forecast_score_and_all_placebo_rank_readbacks": counters,
        "score_row_readbacks_including_two_matched_controls": clipped, "separate_market_widths_verified": len(MARKETS),
        "unique_forward_NY_dates_across_origins_and_markets": len(distinct_dates), "reserved_rows": 0, **sequence,
    })


def delivery():
    verify("SCORE_LOCK.json")
    names = (
        "PROTOCOL.md", "PROTOCOL_INITIAL.md", "build_primes.py", "fit_primes.py", "score_primes.py", "verify_primes.py",
        "REGISTRATION.json", "FIT_REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json", "SEQUENCES.json",
        "FIT_SUPPORT.csv", "SCORES.csv", "PAIRED_LOG_LOSS.csv", "PLACEBO_SCORES.csv", "RANKS.csv",
        "AGE_SUPPORT.csv", "ORIGIN_COVERAGE.csv", "CROSS_ORIGIN_TIME.csv", "RAW_TRACES.json", "VERIFICATION.json", "REPORT.md",
    )
    seal("DELIVERY.json", names, experiment_id=13, fitted_matched_placebos=49, causal_origin_count=2, tested_markets=len(MARKETS),
         reserve_used=False)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "delivery":
        delivery()
    else:
        run()
