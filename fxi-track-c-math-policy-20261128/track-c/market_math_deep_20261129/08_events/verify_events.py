"""Independently read raw quotes, selected clocks and paired scores."""

from build_events import (
    CUT_DATA, CUT_FIT, FED, FED_PIN, GEOMETRIES, KEY, MARKETS, MOMENTUM, ROOT, archive, c, seal, verify, write_json,
)
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit


def locate(tape, start_minute, end_minute, kind):
    requested = np.arange(start_minute, end_minute, dtype=np.int64) * 60_000
    src_clock = tape.index.to_numpy()
    expected = np.searchsorted(src_clock, requested)
    assert (expected < len(src_clock)).all() and np.array_equal(src_clock[expected], requested)
    assert tape.valid[expected].all()
    q = np.stack([tape.x[f"{side}_{kind}"][expected] for side in ("bid", "ask")], axis=1)
    assert (q[:, 0] <= q[:, 1]).all()
    return q


def iso_minutes(value):
    return pd.Timestamp(int(value) * 60, unit="s", tz="UTC").isoformat()


def log_call(x, model):
    # Independently rebuild a single linear logit from the frozen scales and coefficients.
    price_sides = {"return1", "return3", "return5", "return15", "return30", "after_release", "gap_signed", "body_from_start"}
    scale_dims = {"volatility", "past_range", "distance_up", "distance_down", "spread", "gap_abs", "time_after_open"}
    spec = model["spec"]
    raw, observed = [], []
    for i, key in enumerate(spec["features"]):
        val = x[key]
        learned = 0.
        if np.isfinite(val):
            if key in price_sides:
                val = np.sign(val) * np.log1p(abs(val))
            if key in scale_dims:
                val = np.log1p(max(0, val))
            learned = np.clip((val - spec["mean"][i]) / spec["sd"][i], -5, 5)
        raw.append(learned)
        if key != "scheduled" and not key.startswith("known_"):
            observed.append(float(np.isfinite(val)))
    market = [float(x["market"] == m) for m in MARKETS[1:]]
    coef = model["fit"].coef_[0]
    ix = np.array(raw + observed + market)
    assert len(ix) == len(coef)
    return float(expit(float(np.dot(ix, coef) + model["fit"].intercept_[0])))


def trace(tape, market, calls, observed, models):
    picks = calls.loc[calls.market.eq(market) & calls.scheduled.eq(1) & calls.part.isin(("gate", "forward"))]
    paths = observed.loc[observed.market.eq(market)].set_index(["date", "geometry"])
    proof = []
    for geometry, episode in (("pre_05", "gate"), ("pre_20", "forward"), ("post_20", "forward"), ("opening_20", "forward")):
        eligible = picks.loc[picks.geometry.eq(geometry) & picks.part.eq(episode) & picks.feature_support]
        if geometry == "opening_20":
            eligible = eligible.loc[eligible.gap_source.eq("observed")]
        matched = [idx for idx, row in eligible.iterrows() if (row.date, geometry) in paths.index
                   and paths.loc[(row.date, geometry), "target_state"] == "resolved"]
        if not matched:
            proof.append({"market": market, "geometry": geometry, "phase": episode, "status": "no exact eligible trace"})
            continue
        row = eligible.loc[matched[0]]
        outcome = paths.loc[(row.date, geometry)]
        before = int(row.forecast_minute)
        end = int(row.label_maturity)
        path = locate(tape, before - 1, end, "close").mean(axis=1)
        gap_check = None
        if row.gap_source == "observed":
            prev = int(row.previous_session_close_minute)
            opened = int(row.opening_quote_minute)
            before_open = locate(tape, prev - 1, prev, "close").mean()
            opened_at = locate(tape, opened, opened + 1, "open").mean()
            gap_check = 1e4 * (np.log(opened_at) - np.log(before_open))
            np.testing.assert_allclose(gap_check, row.gap_signed, atol=1e-10, rtol=0)
            assert prev <= opened < before
        moves = 1e4 * np.log(path / path[0])
        magnitude = 1e4 * np.log(path.max() / path.min())
        terminal = float(moves[-1])
        np.testing.assert_allclose((path[0], terminal, magnitude), (row.anchor_mid, outcome.terminal_bps, outcome.range_bps),
                                   atol=1e-10, rtol=0)
        assert int(row.max_feature_minute) == before - 1
        if geometry.startswith("pre"):
            assert np.isnan(row.after_release) and before == row.day_statement_minute
        if geometry.startswith("post"):
            source = locate(tape, int(row.day_statement_minute) - 1, before, "close").mean(axis=1)
            early_move = 1e4 * np.log(source[-1] / source[0])
            np.testing.assert_allclose(early_move, row.after_release, atol=1e-10, rtol=0)
        if row.project_clock_match and geometry != "opening_20":
            ts, values, names, _, _ = archive.tape(market, 5)
            ix = np.searchsorted(ts, before)
            assert ts[ix] == before
            np.testing.assert_allclose(values[ix, 0, [names.index(k) for k in MOMENTUM]], row[list(MOMENTUM)].to_numpy(float),
                                       rtol=0, atol=0, equal_nan=True)
        arm = "gap" if geometry == "opening_20" else "calendar"
        p = log_call(row, models[(geometry, "expansion", arm)])
        np.testing.assert_allclose(p, row[f"expansion__{arm}__1"], atol=1e-12, rtol=0)
        proof.append({
            "market": market, "geometry": geometry, "date": row.date, "phase": episode, "first_observation": iso_minutes(before),
            "latest_completed_source_minute": iso_minutes(row.max_feature_minute), "scheduled_time": iso_minutes(row.day_statement_minute),
            "calendar_available": iso_minutes(row.event_asof_minute), "label_maturity": iso_minutes(end),
            "anchor_midpoint": float(path[0]), "end_midpoint": float(path[-1]), "range_bps": magnitude, "terminal_bps": terminal,
            "project_momentum_clock": bool(row.project_clock_match), "opening_gap_bps": gap_check,
            "sealed_probability": p, "exact_path_minutes": len(path),
        })
    return proof


def score_rebuild(outcome, main):
    done = 0
    for (market, geometry, phase), f in outcome.query("roster == 'calendar'").groupby(["market", "geometry", "phase"], sort=True):
        if geometry not in ("pre_05", "pre_20", "post_05", "post_20"):
            continue
        valid = f.dropna(subset=["expansion", "expansion__price__1", "expansion__calendar__1"]).copy()
        valid["diff"] = ((valid.expansion - valid.expansion__price__1) ** 2 -
                         (valid.expansion - valid.expansion__calendar__1) ** 2)
        shared = valid.pivot(index="event_date", columns="date_type", values="diff").dropna()
        old = main.loc[main.market.eq(market) & main.geometry.eq(geometry) & main.phase.eq(phase)]
        assert len(old) == 1 and int(old.paired_graded_days.iloc[0]) == len(shared)
        np.testing.assert_allclose(shared.mean(axis=1).mean(), old.point.iloc[0], rtol=1e-12, atol=1e-13)
        done += 1
    return done


def run():
    for file in ("REGISTRATION.json", "PREFIX_LOCK.json", "FORECAST_LOCK.json", "SCORE_LOCK.json"):
        verify(file)
    assert c.digest(FED / "DELIVERY.json") == FED_PIN
    maps = pd.read_csv(ROOT / "CALENDAR_MATCHES.csv")
    assert maps.event_date.is_unique and maps.control_date.is_unique and maps.phase.value_counts().to_dict() == {"prior": 39, "forward": 31}
    balanced = pd.read_csv(ROOT / "BALANCED_MATCHES.csv")
    assert balanced.control_date.dropna().is_unique
    assert balanced.control_date.loc[balanced.status.eq("matched")].notna().all()
    calls = pd.read_parquet(ROOT / "CALLS.parquet", use_threads=False)
    early = pd.read_parquet(ROOT / "EARLY_PATHS.parquet", use_threads=False)
    forward = pd.read_parquet(ROOT / "FORWARD_PATHS.parquet", use_threads=False)
    assert not calls.duplicated(KEY).any() and not forward.duplicated(KEY).any() and not early.duplicated(KEY).any()
    sources = c.load(ROOT / "DATA_SOURCES.json")["market_proof"]
    q = pd.read_csv(ROOT / "THRESHOLDS.csv")
    fits = pd.read_csv(ROOT / "FIT_SUPPORT.csv")
    assert q.fit_last_target.lt(CUT_FIT).all() and fits.fit_last_maturity.dropna().lt(CUT_FIT).all()
    assert forward.label_maturity.lt(CUT_DATA).all()
    assert set(forward.part) == {"forward"} and not calls[KEY].loc[calls.part.eq("forward")].merge(early[KEY], on=KEY).shape[0]
    model = joblib.load(ROOT / "MODELS.joblib")
    checks = []
    for market in MARKETS:
        assert pd.Timestamp(sources[market]["paired_source"]["latest_decoded_normalized_minute"]) < pd.Timestamp("2022-01-01", tz="UTC")
        for geo in GEOMETRIES:
            o = early.loc[early.part.eq("fit") & early.target_state.eq("resolved") & early.scheduled.eq(0) &
                          early.market.eq(market) & early.geometry.eq(geo)]
            mark = q.loc[q.market.eq(market) & q.geometry.eq(geo)].iloc[0]
            np.testing.assert_allclose([np.quantile(o.range_bps, .8), np.quantile(o.terminal_bps.abs(), .9)],
                                       [mark.expansion_cutoff_bps, mark.tail_cutoff_bps], atol=1e-11)
        tape = c.source.Tape(market)
        paths = pd.concat((early.loc[early.part.eq("gate")], forward))
        checks.extend(trace(tape, market, calls, paths, model))
    left = pd.read_parquet(ROOT / "DATED_ASSESSMENT.parquet", use_threads=False)
    compare = pd.read_csv(ROOT / "COMPARISONS.csv").query("family == 'primary_calendar' and assignment == 'resolved'")
    n = score_rebuild(left, compare)
    write_json("VERIFICATION.json", {
        "distinct_event_control_dates_verified": 140, "prior_events": 39, "forward_events": 31,
        "separately_rebuilt_market_clock_thresholds": len(q), "score_readbacks": n,
        "separately_verified_raw_traces": sum("anchor_midpoint" in x for x in checks), "trace_attempts": len(checks),
        "forecast_seal_verified_before_forward_join": True, "reserve_rows_used": 0, "traces": checks,
    })


def delivery():
    verify("REGISTRATION.json")
    verify("SCORE_LOCK.json")
    assert Path(ROOT / "REPORT.md").exists() and Path(ROOT / "VERIFICATION.json").exists()
    names = ("PROTOCOL.md", "build_events.py", "model_events.py", "score_events.py", "verify_events.py", "REGISTRATION.json",
             "PREFIX_LOCK.json", "FORECAST_LOCK.json", "SCORE_LOCK.json", "BALANCED_MATCHES.csv", "CALENDAR_MATCHES.csv",
             "THRESHOLDS.csv", "SCORES.csv", "COMPARISONS.csv", "COVERAGE.csv", "PRIOR_POWER.csv", "OBSERVED_RESPONSE.csv",
             "FIT_SUPPORT.csv", "DATA_SOURCES.json", "SELECTION.json", "VERIFICATION.json", "REPORT.md")
    seal("DELIVERY.json", names, experiment_id=8, study_scope="scheduled FOMC expansion and source session openings",
         physical_events={"earlier": 39, "forward": 31}, reserve_used=False)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "delivery":
        delivery()
    else:
        run()
