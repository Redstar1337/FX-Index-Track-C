"""Rebuild paid quote arithmetic, chronological fits and frozen decisions."""

from build_combinations import (
    CALIBRATION_CUT, COMPONENTS, FIT_CUT, FRAMES, KEY, MARKETS, MIN, ROOT, SELECTION_START, STOP, c, seal, verify, save,
)
from fit_combinations import (
    FAMILIES, SCOPES, STACKS, STACK_C, call_file, component_calls, normalized, raw_stack, stack_variants, weights,
)
from decimal import Decimal
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax

D = Decimal


def read(name):
    return pd.read_parquet(ROOT / name, use_threads=False)


def opens_direct(tape, minute):
    v = tape.index.to_numpy()
    i = np.searchsorted(v, minute * MIN)
    assert v[i] == minute * MIN and tape.valid[i]
    return tuple(D(str(tape.x[side + "_open"][i])) for side in ("bid", "ask"))


def paid_path(tape, fallback, call):
    t, entry, exit_ = (int(call[key]) for key in ("t", "fill", "exit"))
    eb, ea = opens_direct(tape, entry)
    xb, xa = opens_direct(tape, exit_)
    assert entry == t + 1 and exit_ == t + 31
    if tape.market in c.source.FX:
        long = (xb - ea - (xb + ea) * D(".00005")) * D(10000) / ea
        short = (eb - xa - (eb + xa) * D(".00005")) * D(10000) / eb
        tick = D(".00001")
        s_long = ((xb - tick) - (ea + tick) - (xb + ea) * D(".00005")) * D(10000) / (ea + tick)
        s_short = ((eb - tick) - (xa + tick) - (eb + xa) * D(".00005")) * D(10000) / (eb - tick)
    else:
        mult = D(2 if tape.market == "USTech" else 5)
        enter, out = (eb + ea) / 2, (xb + xa) / 2
        long = (mult * (out - enter - D(".750")) - D("1.22")) * D(10000) / (mult * (enter + D(".375")))
        short = (mult * (enter - out - D(".750")) - D("1.22")) * D(10000) / (mult * (enter - D(".375")))
        s_long = (mult * (out - enter - 1) - D("1.22")) * D(10000) / (mult * (enter + D(".5")))
        s_short = (mult * (enter - out - 1) - D("1.22")) * D(10000) / (mult * (enter - D(".5")))
    gross = float(1e4 * np.log(float((xb + xa) / (eb + ea))))
    expected = 0 if gross <= -10 else 2 if gross >= 10 else 1
    assert int(fallback["label"]) == expected
    np.testing.assert_allclose(
        [float(long), float(short), float(s_long), float(s_short), gross],
        fallback[["long", "short", "stress_long", "stress_short", "gross_bps"]].to_numpy(float),
        atol=2e-11, rtol=0,
    )
    return {
        "market": tape.market, "t": t, "fill": entry, "exit": exit_, "frame": int(call["frame"]), "date": call["date"],
        "entry_bid": str(eb), "entry_ask": str(ea), "mark_bid": str(xb), "mark_ask": str(xa), "label": expected,
        "long_net_bps": float(long), "short_net_bps": float(short),
        "long_stressed_bps": float(s_long), "short_stressed_bps": float(s_short),
    }


def verify_ready_rows(prefix, calls, labels, model, tape, traces):
    f = calls.loc[calls.stage.eq("forward") & calls.feature_supported].merge(
        labels[[*KEY, "label"]], on=KEY, validate="many_to_one")
    f = f.loc[f.label.notna()]
    for frame, a in f.groupby("frame"):
        samples = a.sort_values("t").head(3)
        models = model["first_stage"]
        for _, row in samples.iterrows():
            r = row.t
            d = prefix.loc[prefix.t.eq(r) & prefix.frame.eq(frame)]
            p = component_calls(d, models)
            X = stack_variants(d, p, model["meta"]["spec"])["full"]
            prob = model["meta"]["p"]["full"].predict_proba(X)
            after_temp = softmax(np.log(prob) / model["temperature"]["full"], axis=1)
            val = model["meta"]["pay"]["full"].predict(X)
            np.testing.assert_allclose(after_temp[0], row[["full_p0", "full_p1", "full_p2"]].to_numpy(float), atol=3e-13, rtol=0)
            np.testing.assert_allclose(val[0], row[["full_long", "full_short"]].to_numpy(float), atol=3e-11, rtol=0)
            target = labels.loc[labels.t.eq(r)].iloc[0]
            data = paid_path(tape, target, row)
            traces.append({**data, "scope": row.scope, "probabilities": after_temp[0].tolist(),
                           "expected_net_bp": val[0].tolist(), "phase": "forward"})


def oof_and_gradients(scored, models):
    audit = []
    oof_verified = 0
    inputs = tuple(dict.fromkeys([*KEY, "frame", "date_id", "year", *(x for a in COMPONENTS.values() for x in a)]))
    store = [
        pd.read_parquet(ROOT / f"PREFIX_{m}.parquet", columns=list(inputs), use_threads=False) for m in MARKETS
    ]
    prefixes = pd.concat(store, ignore_index=True)
    del store
    for scope in SCOPES:
        raw = read(f"OOF_{scope}.parquet")
        assert not raw.duplicated(KEY).any() and raw.latest_component_fit_maturity.lt(raw.t).all() and raw.mature.lt(FIT_CUT).all()
        assert set(raw.oof_year) == {2014, 2015, 2016}
        if scope == "held":
            assert raw.market.ne("USA500").all() and raw.frame.eq(5).all()
        match = raw.merge(prefixes, on=[*KEY, "frame"], validate="one_to_one")
        a = {k: match[[f"oof_{k}_{i}" for i in range(3)]].to_numpy() for k in FAMILIES}
        for year, d in match.groupby("oof_year"):
            head = d.head(12)
            counter = component_calls(head, models[scope]["oof_first_stage"][year])
            for name, pred in counter.items():
                cols = [f"oof_{name}_{j}" for j in range(3)]
                np.testing.assert_allclose(pred, head[cols].to_numpy(float), atol=1e-13, rtol=0)
                oof_verified += len(head)
        inputs = stack_variants(match, a, models[scope]["meta"]["spec"])
        y = np.eye(3)[match.label.to_numpy(int)]
        w = weights(match)
        for arm, x in inputs.items():
            mod = models[scope]["meta"]["p"][arm]
            p = mod.predict_proba(x)
            residual = (p-y) * w[:, None]
            grad = (residual.T @ x + mod.coef_ / STACK_C) / w.sum()
            intercept = residual.mean(axis=0)
            audit.append({
                "scope": scope, "arm": arm, "solver": mod.solver, "iterations": int(mod.n_iter_[0]),
                "iteration_limit": mod.max_iter, "maximum_coefficient_gradient": float(np.abs(grad).max()),
                "maximum_intercept_gradient": float(np.abs(intercept).max()), "features": x.shape[1],
            })
    return audit, oof_verified


def decisions_independent(trades, book_days, labels, calls):
    # Check all chronology and ledger flows independently of the production scheduler.
    assert (trades.fill - trades.t).eq(1).all() and (trades.exit - trades.fill).eq(30).all()
    g_cols = ["scope", "market", "frame", "stage", "date_id", "arm"]
    s = trades.sort_values([*g_cols, "t"])
    last_exit = s.groupby(g_cols, sort=False).exit.shift()
    assert (last_exit.isna() | s.t.gt(last_exit)).all()
    tombstone = s.groupby(g_cols, sort=False).state.transform(
        lambda x: x.eq("unresolved_mark").cumsum().shift(fill_value=0))
    assert tombstone.eq(0).all()
    grade = s.groupby(g_cols, sort=False).agg(
        net=("normal_bps", "sum"), stress=("stress_bps", "sum"), attempts=("state", "size")
    ).reset_index()
    verify_days = book_days.merge(grade, how="left", on=g_cols, validate="one_to_one").fillna({"net": 0, "stress": 0, "attempts_y": 0})
    np.testing.assert_allclose(verify_days.known_normal, verify_days.net, atol=1e-10, rtol=0)
    np.testing.assert_allclose(verify_days.known_stress, verify_days.stress, atol=1e-10, rtol=0)
    assert verify_days.attempts_x.eq(verify_days.attempts_y).all()
    attempts = 0
    for (market, scope), f in calls.items():
        a = s.loc[s.market.eq(market) & s.scope.eq(scope) & s.stage.eq("forward")]
        if not len(a):
            continue
        z = labels[market]
        b = a.merge(f, on=["market", "scope", "frame", "t"], validate="many_to_one")
        for arm, w in b.groupby("arm"):
            ahead = w[[f"{arm}_long", f"{arm}_short"]].to_numpy(float)
            pred = np.sign(ahead[:, 0] - ahead[:, 1])
            assert np.array_equal(pred, w.side.to_numpy()) and (ahead.max(axis=1) > 0).all()
        joined = a.merge(z[["market", "t", "long", "short", "stress_long", "stress_short", "entry_observed", "exit_observed"]],
                         on=KEY, validate="many_to_one")
        known = joined.state.eq("priced")
        np.testing.assert_allclose(joined.normal_bps, np.where(joined.side.eq(1), joined.long, joined.short),
                                   atol=1e-12, rtol=0, equal_nan=True)
        np.testing.assert_allclose(joined.stress_bps, np.where(joined.side.eq(1), joined.stress_long, joined.stress_short),
                                   atol=1e-12, rtol=0, equal_nan=True)
        assert (known == (joined.entry_observed & joined.exit_observed)).all()
        attempts += len(joined)
    return len(verify_days), attempts


def proper_readback(s, calls, labels):
    rows = 0
    for (market, scope), f in calls.items():
        same = f.loc[f.stage.eq("forward") & f.feature_supported].merge(labels[market][[*KEY, "label"]],
                                                                           on=KEY, validate="many_to_one")
        for frame, g in same.loc[same.label.notna()].groupby("frame"):
            target = np.eye(3)[g.label.to_numpy(int)]
            losses = []
            for name in ("full", "additive"):
                q = g[[f"{name}_p{k}" for k in range(3)]].to_numpy()
                loss = ((q-target)**2).sum(axis=1)
                losses.append(loss)
                known = s.loc[s.scope.eq(scope) & s.market.eq(market) & s.frame.eq(frame) & s.stage.eq("forward")
                              & s.population.eq("all") & s.year.eq("period") & s.arm.eq(name)].iloc[0]
                np.testing.assert_allclose(pd.Series(loss, index=g.date_id).groupby(level=0).mean().mean(), known.brier,
                                           atol=1e-12, rtol=0)
                assert known.resolved == len(g)
                rows += 1
    return rows


def run():
    for name in ("REGISTRATION.json", "FIT_REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json"):
        verify(name)
    rehearsal = c.load(ROOT / "REHEARSAL.json")
    for scope, row in rehearsal.items():
        assert row["calibration_last_maturity"] < CALIBRATION_CUT < SELECTION_START <= row["selection_first_t"]
        if scope == "held":
            assert "USA500" not in row["calibration_market_roster"] and "USA500" not in row["selection_market_roster"]
            assert row["calibration_frames"] == row["selection_frames"] == [5]
        assert row["model_footprint"]["full"] == row["model_footprint"]["nonlinear"]
        assert row["model_footprint"]["full"]["probability_features"] == row["model_footprint"]["additive"]["probability_features"] + 2
    bound = pd.read_csv(ROOT / "FIRST_STAGE_CUTOFFS.csv")
    assert bound.max_fit_maturity.lt(bound.exclusive_training_cutoff).all() and bound.train_unique_market_t.all()
    models = joblib.load(ROOT / "MODELS.joblib")
    solver, checked_oof = oof_and_gradients(bound, models)
    labels, calls, traces = {}, {}, []
    for market in MARKETS:
        source = verify(f"SOURCE_{market}.json")
        assert pd.Timestamp(source["safe_tape"]["latest_decoded_normalized_minute"]) < pd.Timestamp("2022-01-01", tz="UTC")
        actual = c.source.Tape(market)
        y = read(f"FORWARD_{market}.parquet")
        assert not y.duplicated(KEY).any() and y.mature.lt(STOP).all()
        labels[market] = y
        p = read(f"PREFIX_{market}.parquet")
        for k in SCOPES:
            f = read(call_file(market, k))
            assert not f.duplicated([*KEY, "frame"]).any() and "label" not in f and f.last_source_start_minute.lt(f.t).all()
            calls[(market, k)] = f.loc[f.stage.eq("forward")].copy()
            verify_ready_rows(p, f, y, models[k], actual, traces)
    daily, tries = decisions_independent(read("BOOK_TRADES.parquet"), read("BOOK_DAYS.parquet"), labels, calls)
    scores = pd.read_csv(ROOT / "FORECAST_SCORES.csv", dtype={"year": str})
    p = proper_readback(scores, calls, labels)
    save("VERIFICATION.json", {
        "verified_early_predictions_from_saved_OOF_models": checked_oof,
        "reconstructed_quote_and_full_stack_tracers": len(traces), "verified_book_session_arm_rows": daily,
        "forward_book_attempts_independently_reconciled": tries, "probability_score_readbacks": p,
        "stationarity_audit_of_frozen_meta_logistics": solver,
        "development_estimates_or_execution_state_in_fit_heads": False, "reserve_rows": 0, "traces": traces,
    })


def delivery():
    verify("SCORE_LOCK.json")
    verify("SOLVER_SENSITIVITY.json")
    seal("DELIVERY.json", (
        "PROTOCOL.md", "REGISTRATION.json", "build_combinations.py", "fit_combinations.py", "score_combinations.py",
        "verify_combinations.py", "FIT_REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json", "FIRST_STAGE_CUTOFFS.csv",
        "REHEARSAL.json", "FORECAST_SCORES.csv", "PAIRED_BRIER.csv", "COMMON_TIMESTAMP.csv", "TRANSFER.csv", "COVERAGE.csv",
        "BOOK_LEVELS.csv", "PAIRED_ECONOMICS.csv", "PAIRED_CANDIDATES.csv", "VERIFICATION.json", "REPORT.md",
        "audit_optimizer.py", "SOLVER_SENSITIVITY.csv", "SOLVER_SENSITIVITY.json",
    ), experiment_id=17, earlier_components_out_of_fold=True, reserve_used=False)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "delivery":
        delivery()
    else:
        run()
