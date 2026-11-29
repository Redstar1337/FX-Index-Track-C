"""Seal the method and issue gates before reading archived break settlements."""

import sys
from pathlib import Path

import break_sources as s
import joblib
import numpy as np
import pandas as pd
import sklearn

YEARS = (2018, 2019, 2020, 2021)
FIRST_DAY = int(pd.Timestamp("2018-01-01", tz="UTC").timestamp() // 86400)
LAST_DAY = int(pd.Timestamp("2021-12-20", tz="UTC").timestamp() // 86400)
SELECT_FIRST = int(pd.Timestamp("2017-07-08", tz="UTC").timestamp() // 86400)
SELECT_LAST = int(pd.Timestamp("2017-12-16", tz="UTC").timestamp() // 86400)
BOOKS = ("cash", "full_break", "common_break", "score", "ordinary")
WATCH_KEY = ["pid", "date_id", "year", "decision", "open_minute", "close_minute", "side"]
SESSION_KEY = ["date_id", "year", "open_minute", "close_minute"]
METHOD = ("PROTOCOL.md", "break_sources.py", "break_decisions.py", "break_score.py")


def select(path, columns, filters=None):
    return pd.read_parquet(s.LANE / path, columns=columns, filters=filters, use_threads=False)


def rank_hash(minutes):
    v = np.asarray(minutes, dtype=np.uint64) + np.uint64(291129) + np.uint64(0x9e3779b97f4a7c15)
    v = (v ^ (v >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    v = (v ^ (v >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return v ^ (v >> np.uint64(31))


def register():
    for name in METHOD[1:]:
        compile((s.HERE / name).read_bytes(), name, "exec")
    if (s.HERE / "DECISION_LOCK.json").exists():
        s.verify_seal("DECISION_LOCK.json")
        s.verify_seal("METHOD_LOCK.json")
        return
    s.write_json("SOURCE_BINDINGS.json", s.source_bindings())
    s.seal("METHOD_LOCK.json", (*METHOD, "SOURCE_BINDINGS.json"),
           development_payoff_bodies_opened=0, raw_quote_bodies_opened=0,
           reserved_years_opened=0, primary_cost="original_r2_stress", score_threshold=s.THRESHOLD)


def terminal_helpers():
    sys.path.insert(0, str(s.LANE / s.TERMINAL_DIR))
    import freeze
    assert Path(freeze.__file__).resolve() == s.LANE / s.TERMINAL_DIR / "freeze.py"
    return freeze


def earlier_forecasts(terminal, simple, settings):
    sys.path.insert(0, str(s.LANE / s.STACK_DIR))
    raw = terminal.stage_prefix("select")
    assert sklearn.__version__ == settings["software"]["sklearn"]
    fitted = joblib.load(s.LANE / s.STACK)["stocked"]
    head = joblib.load(s.LANE / s.HEADS)["stocked"]["additive"][1]
    calls = terminal.score_known_prefix(raw, fitted, head, simple)
    frozen = settings["threshold_source"]
    assert len(raw) == frozen["scheduled"] and len(calls) == frozen["issued"]
    assert calls.date_id.nunique() == frozen["represented_sessions"]
    weights = terminal.session_weights(calls)
    cutoff = terminal.quantiles(calls.additive, weights, [.90])[0]
    fraction = float(np.average(calls.additive.ge(s.THRESHOLD), weights=weights))
    assert abs(cutoff - s.THRESHOLD) < 1e-14
    assert abs(fraction - frozen["actual_earlier_session_weighted_alert_fraction"]["additive"]) < 1e-14
    forecasts = raw[["date_id", "t", "volatility30", "feature_supported"]].merge(
        calls[["date_id", "t", "additive", "simple"]], on=["date_id", "t"], validate="one_to_one", how="left")
    return forecasts, {"all_earlier_scheduled_clocks": len(raw), "all_earlier_supported_clocks": len(calls),
                       "all_earlier_supported_sessions": int(calls.date_id.nunique()),
                       "earlier_reproduced_threshold": float(cutoff),
                       "earlier_equal_session_score_flag_fraction": fraction}


def development_forecasts(terminal, simple):
    cols = ["date_id", "t", "volatility30", "feature_supported", "last_source_start_minute"]
    raw = select(s.PREFIXES, cols, [("stage", "==", "forward"), ("frame", "==", 5)])
    assert raw.date_id.between(FIRST_DAY, LAST_DAY).all() and not raw.duplicated(["date_id", "t"]).any()
    assert raw.last_source_start_minute.eq(raw.t - 1).all()
    cols = ["date_id", "t", "feature_supported", "converged_additive_p0", "converged_additive_p2"]
    archived = select(s.FORECASTS, cols, [("market", "==", "USTech"), ("frame", "==", 5), ("scope", "==", "stocked")])
    assert archived.date_id.between(FIRST_DAY, LAST_DAY).all()
    archived["additive"] = archived.pop("converged_additive_p0") + archived.pop("converged_additive_p2")
    raw = raw.merge(archived, on=["date_id", "t", "feature_supported"], validate="one_to_one")
    assert len(raw) == len(archived)
    assert raw.additive.notna().eq(raw.feature_supported).all()
    raw["simple"] = np.asarray(simple["cell_rates"])[terminal.cells(raw, simple["volatility30_quartiles"])]
    return raw.drop(columns="last_source_start_minute")


def attach_clocks(watches, forecasts):
    exact = forecasts.rename(columns={"t": "decision"})
    frame = watches.merge(exact, on=["date_id", "decision"], how="left", validate="one_to_one")
    day = forecasts.groupby("date_id").t.agg(["min", "max"])
    frame["first_forecast"] = frame.date_id.map(day["min"])
    frame["last_forecast"] = frame.date_id.map(day["max"])
    frame["score_supported"] = frame.additive.between(0., 1.)
    frame["clock_status"] = np.select(
        [frame.score_supported, frame.feature_supported.notna(), frame.last_forecast.isna(),
         frame.decision.lt(frame.first_forecast), frame.decision.gt(frame.last_forecast)],
        ["issued", "unsupported", "no_forecast_session", "before_first", "after_last"], default="missing_clock")
    frame["elapsed_minute"] = frame.decision - frame.open_minute
    frame["third"] = frame.elapsed_minute // 130
    assert frame.third.between(0, 2).all() and frame.elapsed_minute.mod(5).eq(0).all()
    frame["tie_rank"] = rank_hash(frame.decision)
    assert frame.loc[frame.score_supported, "simple"].between(0, 1).all()
    return frame.sort_values(["decision", "pid"]).reset_index(drop=True)


def boundary(part):
    budget = int(part.additive.ge(s.THRESHOLD).sum())
    count = len(part)
    assert count > 0
    if budget == 0:
        detail = {"mode": "none"}
    elif budget == count:
        detail = {"mode": "all"}
    else:
        accepted = part.sort_values(["simple", "tie_rank", "pid"], ascending=False).iloc[budget - 1]
        detail = {"mode": "inclusive_tuple", "simple": float(accepted["simple"]),
                  "tie_rank": int(accepted["tie_rank"]), "pid": int(accepted["pid"])}
    return {"earlier_supported_watches": count, "earlier_score_flags": budget,
            "earlier_supported_sessions": int(part.date_id.nunique()), **detail}


def ordinary_mask(part, rule):
    if rule["mode"] in ("all", "none"):
        return np.full(len(part), rule["mode"] == "all", dtype=bool)
    strong = part.simple.gt(rule["simple"])
    tied = part.simple.eq(rule["simple"])
    tie_strong = part.tie_rank.gt(np.uint64(rule["tie_rank"]))
    tie_same = part.tie_rank.eq(np.uint64(rule["tie_rank"]))
    return strong | (tied & (tie_strong | (tie_same & part.pid.ge(rule["pid"]))))


def add_actions(frame, rules):
    frame["cash"] = False
    frame["full_break"] = True
    frame["common_break"] = frame.score_supported
    frame["score"] = frame.score_supported & frame.additive.ge(s.THRESHOLD)
    frame["ordinary"] = False
    for third in range(3):
        ix = frame.index[frame.third.eq(third) & frame.score_supported]
        frame.loc[ix, "ordinary"] = ordinary_mask(frame.loc[ix], rules[str(third)])
    return frame


def supported_counts(frame):
    return {
        "watch_records": len(frame),
        "exact_decision_stamp": int(frame.feature_supported.notna().sum()),
        "with_issued_score": int(frame.score_supported.sum()),
        "exact_stamp_without_supported_score": int(frame.clock_status.eq("unsupported").sum()),
        "before_first_forecast": int(frame.clock_status.eq("before_first").sum()),
        "after_last_forecast": int(frame.clock_status.eq("after_last").sum()),
    }


def cover_by_third(stage, frame):
    rows = []
    if stage == "earlier":
        parts = [("all", frame)]
    else:
        parts = [("all", frame), *frame.groupby("year", sort=True)]
    for period, part in parts:
        for third, same in [("all", part), *part.groupby("third", sort=True)]:
            common = int(same.common_break.sum())
            score, ordinary = int(same.score.sum()), int(same.ordinary.sum())
            rows.append({"stage": stage, "period": period, "cash_session_third": third,
                         **supported_counts(same), "sessions_with_watches": int(same.date_id.nunique()),
                         "score_flags": score, "ordinary_flags": ordinary,
                         "score_flag_fraction_of_common": score / common if common else None,
                         "ordinary_flag_fraction_of_common": ordinary / common if common else None})
    return rows


def issue():
    method = s.verify_seal("METHOD_LOCK.json")
    bindings = s.read_json(s.HERE / "SOURCE_BINDINGS.json")
    for name, expected in bindings["inputs"].items():
        s.require_hash(s.LANE / name, expected)
    settings = s.read_json(s.LANE / s.SETTINGS)
    simple = settings["simple_reference"]
    terminal = terminal_helpers()
    early, verification = earlier_forecasts(terminal, simple, settings)
    dev = development_forecasts(terminal, simple)
    all_parents = select(s.PARENTS, WATCH_KEY, [("year", ">=", 2017), ("year", "<=", 2021)])
    calls = select(s.CALLS, WATCH_KEY, [("year", ">=", 2018), ("year", "<=", 2021)])
    earlier = all_parents.loc[all_parents.date_id.between(SELECT_FIRST, SELECT_LAST)]
    later = all_parents.loc[all_parents.date_id.between(FIRST_DAY, LAST_DAY)]
    for part in (earlier, later):
        assert not part.pid.duplicated().any() and not part.decision.duplicated().any()
    pd.testing.assert_frame_equal(later.sort_values("pid").reset_index(drop=True),
                                  calls.sort_values("pid").reset_index(drop=True), check_dtype=False)
    days = select(s.SESSIONS, [*SESSION_KEY, "admitted"],
                  [("year", ">=", 2018), ("year", "<=", 2021), ("admitted", "==", True)])
    assert days.admitted.all() and days.date_id.is_unique and days.date_id.between(FIRST_DAY, LAST_DAY).all()
    assert len(days) == 975 and len(later.merge(days, on=SESSION_KEY, validate="many_to_one")) == len(later)
    before = attach_clocks(earlier, early)
    after = attach_clocks(later, dev)
    split = s.read_json(s.LANE / s.SUPPORT)
    assert supported_counts(after) == split["all"]
    assert {str(y): supported_counts(after.loc[after.year.eq(y)]) for y in YEARS} == split["by_year"]
    assert after.clock_status.isin(["issued", "after_last"]).all()
    matched = before.loc[before.score_supported]
    pool = boundary(matched)
    rules = {}
    for third in range(3):
        part = matched.loc[matched.third.eq(third)]
        rules[str(third)] = {"source": "same_third", **boundary(part)} if len(part) else {
            "source": "pooled_fallback", "earlier_watches_in_third": 0, **pool}
    before = add_actions(before, rules)
    after = add_actions(after, rules)
    pd.testing.assert_series_equal(before.groupby("third").score.sum(), before.groupby("third").ordinary.sum(),
                                   check_names=False)
    assert (after.score.le(after.common_break) & after.ordinary.le(after.common_break)).all()
    s.write_json("EARLIER_CALIBRATION.json", {**verification, "rules": rules, "pooled_rule": pool,
                 "volatility30_quartiles": simple["volatility30_quartiles"],
                 "simple_reference_probability_by_cell": simple["cell_rates"],
                 "selection_calendar": ["2017-07-08", "2017-12-16"], "score_cutoff": s.THRESHOLD,
                 "same_exact_clock_only": True, "refitted_models": 0})
    s.write_csv("COVERAGE.csv", pd.DataFrame(cover_by_third("earlier", before) + cover_by_third("development", after)))
    s.write_parquet("EARLIER_WATCH_GATES.parquet", before)
    s.write_parquet("DEVELOPMENT_WATCH_GATES.parquet", after)
    s.write_parquet("SESSIONS.parquet", days[SESSION_KEY].sort_values("date_id").reset_index(drop=True))
    files = ("METHOD_LOCK.json", "EARLIER_CALIBRATION.json", "COVERAGE.csv",
             "EARLIER_WATCH_GATES.parquet", "DEVELOPMENT_WATCH_GATES.parquet", "SESSIONS.parquet")
    s.seal("DECISION_LOCK.json", files, earlier_supported_watches=len(matched), scheduled_sessions=len(days),
           **supported_counts(after), development_score_flags=int(after.score.sum()),
           development_ordinary_flags=int(after.ordinary.sum()),
           risk_set="original fixed-break parents", parent_method_created=method["created_utc"],
           development_payoff_bodies_opened=0, raw_quote_bodies_opened=0, reserved_years_opened=0)
    print(f"Sealed {len(after)} development watches on {len(days)} sessions and {len(matched)} supported earlier watches.")


if __name__ == "__main__":
    {"register": register, "issue": issue}[sys.argv[1]]()
