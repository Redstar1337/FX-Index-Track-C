"""Evaluate the original FOMC flag on the wider admitted calendar."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "08_events"
sys.path.insert(0, str(BASE))

import build_events as b
import model_events as m
import joblib
import numpy as np
import pandas as pd

c = b.c
BRIEF = "157efe83867aef9f89d5c0a10092efae6a1ac6f4832d1e97dde3420dbb516979"
BASE_PIN = "4ac0a1d7edc09d311b82a446f33267b822fac758cc2f8efd89ff5da8b4b444d6"
AUDIT = c.EV / "fxi-entry-clock-and-proxy-validation-20261127/track-b/supplement/event-asof"
AUDIT_PIN = "43ba4adfb9f1adb2eae7fc06b3618686292de561a684429be86a583bee25c634"
GEOMETRY = "pre_05"
REGULARIZATION = 0.2
ARMS = ("matched_price", "matched_calendar", "natural_price", "natural_calendar", "state_rate", "calendar_blind_rate")
CONTRASTS = (
    ("matched_calendar", "matched_price"), ("natural_calendar", "natural_price"),
    ("natural_calendar", "state_rate"), ("state_rate", "calendar_blind_rate"),
    ("natural_price", "matched_price"), ("natural_calendar", "matched_calendar"),
    ("natural_price", "calendar_blind_rate"),
)


def save(name, data):
    c.save(ROOT / name, data)


def table(name, frame):
    if name.endswith(".csv"):
        c.save_csv(ROOT / name, frame)
    else:
        c.save_frame(ROOT / name, frame)


def verify(name):
    receipt = c.load(ROOT / name)
    for file, pin in receipt["files"].items():
        assert c.digest(ROOT / file) == pin, file
    return receipt


def seal(name, files, **extras):
    obj = {"files": {f: c.digest(ROOT / f) for f in files}, **extras}
    if (ROOT / name).exists():
        stored = verify(name)
        stored.pop("utc")
        assert obj == stored
    else:
        save(name, {**obj, "utc": c.utc()})


def bind_original():
    assert c.digest(BASE / "DELIVERY.json") == BASE_PIN
    doc = c.load(BASE / "DELIVERY.json")
    for key in ("build_events.py", "model_events.py", "PREFIX_LOCK.json", "FORECAST_LOCK.json", "DATA_SOURCES.json", "THRESHOLDS.csv"):
        assert c.digest(BASE / key) == doc["files"][key]
    source = b.verify("PREFIX_LOCK.json")
    models = b.verify("FORECAST_LOCK.json")
    assert c.load(BASE / "SELECTION.json")["chosen_C"] == REGULARIZATION
    assert c.digest(AUDIT / "DELIVERY.json") == AUDIT_PIN
    audit_file = AUDIT / "OTHER_FAMILIES_AUDIT.json"
    audit = c.load(AUDIT / "DELIVERY.json")["artifact_sha256"][audit_file.name]
    assert c.digest(audit_file) == audit
    return {**{k: source["files"][k] for k in ("PREFIX.parquet", "EARLY_PATHS.parquet")},
            **{k: models["files"][k] for k in ("MODELS.joblib", "CALLS.parquet", "THRESHOLDS.csv")}}


def register():
    assert c.digest(ROOT / "BRIEF.md") == BRIEF
    pins = bind_original()
    seal("REGISTRATION.json", ("BRIEF.md", "review_events.py"),
         base_experiment_sha256=BASE_PIN, upstream_calendar_sha256=b.FED_PIN, upstream_notice_audit_sha256=AUDIT_PIN,
         original_input_files=pins, earlier_regularization=REGULARIZATION, new_forward_outcomes_joined=0)


def source_frame():
    p = pd.read_parquet(BASE / "PREFIX.parquet", filters=[("geometry", "==", GEOMETRY)], use_threads=False)
    assert not p.duplicated(b.KEY).any() and p.geometry.eq(GEOMETRY).all()
    cal, _ = b.calendar()
    accepted = cal.loc[(cal.control_time_admitted | cal.gate_role.eq("scheduled")) & cal.date.le(b.LAST)].set_index("date")
    for k, g in p.groupby("market"):
        assert set(g.date) == set(accepted.index), k
        date = accepted.loc[g.date]
        assert np.array_equal(g.forecast_minute.to_numpy(), date.statement_utc_minute.to_numpy())
        assert np.array_equal(g.scheduled.to_numpy(), date.gate_role.eq("scheduled").to_numpy(int))
    assert p.event_asof_minute.lt(p.forecast_minute).all() and (p.label_maturity - p.forecast_minute).eq(5).all()
    return p


def original_thresholds():
    f = pd.read_csv(BASE / "THRESHOLDS.csv").query("geometry == @GEOMETRY").copy()
    assert len(f) == len(b.MARKETS) and f.fit_last_target.lt(b.CUT_FIT).all()
    return f


def expansion_labels(paths, thresholds):
    f = paths.merge(thresholds[["market", "expansion_cutoff_bps"]], on="market", validate="many_to_one")
    f["expansion"] = np.where(f.target_state.eq("resolved"), f.range_bps.ge(f.expansion_cutoff_bps), np.nan)
    return f


def earlier_data(p, thresholds):
    labels = pd.read_parquet(BASE / "EARLY_PATHS.parquet",
                             filters=[("part", "==", "fit"), ("geometry", "==", GEOMETRY)], use_threads=False)
    assert labels.part.eq("fit").all() and labels.label_maturity.lt(b.CUT_FIT).all()
    early = p.loc[p.part.eq("fit")].merge(
        expansion_labels(labels, thresholds)[[*b.KEY, "expansion"]], on=b.KEY, validate="one_to_one",
    )
    use = early.loc[early.feature_support & early.expansion.notna()]
    return early, use


def rates(use):
    choices = {}
    rows = []
    for market, g in use.groupby("market", sort=True):
        overall = float((g.expansion.sum() + 1) / (len(g) + 2))
        by_state = {}
        for status, h in g.groupby("scheduled"):
            p = (h.expansion.sum() + 1) / (len(h) + 2)
            by_state[int(status)] = float(p)
            rows.append({"market": market, "scheduled": status, "fit_rows": len(h), "expansions": int(h.expansion.sum()),
                         "smoothed_state_probability": p, "smoothed_unconditional_probability": overall,
                         "fit_last_maturity": int(h.label_maturity.max())})
        assert set(by_state) == {0, 1}
        choices[market] = {"all": overall, "state": by_state}
    return choices, pd.DataFrame(rows)


def prior_compare(f, archived):
    view = archived.merge(
        f[[*b.KEY, "matched_price", "matched_calendar"]], on=b.KEY, validate="one_to_one",
    )
    assert len(view) == len(archived)
    out = []
    for label, g in view.groupby("part", sort=True):
        for orig, new in (("price", "matched_price"), ("calendar", "matched_calendar")):
            expected = g[f"expansion__{orig}__1"].to_numpy()
            got = g[new].to_numpy()
            np.testing.assert_array_equal(expected, got)
            out.append({"phase": label, "published_arm": orig, "matched_roster_rows": len(g),
                        "finite_probability": int(np.isfinite(expected).sum()), "exact_match": True, "max_abs_delta": 0.})
    return out


def exceptions():
    cal, _ = b.calendar()
    source = c.load(AUDIT / "OTHER_FAMILIES_AUDIT.json")
    known = {r["historical_issue_day"]: r for r in source["fomc_nonregular_audit_only"]}
    mark = cal.loc[cal.gate_role.isin(("cancelled_known", "announced_clock_unknown", "outside_regular_calendar_statement_audit"))]
    fields = ["date", "decision_et", "cash_calendar_status", "schedule_state_at_gate", "gate_role", "control_time_admitted",
              "same_day_schedule_revision_notice"]
    result = mark[fields].copy()
    result["archived_audit_notice"] = result.date.map(
        lambda d: (known.get(d, {}).get("dated_public_notice_of_same_day_issue") or {}).get("note"))
    result["archived_audit_notice_et"] = result.date.map(
        lambda d: (known.get(d, {}).get("dated_public_notice_of_same_day_issue") or {}).get("conservative_available_at"))
    assert len(result) == 6
    return result


def issue():
    verify("REGISTRATION.json")
    bind_original()
    p = source_frame()
    thresh = original_thresholds()
    archived = pd.read_parquet(BASE / "CALLS.parquet", filters=[("geometry", "==", GEOMETRY)], use_threads=False)
    match = joblib.load(BASE / "MODELS.joblib")
    train, usable = earlier_data(p, thresh)
    natural = {}
    for arm, cols in (("natural_price", b.PRICE), ("natural_calendar", (*b.PRICE, "scheduled"))):
        natural[arm] = m.fit_logistic(train, "expansion", cols, REGULARIZATION)
        assert natural[arm]["dates"] == usable.date.nunique() and natural[arm]["rows"] == len(usable)
    held = p.loc[p.part.isin(("gate", "forward"))].copy()
    which = {**natural, "matched_price": match[(GEOMETRY, "expansion", "price")],
             "matched_calendar": match[(GEOMETRY, "expansion", "calendar")]}
    for arm, model in which.items():
        held[arm] = m.forecast(held, model, "expansion")[:, 1]
    rate, counts = rates(usable)
    held["state_rate"] = np.array([rate[row.market]["state"][row.scheduled] for row in held.itertuples(index=False)])
    held["calendar_blind_rate"] = held.market.map({k: v["all"] for k, v in rate.items()})
    assert held.loc[held.feature_support, list(ARMS)].notna().all().all()
    assert held.loc[~held.feature_support, list(which)].isna().all().all()
    assert "expansion" not in held and "target_state" not in held
    parity = prior_compare(held, archived)
    cols = [*b.KEY, "part", "year", "forecast_minute", "label_maturity", "day_statement_minute",
            "scheduled", "event_asof_minute", "max_feature_minute", "clock_allowed", "feature_support", *ARMS]
    table("CALLS.parquet", held[cols])
    table("EARLIER_RATES.csv", counts)
    table("THRESHOLDS.csv", thresh)
    table("CALENDAR_EXCEPTIONS.csv", exceptions())
    table("ORIGINAL_FORECAST_PARITY.csv", pd.DataFrame(parity))
    joblib.dump(natural, ROOT / "NATURAL_FITS.joblib", compress=3)
    seal("FORECAST_LOCK.json", ("REGISTRATION.json", "CALLS.parquet", "EARLIER_RATES.csv", "THRESHOLDS.csv",
                                "CALENDAR_EXCEPTIONS.csv", "ORIGINAL_FORECAST_PARITY.csv", "NATURAL_FITS.joblib"),
         earlier_physical_training_dates=usable.date.nunique(), earlier_pooled_rows=len(usable),
         forward_calls_rows=int(held.part.eq("forward").sum()), forward_targets_joined=0)


def score_tables(assessed):
    rows, detail, points, vecs = [], [], [], []
    for market, g in assessed.groupby("market", sort=True):
        population = {"all": np.ones(len(g), dtype=bool), "event": g.scheduled.eq(1).to_numpy(),
                      "ordinary": g.scheduled.eq(0).to_numpy()}
        for scope, mask in population.items():
            a = g.loc[mask].copy()
            known = a.expansion.notna()
            joint = known & a.feature_support
            row = {"market": market, "scope": scope, "scheduled_date_prevalence": a.scheduled.mean(),
                   "scheduled_dates": int(a.scheduled.sum()), "eligible_dates": len(a),
                   "clock_supported": int(a.clock_allowed.sum()), "issued_price_forecasts": int(a.feature_support.sum()),
                   "label_supported": int(known.sum()), "matched_supported": int(joint.sum()),
                   "ungraded_issued": int((a.feature_support & ~known).sum()),
                   "extra_eligible_for_rate_only": int((~a.feature_support & known).sum()),
                   "matched_expansion_prevalence": a.loc[joint, "expansion"].mean(),
                   "all_observed_expansion_prevalence": a.loc[known, "expansion"].mean()}
            rows.append(row)
            for arm in ARMS:
                masks = {"common": joint}
                if arm in ("state_rate", "calendar_blind_rate"):
                    masks["all_known_paths"] = known
                for sample, selection in masks.items():
                    y = a.loc[selection, "expansion"]
                    p = a.loc[selection, arm].clip(1e-12, 1 - 1e-12)
                    loss = (p - y)**2
                    log_loss = -(y * np.log(p) + (1-y) * np.log1p(-p))
                    for year, dates in (("period", y.index), *y.groupby(a.year).groups.items()):
                        detail.append({
                            "market": market, "scope": scope, "arm": arm, "year": year, "sample": sample, "dates": len(dates),
                            "brier": loss.loc[dates].mean(), "log_loss": log_loss.loc[dates].mean(),
                            "forecast_mean": p.loc[dates].mean(), "expansion_prevalence": y.loc[dates].mean(),
                            "calibration_gap": (p-y).loc[dates].mean(),
                        })
            date_id = pd.to_datetime(a.date).to_numpy(dtype="datetime64[D]").astype(int)
            y = a.expansion.to_numpy()
            for test, control in CONTRASTS:
                p, q = a[test].to_numpy(), a[control].to_numpy()
                d0 = q**2 - p**2
                d1 = (1-q)**2 - (1-p)**2
                exact = np.where(y == 1, d1, d0)
                stats = {"resolved": (joint.to_numpy(), exact)}
                if (test, control) in (("natural_calendar", "natural_price"), ("natural_calendar", "state_rate"),
                                       ("matched_calendar", "matched_price")):
                    observation = a.feature_support.to_numpy()
                    observed = known.to_numpy()
                    stats["lower_assignment"] = (observation, np.where(observed, exact, np.minimum(d0, d1)))
                    stats["upper_assignment"] = (observation, np.where(observed, exact, np.maximum(d0, d1)))
                for arm, (keep, d) in stats.items():
                    points.append({"market": market, "scope": scope, "test": test, "control": control,
                                   "assignment": arm, "forecast_issued_without_target": int((a.feature_support & ~known).sum())})
                    vecs.append(pd.Series(d[keep], index=date_id[keep]))
    return pd.DataFrame(rows), pd.DataFrame(detail), c.interval_table(points, vecs, "forward")


def score():
    verify("FORECAST_LOCK.json")
    p = pd.read_parquet(ROOT / "CALLS.parquet", filters=[("part", "==", "forward")], use_threads=False)
    assert p.part.eq("forward").all() and p.date.le(b.LAST).all()
    thresh = pd.read_csv(ROOT / "THRESHOLDS.csv")
    source = c.load(BASE / "DATA_SOURCES.json")["market_proof"]
    marks = []
    for market, g in p.groupby("market", sort=True):
        tape = c.source.Tape(market)
        assert tape.receipt == source[market]["paired_source"]
        assert pd.Timestamp(tape.receipt["latest_decoded_normalized_minute"]) < pd.Timestamp("2022-01-01", tz="UTC")
        marks.append(b.settle(tape, g, ("forward",)))
        print(market, "eligible", len(g), flush=True)
        del tape
    f = expansion_labels(pd.concat(marks, ignore_index=True), thresh)
    locked = p.merge(f[[*b.KEY, "target_state", "known_path_minutes", "range_bps", "expansion"]],
                     on=b.KEY, validate="one_to_one")
    assert len(locked) == len(p)
    coverage, scores, contrasts = score_tables(locked)
    table("ASSESSED.parquet", locked)
    table("COVERAGE.csv", coverage)
    table("SCORES.csv", scores)
    table("PAIRED_BRIER.csv", contrasts)
    seal("SCORE_LOCK.json", ("FORECAST_LOCK.json", "ASSESSED.parquet", "COVERAGE.csv", "SCORES.csv", "PAIRED_BRIER.csv"),
         physical_forward_dates=locked.date.nunique(), forward_raw_labels_joined_after_lock=True, reserved_rows=0)


def verify_scores():
    original = bind_original()
    verify("REGISTRATION.json")
    verify("FORECAST_LOCK.json")
    verify("SCORE_LOCK.json")
    f = pd.read_parquet(ROOT / "ASSESSED.parquet", use_threads=False)
    k = pd.read_csv(ROOT / "PAIRED_BRIER.csv")
    early = pd.read_csv(ROOT / "EARLIER_RATES.csv")
    assert early.fit_last_maturity.lt(b.CUT_FIT).all()
    assert f.groupby("market").scheduled.sum().eq(31).all()
    a = pd.read_parquet(BASE / "CALLS.parquet", filters=[("geometry", "==", GEOMETRY), ("part", "==", "forward")], use_threads=False)
    parity = prior_compare(f, a)
    n = 0
    for market, g in f.groupby("market"):
        z = g.loc[g.feature_support & g.expansion.notna()]
        for flag in ("all", "event", "ordinary"):
            q = z if flag == "all" else z.loc[z.scheduled.eq(int(flag == "event"))]
            y = q.expansion.to_numpy()
            for test, control in CONTRASTS:
                gain = np.square(q[control].to_numpy() - y) - np.square(q[test].to_numpy() - y)
                check = k.loc[k.market.eq(market) & k.scope.eq(flag) & k.test.eq(test) & k.control.eq(control) &
                              k.assignment.eq("resolved")].iloc[0]
                np.testing.assert_allclose(gain.mean(), check.gain, atol=1e-13)
                assert len(q) == check.days
                n += 1
    save("VERIFICATION.json", {"independent_scores_recomputed": n, "exact_forward_archived_call_parity": parity,
                              "scheduled_events": 31, "original_08_source_files_verified": original,
                              "reserve_rows": 0})


def delivery():
    verify("SCORE_LOCK.json")
    seal("DELIVERY.json", (
        "BRIEF.md", "review_events.py", "REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json",
        "COVERAGE.csv", "SCORES.csv", "PAIRED_BRIER.csv", "CALENDAR_EXCEPTIONS.csv", "EARLIER_RATES.csv",
        "ORIGINAL_FORECAST_PARITY.csv", "VERIFICATION.json", "REPORT.md",
    ), relationship="post-review sensitivity of experiment 8", original_08_receipt=BASE_PIN, reserve_used=False)


if __name__ == "__main__":
    {"register": register, "issue": issue, "score": score, "verify": verify_scores, "delivery": delivery}[sys.argv[1]]()
