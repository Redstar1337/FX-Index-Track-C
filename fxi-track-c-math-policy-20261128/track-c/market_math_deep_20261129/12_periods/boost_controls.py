"""Matched boosted frequency controls on all primary clocks."""
from argparse import ArgumentParser

import period_data as d
import period_models as m
import period_score as s
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

FILES = ("BOOST_SCORECARD", "BOOST_PAIRED", "BOOST_RANKS")


def boosted(x, y, w):
    return HistGradientBoostingClassifier(**m.BOOST).fit(x, y, sample_weight=w)


def features(x, age, delta, shift=0.):
    return np.column_stack((x, m.pair_features(age, d.FREQ + delta, shift=shift)))


def searches(raw):
    lhs = m.thin(raw.loc[raw.maturity.lt(d.INNER_CUT) & raw.barrier_bps.notna() & raw.truth.ge(0)])
    rhs = m.thin(raw.loc[raw.decision.ge(d.INNER_TEST) & raw.maturity.lt(d.old.FIT_CUT)
                         & raw.barrier_bps.notna() & raw.truth.ge(0)])
    a, b = [g.assign(age=g.elapsed.astype(float)) for g in (lhs, rhs)]
    wa, wb = m.weight(a), m.weight(b)
    pars = m.standardize(m.addons(a), wa)
    xa, xb = m.basis(a, pars)["ordinary"], m.basis(b, pars)["ordinary"]
    records, picked = [], {}
    for group, lib in (("random", d.BANK), ("grid", d.UNIFORM)):
        performance = []
        for j, delta in enumerate(lib):
            learner = boosted(features(xa, a.age.to_numpy(), delta), a.truth.to_numpy(), wa)
            z = learner.decision_function(features(xb, b.age.to_numpy(), delta))
            loss = float(np.average(m.logloss(z, b.truth.to_numpy()), weights=wb))
            performance.append(loss)
            records.append({"train_search": group, "candidate": j, "translation": float(delta), "2016_log_loss": loss})
        picked[group] = float(lib[np.argmin(performance)])
    return {"candidates_per_search": 19, "searches": records, "period_translations": picked,
            "last_train_maturity": int(a.maturity.max()), "last_validation_maturity": int(b.maturity.max())}


def register():
    for name in ("FORECAST_LOCK.json", "SCORE_SEAL.json"):
        d.verify(name)
    d.seal("BOOST_DESIGN.json", [d.ROOT / "BOOST_SENSITIVITY_PROTOCOL.md", d.ROOT / "boost_controls.py"],
           exploratory_same_development_history=True, clocks="four primary 5m session clocks")


def issue():
    d.verify("BOOST_DESIGN.json")
    d.verify("FORECAST_LOCK.json")
    search = None
    outfiles = []
    for market in d.MARKETS:
        raw = d.pq.read_table(d.ROOT / f"FEATURES_{market}.parquet", use_threads=False).to_pandas()
        raw = raw.loc[raw.frame.eq(5)].reset_index(drop=True)
        assert raw.loc[raw.phase_id.eq("out"), "truth"].eq(-1).all()
        if search is None:
            search = searches(raw)
            d.save(d.ROOT / "BOOST_EARLIER_SEARCH.json", search)
        tr, cal, out, keep, _ = m.data_subset(raw, "session")
        oa = out.loc[keep]
        w, wc = m.weight(tr), m.weight(cal)
        prep = m.standardize(m.addons(tr), w)
        xa, xb, xo = (m.basis(q, prep)["ordinary"] for q in (tr, cal, oa))
        aa, ac, az = (q.age.to_numpy() for q in (tr, cal, oa))
        main = d.pq.read_table(d.ROOT / f"CALLS_{market}_5_session.parquet", use_threads=False).to_pandas()
        cols = ["day", "decision", "maturity"]
        pd.testing.assert_frame_equal(main[cols], out[cols])
        data = main[cols + ["boost_ordinary", "boost_named"]].copy()
        candidates = {f"boost_random_{j:02d}": (float(delta), 0.) for j, delta in enumerate(d.BANK)}
        candidates.update({"boost_near_low": (-.015, 0.), "boost_near_high": (.015, 0.),
                           "boost_shifted": (0., 7.), "boost_fixed_ordinary": (.05, 0.),
                           **{f"boost_{key}_selected": (val, 0.) for key, val in search["period_translations"].items()}})
        fit, memo = {}, {}
        for name, key in candidates.items():
            delta, shift = key
            if key not in memo:
                learner = boosted(features(xa, aa, delta, shift), tr.truth.to_numpy(), w)
                logit = learner.decision_function(features(xb, ac, delta, shift))
                calib = m.calibration(logit, cal.truth.to_numpy(), wc)
                memo[key] = learner, calib
            learner, calib = memo[key]
            fit[name] = learner, calib
            p = np.full(len(data), np.nan, dtype="float32")
            p[keep] = m.probability(learner.decision_function(features(xo, az, delta, shift)), calib)
            data[name] = p
        assert not {"truth", "full_future"} & set(data)
        model_name = d.ROOT / f"BOOST_FITS_{market}.joblib"
        assert not model_name.exists()
        joblib.dump(fit, model_name, compress=3)
        d.table(f"BOOST_CALLS_{market}.parquet", data)
        outfiles += [model_name, d.ROOT / f"BOOST_CALLS_{market}.parquet"]
        print("Issued boosted controls", market, flush=True)
    d.seal("BOOST_FORECAST_LOCK.json", outfiles + [d.ROOT / "BOOST_EARLIER_SEARCH.json", d.ROOT / "BOOST_DESIGN.json"],
           same_reused_history=True, outcome_labels_joined_on_these_calls=0, reserve_opened=False)


def score():
    d.verify("BOOST_FORECAST_LOCK.json")
    d.verify("SCORE_SEAL.json")
    all_scores, contrasts, ranks = [], [], []
    for market in d.MARKETS:
        a = d.pq.read_table(d.ROOT / f"BOOST_CALLS_{market}.parquet", use_threads=False).to_pandas()
        end = d.pq.read_table(d.ROOT / f"LABELS_{market}_5_session.parquet", use_threads=False).to_pandas()
        cols = ["day", "decision", "maturity"]
        pd.testing.assert_frame_equal(a[cols], end[cols])
        a["truth"], a["year"] = end.truth, pd.to_datetime(a.day, unit="D").dt.year
        arms = [key for key in a if key.startswith("boost_")]
        meta = s.labels_meta(market, 5, "session", "boost_library")
        scores = [row for k in arms for row in s.arm_score(a, meta, k)]
        all_scores.extend(scores)
        for arm in arms[1:]:
            contrasts.append(s.contrast(a, meta, arm, "boost_ordinary", "boost_increment"))
            if arm != "boost_named":
                contrasts.append(s.contrast(a, meta, "boost_named", arm, "boost_specificity"))
        _, r = s.library_tab(meta, scores, "boost")
        ranks.extend(r)
    for key, entries in zip(FILES, (all_scores, s.intervals(contrasts), ranks), strict=True):
        s.write(key, entries)
    d.seal("BOOST_SCORE_SEAL.json", [d.ROOT / f"{key}.csv" for key in FILES],
           boost_forecast_lock_sha256=d.digest(d.ROOT / "BOOST_FORECAST_LOCK.json"), reserve_opened=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "issue", "score"))
    with threadpool_limits(limits=1):
        {"register": register, "issue": issue, "score": score}[parser.parse_args().stage]()
