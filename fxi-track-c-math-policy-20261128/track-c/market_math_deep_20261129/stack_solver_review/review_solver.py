"""Reproduce and continue the sealed probability solver on its original OOF rows."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import warnings
from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "17_combinations"
sys.path.insert(0, str(ORIGINAL))
import build_combinations as b
import fit_combinations as f
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

VIEWS = (("stocked", "USTech", 5), ("stocked", "USTech", 15),
         ("held", "USTech", 15), ("held", "EURUSD", 15))
ARMS = ("additive", "full")
PAIRS = (("additive", "best_single"), ("full", "additive"))
COLUMNS = list(dict.fromkeys([*b.KEY, "frame", "date_id", "stage", "feature_supported",
                             *(name for cols in b.COMPONENTS.values() for name in cols)]))
KEY = [*b.KEY, "frame"]
COORD = [*KEY, "date_id", "year", "stage", "fill", "exit", "mature", "feature_supported"]
MAX_STEPS, TOL = 600, 1e-8


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(name, obj):
    with (ROOT/name).open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def seal(name, files, **facts):
    save(name, {"files": {a: digest(ROOT/a) for a in files},
                "utc": datetime.now(timezone.utc).isoformat(), **facts})


def verify(name):
    obj = load(ROOT/name)
    assert all(digest(ROOT/a) == key for a,key in obj["files"].items()), name
    return obj


def parquet(name, df):
    path = ROOT/name
    if path.exists():
        raise FileExistsError(path)
    df.to_parquet(path, index=False, compression="zstd")


def csv(name, table):
    path = ROOT/name
    if path.exists():
        raise FileExistsError(path)
    pd.DataFrame(table).to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def bind_without_labels():
    delivery = load(ORIGINAL/"DELIVERY.json")["files"]
    frozen = load(ORIGINAL/"FORECAST_LOCK.json")["files"]
    digests = {}
    for key in ("PROTOCOL.md","fit_combinations.py","score_combinations.py","build_combinations.py",
                "audit_optimizer.py","SOLVER_SENSITIVITY.csv","SOLVER_SENSITIVITY.json","FORECAST_LOCK.json",
                "SCORE_LOCK.json","REHEARSAL.json","FIRST_STAGE_CUTOFFS.csv"):
        val = digest(ORIGINAL/key)
        assert val == delivery[key]
        digests[key] = val
    for key in ("MODELS.joblib", *(f"OOF_{scope}.parquet" for scope in f.SCOPES),
                *(f"CALLS_{market}_{scope}.parquet" for scope,market,_ in VIEWS)):
        val = digest(ORIGINAL/key)
        assert val == frozen[key]
        digests[key] = val
    for market in b.MARKETS:
        receipt = f"SOURCE_{market}.json"
        source = f"PREFIX_{market}.parquet"
        val = digest(ORIGINAL/receipt)
        assert val == frozen[receipt]
        digests[receipt] = val
        val = digest(ORIGINAL/source)
        assert val == load(ORIGINAL/receipt)["files"][source]
        digests[source] = val
    digests["DELIVERY.json"] = digest(ORIGINAL/"DELIVERY.json")
    return digests


def diagnostics(model, x, y, w):
    result = model.predict_proba(x)
    resid = (result-np.eye(3)[y])*w[:, None]
    penalty = np.sum(model.coef_**2)/(2.*f.STACK_C)
    objective = (-w @ np.log(result[np.arange(len(y)),y]) + penalty)/w.sum()
    grad = np.max(np.abs((resid.T@x+model.coef_/f.STACK_C)/w.sum()))
    bias = np.abs(resid.sum(0)/w.sum()).max()
    return float(objective), float(max(grad,bias))


def outcome_columns(df, arm, prefix=""):
    return df[[f"{prefix}{arm}_p{k}" for k in range(3)]].to_numpy(dtype=float)


def outcome_frame(df, key, vals, supported):
    for k in range(3):
        col = np.full(len(df), np.nan)
        col[supported] = vals[:, k]
        df[f"{key}_p{k}"] = col


def train(locked):
    old_audit = pd.read_csv(ORIGINAL/"SOLVER_SENSITIVITY.csv")
    report, heads, training = [], {}, []
    pref = pd.concat([pd.read_parquet(ORIGINAL/f"PREFIX_{market}.parquet", columns=COLUMNS,
                                     filters=[("stage","==","fit")], use_threads=False)
                      for market in b.MARKETS], ignore_index=True)
    for scope, model in locked.items():
        oof = pd.read_parquet(ORIGINAL/f"OOF_{scope}.parquet", use_threads=False)
        x = oof.merge(f.allowed(pref, scope), on=KEY, validate="one_to_one", sort=False)
        assert len(x) == len(oof) and x.feature_supported.all()
        pd.testing.assert_frame_equal(oof[KEY], x[KEY])
        assert set(x.oof_year) == {2014, 2015, 2016} and x.latest_component_fit_maturity.lt(x.t).all()
        cut = x.oof_year.map({yr:b.minutes(f"{yr-1}-12-17") for yr in (2014,2015,2016)})
        assert x.latest_component_fit_maturity.lt(cut).all()
        assert x.mature.lt(b.FIT_CUT).all() and x.stage.eq("fit").all()
        if scope == "held":
            assert x.frame.eq(5).all() and x.market.ne("USA500").all()
        weights, truth = f.weights(x), x.label.to_numpy(dtype=int)
        training.append(x[[*KEY,"oof_year","mature","latest_component_fit_maturity"]].assign(scope=scope))
        p = {arm: x[[f"oof_{arm}_{k}" for k in range(3)]].to_numpy() for arm in f.FAMILIES}
        mat = f.stack_variants(x,p,model["meta"]["spec"])
        heads[scope] = {}
        for arm in ARMS:
            prior = model["meta"]["p"][arm]
            with warnings.catch_warnings(record=True) as alert:
                warnings.simplefilter("always", ConvergenceWarning)
                replay = clone(prior).fit(mat[arm], truth, sample_weight=weights)
            assert prior.n_iter_[0] == replay.n_iter_[0] == prior.max_iter == 180
            np.testing.assert_allclose(replay.coef_, prior.coef_, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(replay.intercept_, prior.intercept_, atol=1e-12, rtol=1e-12)
            continued = deepcopy(prior).set_params(max_iter=MAX_STEPS, tol=TOL, warm_start=True)
            with warnings.catch_warnings(record=True) as more:
                warnings.simplefilter("always", ConvergenceWarning)
                continued.fit(mat[arm], truth, sample_weight=weights)
            assert not any(issubclass(v.category, ConvergenceWarning) for v in more)
            assert continued.n_iter_[0] < MAX_STEPS
            objective, gradient = diagnostics(prior, mat[arm], truth, weights)
            objective2, gradient2 = diagnostics(continued, mat[arm], truth, weights)
            assert objective2 <= objective and gradient2 < gradient
            earlier = old_audit.loc[old_audit.scope.eq(scope) & old_audit.arm.eq(arm)].iloc[0]
            assert earlier.earlier_oof_rows == len(x)
            assert earlier.additional_iterations == continued.n_iter_[0]
            np.testing.assert_allclose(earlier.extended_objective, objective2, atol=1e-13, rtol=0.)
            report.append({"scope":scope,"arm":arm,"oof_rows":len(x),"oof_dates":x.date_id.nunique(),
                           "original_iterations":int(prior.n_iter_[0]),"continuation_iterations":int(continued.n_iter_[0]),
                           "cap_replay_warnings":sum(issubclass(v.category,ConvergenceWarning) for v in alert),
                           "continuation_warnings":0,"objective_before":objective,"objective_after":objective2,
                           "max_gradient_before":gradient,"max_gradient_after":gradient2,
                           "max_replayed_coefficient_difference":float(np.max(abs(replay.coef_-prior.coef_))),
                           "max_replayed_intercept_difference":float(np.max(abs(replay.intercept_-prior.intercept_))),
                           "fixed_temperature":model["temperature"][arm]})
            heads[scope][arm]=(replay,continued)
    parquet("TRAINING_KEYS.parquet",pd.concat(training,ignore_index=True))
    csv("OPTIMIZER.csv",report)
    joblib.dump(heads,ROOT/"NUMERICAL_HEADS.joblib",compress=3)
    return heads


def issue():
    save("INPUT_PINS.json",bind_without_labels())
    seal("DESIGN_SEAL.json", ["BRIEF.md","review_solver.py","INPUT_PINS.json"],
         forward_label_tables_opened=0, one_numeric_thread=True)
    locked = joblib.load(ORIGINAL/"MODELS.joblib")
    heads = train(locked)
    output, proofs = [], []
    for scope, market, frame in VIEWS:
        original = pd.read_parquet(ORIGINAL/f"CALLS_{market}_{scope}.parquet", use_threads=False,
                                   filters=[("stage","==","forward"),("frame","==",frame)])
        raw = pd.read_parquet(ORIGINAL/f"PREFIX_{market}.parquet", use_threads=False,
                              filters=[("stage","==","forward"),("frame","==",frame)])
        raw = original[KEY].merge(raw,on=KEY,validate="one_to_one",sort=False)
        pd.testing.assert_frame_equal(original[COORD].reset_index(drop=True),raw[COORD].reset_index(drop=True))
        assert raw.t.ge(b.FORWARD_START).all() and raw.mature.lt(b.STOP).all()
        model = locked[scope]
        chosen = model["best_single"]
        assert chosen == "price_vol"
        valid = raw.feature_supported.to_numpy()
        ready = raw.loc[valid]
        component = f.component_calls(ready,model["first_stage"])
        for name, original_component in component.items():
            value = f.temp_scale(original_component,model["temperature"][name])
            np.testing.assert_allclose(value,outcome_columns(original,name)[valid],rtol=0.,atol=1e-13)
        d = raw[COORD].copy()
        d["scope"] = scope
        single = f.temp_scale(component[chosen],model["temperature"][chosen])
        np.testing.assert_allclose(single,outcome_columns(original,"best_single")[valid],rtol=0.,atol=1e-13)
        outcome_frame(d,"best_single",single,valid)
        inputs = f.stack_variants(ready,component,model["meta"]["spec"])
        for arm in ARMS:
            old = outcome_columns(original,arm)
            capped, continued = heads[scope][arm]
            temp = model["temperature"][arm]
            replay = f.temp_scale(capped.predict_proba(inputs[arm]),temp)
            np.testing.assert_allclose(replay,old[valid],rtol=0.,atol=1e-12)
            changed = f.temp_scale(continued.predict_proba(inputs[arm]),temp)
            np.testing.assert_allclose(changed.sum(1),1.,rtol=0.,atol=2e-15)
            assert np.isnan(old[~valid]).all()
            outcome_frame(d,f"original_{arm}",old[valid],valid)
            outcome_frame(d,f"converged_{arm}",changed,valid)
            proofs.append({"scope":scope,"market":market,"frame":frame,"arm":arm,"scheduled":len(d),
                           "forward_probability_rows":int(valid.sum()),
                           "max_replay_probability_difference":float(abs(replay-old[valid]).max()),
                           "max_continuation_probability_change":float(abs(changed-old[valid]).max()),
                           "mean_absolute_continuation_probability_change":float(abs(changed-old[valid]).mean()),
                           "argmax_changes":int((changed.argmax(1)!=old[valid].argmax(1)).sum()),
                           "fixed_temperature":temp,"fixed_peer":chosen})
        output.append(d)
    parquet("FORECASTS.parquet",pd.concat(output,ignore_index=True))
    csv("PROBABILITY_READBACK.csv",proofs)
    seal("FORECAST_LOCK.json",["DESIGN_SEAL.json","TRAINING_KEYS.parquet","OPTIMIZER.csv","NUMERICAL_HEADS.joblib",
                               "FORECASTS.parquet","PROBABILITY_READBACK.csv"],
         forward_label_tables_opened=0,reserve_rows=0,solver_initialization="sealed 180-iteration heads",
         sklearn=sklearn.__version__)
    print("Frozen",sum(len(x) for x in output),"forecast views",flush=True)


def labels(calls):
    saved = load(ORIGINAL/"SCORE_LOCK.json")["files"]
    kept = {}
    for market,g in calls.groupby("market",sort=False):
        key = f"FORWARD_{market}.parquet"
        path = ORIGINAL/key
        checksum = digest(path)
        assert checksum == saved[key]
        kept[key] = checksum
        coord = [*b.KEY,"fill","exit","mature","stage","date_id","year"]
        lab = pd.read_parquet(path,columns=coord+["label","gross_bps","entry_observed","exit_observed"],use_threads=False)
        assert lab.stage.eq("forward").all() and lab.t.ge(b.FORWARD_START).all() and lab.mature.lt(b.STOP).all()
        assert lab[["fill","exit","mature"]].sub(lab.t,axis=0).eq([1,31,32]).all().all()
        observed = lab.entry_observed & lab.exit_observed
        assert observed.equals(lab.label.notna())
        expected = np.select((lab.gross_bps.le(-10),lab.gross_bps.ge(10)),(0,2),default=1)
        np.testing.assert_array_equal(expected[observed],lab.label[observed])
        # Coordinate columns beyond the nominal key enforce the identical entry, maturity and session.
        aligned = g.merge(lab[coord+["label"]],on=coord,how="left",validate="many_to_one",indicator=True)
        assert aligned._merge.eq("both").all()
        kept[f"{market}_labels"] = aligned.drop(columns="_merge")
    save("LABEL_BINDING.json", {k:v for k,v in kept.items() if isinstance(v,str)})
    return pd.concat([v for v in kept.values() if isinstance(v,pd.DataFrame)],ignore_index=True)


def all_scores(rows, scope, market, frame, population):
    known = rows.feature_supported & rows.label.notna()
    resolved = int(known.sum())
    y = rows.label.fillna(0).to_numpy(dtype=int)
    inds = np.arange(len(rows))
    ready = rows.feature_supported.to_numpy()
    raw = {
        z: ((outcome_columns(rows,z)[:,None,:]-np.eye(3)[None,:,:])**2).sum(2)
        for z in ("best_single",*(f"{version}_{arm}" for version in ("original","converged") for arm in ARMS))
    }
    meta = {"scope":scope,"market":market,"frame":frame,"population":population,
            "scheduled":len(rows),"issued":int(ready.sum()),"graded":resolved,"ungraded_issued":int((ready&~known).sum())}
    def average(values,mask):
        return pd.Series(values[mask],index=rows.date_id[mask]).groupby(level=0).mean()
    arm_rows, comparisons, vectors = [], [], []
    for key,loss in raw.items():
        daily = average(loss[inds,y],known)
        for year in ("all",2018,2019,2020,2021):
            s = daily if year == "all" else daily.loc[pd.to_datetime(daily.index,unit="D").year == year]
            pick = known if year == "all" else known&rows.year.eq(year)
            arm_rows.append({**meta,"arm":key,"year":year,"dates":len(s),"year_graded":int(pick.sum()),"brier":s.mean()})
    for test,control in PAIRS:
        by_solver = {}
        for version in ("original","converged"):
            held_arm = "best_single" if control == "best_single" else f"{version}_{control}"
            by_solver[version] = raw[held_arm]-raw[f"{version}_{test}"]
        by_solver["converged_minus_original"] = by_solver["converged"]-by_solver["original"]
        for version,gain in by_solver.items():
            ygrade = gain[inds,y]
            low = np.where(known,ygrade,gain.min(1))
            high = np.where(known,ygrade,gain.max(1))
            comparisons.append({**meta,"test":test,"control":control,"solver":version,
                                "worst_missing_label_point":average(low,ready).mean(),
                                "best_missing_label_point":average(high,ready).mean()})
            vectors.append(average(ygrade,known))
    return arm_rows,comparisons,vectors


def score():
    verify("DESIGN_SEAL.json")
    lock = verify("FORECAST_LOCK.json")
    assert lock["forward_label_tables_opened"] == 0
    calls = pd.read_parquet(ROOT/"FORECASTS.parquet",use_threads=False)
    matches = labels(calls)
    source_lock = load(ORIGINAL/"SCORE_LOCK.json")["files"]
    for name in ("PAIRED_BRIER.csv","FORECAST_SCORES.csv","COMMON_TIMESTAMP.csv"):
        assert digest(ORIGINAL/name) == source_lock[name]
    published = pd.read_csv(ORIGINAL/"PAIRED_BRIER.csv")
    reference = pd.read_csv(ORIGINAL/"FORECAST_SCORES.csv",dtype={"year":str})
    original_common = pd.read_csv(ORIGINAL/"COMMON_TIMESTAMP.csv",dtype={"year":str})
    cells, plans, values = [], [], []
    u = matches.query("market == 'USTech' and scope == 'stocked' and feature_supported").dropna(subset=["label"])
    overlap = set(u.loc[u.frame.eq(5),"t"]).intersection(u.loc[u.frame.eq(15),"t"])
    assert len(overlap) == original_common.query("market == 'USTech' and scope == 'stocked' and stage == 'forward'").both_supported_priced.drop_duplicates().max()
    for scope, market, frame in VIEWS:
        g = matches.loc[matches.scope.eq(scope)&matches.market.eq(market)&matches.frame.eq(frame)]
        samples = [("all",g)]
        if scope == "stocked" and market == "USTech":
            samples.append(("common_5_15",g.loc[g.t.isin(overlap)]))
        for label, rows in samples:
            a,p,v = all_scores(rows,scope,market,frame,label)
            cells.extend(a)
            plans.extend(p)
            values.extend(v)
    by_period, by_year = [], []
    for group,n_tests in (("all",24),("common_5_15",12)):
        pairs = [(p,v) for p,v in zip(plans,values,strict=True) if p["population"] == group]
        per,vec = zip(*pairs,strict=True)
        assert len(per) == n_tests
        by_period.append(b.c.interval_table(per,vec,"forward").assign(family_size=n_tests))
        for year in range(2018,2022):
            y = [v.loc[pd.to_datetime(v.index,unit="D").year == year] for v in vec]
            by_year.append(b.c.interval_table(per,y,"forward").assign(year=year,family_size=n_tests))
    points = pd.concat(by_period,ignore_index=True)
    compared = []
    for row in points.loc[points.solver.eq("original")].itertuples(index=False):
        pick = published.loc[published.scope.eq(row.scope)&published.market.eq(row.market)&published.frame.eq(row.frame)
                             &published.population.eq(row.population)&published.test.eq(row.test)&published.control.eq(row.control)
                             &published.stage.eq("forward")&published.assignment.eq("resolved")]
        assert len(pick) == 1 and pick.graded_rows.iat[0] == row.graded and pick.days.iat[0] == row.days
        ref = pick.iloc[0]
        np.testing.assert_allclose([row.gain,row.se,row.y2018,row.y2019,row.y2020,row.y2021],
                                   ref[["gain","se","y2018","y2019","y2020","y2021"]].to_numpy(dtype=float),rtol=0.,atol=2e-14)
        computed_lo = row.gain-ref.family_critical*row.se
        computed_hi = row.gain+ref.family_critical*row.se
        np.testing.assert_allclose([computed_lo,computed_hi],[ref.low,ref.high],rtol=0.,atol=2e-14)
        compared.append({"scope":row.scope,"market":row.market,"frame":row.frame,"population":row.population,
                         "test":row.test,"control":row.control,"rows":row.graded,
                         "original_gain":ref.gain,"replayed_gain":row.gain,
                         "published_se":ref.se,"replayed_se":row.se,"published_family_critical":ref.family_critical,
                         "replayed_published_low":computed_lo,"replayed_published_high":computed_hi})
    levels = pd.DataFrame(cells)
    for row in levels.itertuples(index=False):
        if row.arm.startswith("converged_"):
            continue
        expected = reference.loc[reference.scope.eq(row.scope)&reference.market.eq(row.market)&reference.frame.eq(row.frame)
                               &reference.population.eq(row.population)&reference.arm.eq(row.arm.removeprefix("original_"))
                               &reference.year.eq("period" if row.year=="all" else str(row.year))&reference.stage.eq("forward")]
        assert len(expected) == 1 and expected.resolved.iat[0] == row.year_graded
        np.testing.assert_allclose(expected.brier.iat[0],row.brier,rtol=0.,atol=2e-14)
    csv("EQUAL_DATE_BRIER.csv",levels)
    csv("PAIRED.csv",points)
    csv("ANNUAL.csv",pd.concat(by_year,ignore_index=True))
    csv("ORIGINAL_READBACK.csv",compared)
    seal("SCORE_SEAL.json",["FORECAST_LOCK.json","LABEL_BINDING.json","EQUAL_DATE_BRIER.csv","PAIRED.csv",
                            "ANNUAL.csv","ORIGINAL_READBACK.csv"],readback_comparisons=len(compared),
         primary_family_comparisons=24,stocked_common_market_timestamps=len(overlap),reserve_rows=0)
    print("Scored",len(points),"pooled comparisons and",len(compared),"matched published contrasts",flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("issue","score"))
    with threadpool_limits(limits=1):
        {"issue":issue,"score":score}[parser.parse_args().stage]()
