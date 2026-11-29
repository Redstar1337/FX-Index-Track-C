"""Chronological first-stage fits, out-of-fold stacking and independent rehearsal calibration."""

from build_combinations import (
    CALIBRATION_CUT, COMPONENTS, FIT_CUT, FRAMES, KEY, MAIN, MARKETS, REHEARSAL_CUT, ROOT, SELECTION_START,
    c, minutes, save, seal, table, verify,
)
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

SCOPES = ("stocked", "held")
FAMILIES = tuple(COMPONENTS)
STACKS = ("additive", "full", "minus_trend", "minus_approach", "nonlinear")
ARMS = (*FAMILIES, *STACKS, "best_single")
NO_DUP_SEED = 410829
ROWS_PER_DAY = 16
EPS = 1e-9
BOOST = {
    "max_iter": 24, "max_leaf_nodes": 7, "learning_rate": .1, "min_samples_leaf": 70, "l2_regularization": 8,
    "early_stopping": False, "random_state": 291129,
}
STACK_C = .12
PAYOFF_ALPHA = 60.
MAIN_FIELDS = (*MAIN, "is_index", "rounded_cost_bps")
FOLD_YEARS = (2014, 2015, 2016)


def stable_rank(keys, salt):
    x = np.asarray(keys, dtype=np.uint64).copy()
    x += np.uint64(salt + 0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def allowed(f, scope):
    if scope == "held":
        return f.loc[f.market.ne("USA500") & f.frame.eq(5)]
    return f


def held_evaluation(f):
    return f.loc[f.market.eq("USA500") | f.frame.eq(15)]


def one_native_view(f):
    x = f.loc[f.feature_supported].copy()
    mask = (stable_rank(x.t, NO_DUP_SEED) & 1) == 1
    preferred = np.where(mask, 15, 5)
    x["view_preference"] = (x.frame.to_numpy() != preferred)
    x = x.sort_values("view_preference", kind="stable").drop_duplicates(KEY).drop(columns="view_preference")
    assert not x.duplicated(KEY).any()
    return x


def cap_rows(f):
    z = f.assign(rank=stable_rank(f.t, NO_DUP_SEED + 7)).sort_values(["market", "date_id", "rank"])
    return z.groupby(["market", "date_id"], sort=False).head(ROWS_PER_DAY).drop(columns="rank")


def weights(f, views=False):
    cells = ["market", "frame"] if views else ["market"]
    sizes = f.groupby([*cells, "date_id"], sort=False).t.transform("size")
    days = f.groupby(cells, sort=False).date_id.transform("nunique")
    w = 1. / (sizes.to_numpy() * days.to_numpy())
    return w / w.mean()


def component_fits(train):
    assert not train.duplicated(KEY).any()
    w = weights(train)
    result = {}
    y = train.label.to_numpy(int)
    assert np.array_equal(np.unique(y), [0, 1, 2])
    for k, inputs in COMPONENTS.items():
        a = train[list(inputs)].to_numpy()
        learner = HistGradientBoostingClassifier(**BOOST).fit(a, y, sample_weight=w)
        np.testing.assert_array_equal(learner.classes_, [0, 1, 2])
        result[k] = learner
    return result


def component_calls(f, models):
    return {name: models[name].predict_proba(f[list(cols)].to_numpy()) for name, cols in COMPONENTS.items()}


def fold_status(scope, f, fold, cut, out):
    assert f.mature.lt(cut).all()
    return {
        "scope": scope, "fold": fold, "training_rows": len(f), "issue_rows": len(out),
        "market_roster": ",".join(sorted(f.market.unique())), "frame_roster": ",".join(str(x) for x in sorted(f.frame.unique())),
        "first_fit_t": int(f.t.min()), "max_fit_maturity": int(f.mature.max()), "exclusive_training_cutoff": int(cut),
        "first_issued_t": int(out.t.min()) if len(out) else None, "train_unique_market_t": not f.duplicated(KEY).any(),
    }


def earlier_forecasts(f, scope):
    result, receipts, historical_models = [], [], {}
    for year in FOLD_YEARS:
        cut = minutes(f"{year - 1}-12-17")
        train = f.loc[f.mature.lt(cut)]
        score = f.loc[f.year.eq(year)].copy()
        assert (score.t > train.mature.max()).all()
        models = component_fits(train)
        historical_models[year] = models
        output = component_calls(score, models)
        for name, p in output.items():
            for k in range(3):
                score[f"oof_{name}_{k}"] = p[:, k]
        score["latest_component_fit_maturity"] = int(train.mature.max())
        score["oof_year"] = year
        result.append(score)
        receipts.append(fold_status(scope, train, year, cut, score))
        print(scope, "OOF", year, len(train), len(score), flush=True)
    oof = pd.concat(result, ignore_index=True)
    assert not oof.duplicated(KEY).any() and oof.latest_component_fit_maturity.lt(oof.t).all()
    return oof, receipts, historical_models


def scores_to_log_odds(p):
    p = p.clip(EPS, 1)
    return np.log(p[:, (0, 2)] / p[:, [1]])


def normalize_raw(x):
    n = np.isfinite(x).sum(axis=0)
    avg = np.divide(np.nansum(x, axis=0), n, out=np.zeros(x.shape[1]), where=n > 0)
    var = np.divide(np.nansum((x - avg)**2, axis=0), n, out=np.zeros(x.shape[1]), where=n > 0)
    return {"mean": avg, "sd": np.sqrt(np.where(var > 1e-10, var, 1))}


def normalized(x, spec, flags=True):
    known = np.isfinite(x)
    z = (x - spec["mean"]) / spec["sd"]
    z[~known] = 0
    z = z.clip(-6, 6)
    return np.column_stack((z, known)) if flags else z


def raw_stack(f, p):
    return np.column_stack((*[scores_to_log_odds(p[a]) for a in FAMILIES], f[list(MAIN_FIELDS)].to_numpy()))


def raw_products(f):
    return np.column_stack((f.trend.to_numpy() * f.remaining_range.to_numpy(),
                            f.approach.to_numpy() * f.volatility_scale.to_numpy()))


def single_values(f, p):
    return np.column_stack((scores_to_log_odds(p), f[["is_index", "rounded_cost_bps"]].to_numpy()))


def stack_variants(f, p, spec):
    base = normalized(raw_stack(f, p), spec["base"])
    products = normalized(raw_products(f), spec["products"], False)
    leaf = spec["tree"].apply(base)
    flexible = np.column_stack([leaf == node for node in spec["tree_nonreference_leaves"]])
    assert len(spec["tree_nonreference_leaves"]) == products.shape[1] == 2
    return {
        "additive": base, "full": np.column_stack((base, products)),
        "minus_trend": np.column_stack((base, products[:, 1])),
        "minus_approach": np.column_stack((base, products[:, 0])), "nonlinear": np.column_stack((base, flexible)),
    }


def meta_fit(oof):
    assert oof.latest_component_fit_maturity.lt(oof.t).all() and oof.stage.eq("fit").all()
    w = weights(oof)
    y = oof.label.to_numpy(int)
    pnl = oof[["long", "short"]].to_numpy(float)
    p = {a: oof[[f"oof_{a}_{k}" for k in range(3)]].to_numpy() for a in FAMILIES}
    raw = raw_stack(oof, p)
    normalized_base = normalize_raw(raw)
    prod_spec = normalize_raw(raw_products(oof))
    x = normalized(raw, normalized_base)
    # Exactly two extra basis values, learned without supplying either nominated product.
    tree = DecisionTreeRegressor(max_leaf_nodes=3, min_samples_leaf=120, random_state=291129)
    tree.fit(x, np.eye(3)[y], sample_weight=w)
    leaves = np.flatnonzero(tree.tree_.children_left == -1).tolist()
    assert len(leaves) == 3
    spec = {"base": normalized_base, "products": prod_spec, "tree": tree, "tree_nonreference_leaves": leaves[1:]}
    inputs = stack_variants(oof, p, spec)
    probability = {name: LogisticRegression(C=STACK_C, solver="lbfgs", max_iter=180, tol=2e-5).fit(a, y, sample_weight=w)
                   for name, a in inputs.items()}
    payoff = {name: Ridge(alpha=PAYOFF_ALPHA).fit(a, pnl, sample_weight=w) for name, a in inputs.items()}
    single_spec = {}
    for a, q in p.items():
        rx = single_values(oof, q)
        single_spec[a] = normalize_raw(rx)
        payoff[a] = Ridge(alpha=PAYOFF_ALPHA).fit(normalized(rx, single_spec[a]), pnl, sample_weight=w)
    spec["single_spec"] = single_spec
    footprint = {k: {"probability_features": v.shape[1], "payoff_features": v.shape[1]} for k, v in inputs.items()}
    return {"spec": spec, "p": probability, "pay": payoff, "footprint": footprint}


def all_calls(f, models, meta, want_payoff=False):
    p = component_calls(f, models)
    variants = stack_variants(f, p, meta["spec"])
    probabilities = {**p, **{k: meta["p"][k].predict_proba(z) for k, z in variants.items()}}
    payments = {}
    if want_payoff:
        raw = {a: normalized(single_values(f, p[a]), meta["spec"]["single_spec"][a]) for a in FAMILIES}
        raw.update(variants)
        payments = {a: meta["pay"][a].predict(raw[a]) for a in (*FAMILIES, *STACKS)}
    return probabilities, payments


def temp_scale(p, value):
    return softmax(np.log(p.clip(EPS, 1)) / value, axis=1)


def temperature_fit(p, f):
    y = f.label.to_numpy(int)
    w = weights(f, views=True)
    coords = np.arange(len(f))
    total = w.sum()

    def obj(T):
        q = temp_scale(p, T)
        return float(-np.dot(w, np.log(q[coords, y].clip(EPS, 1))) / total)

    return float(minimize_scalar(obj, bounds=(.5, 2.0), method="bounded", options={"xatol": 1e-6}).x)


def select_single(f, p, temps):
    y = np.eye(3)[f.label.to_numpy(int)]
    w = weights(f, views=True)
    ws = w.sum()
    loss = {k: float(np.dot(w, ((temp_scale(p[k], temps[k]) - y)**2).sum(axis=1)) / ws) for k in FAMILIES}
    return min(loss, key=lambda a: (loss[a], FAMILIES.index(a))), loss


def early_gate(raw, earlier, scope):
    stage_rows = allowed(raw.loc[raw.stage.isin(("calibrate", "select"))], scope)
    one = one_native_view(stage_rows)
    rail = one.merge(earlier[[*KEY, "label"]], on=KEY, validate="one_to_one").dropna(subset=["label"])
    a, b = (rail.loc[rail.stage.eq(s)] for s in ("calibrate", "select"))
    assert a.mature.lt(CALIBRATION_CUT).all()
    assert b.t.ge(SELECTION_START).all() and b.mature.lt(REHEARSAL_CUT).all()
    assert set(a.t).isdisjoint(set(b.t))
    return a, b


def run_scope(raw, earlier, scope):
    possible = allowed(raw.loc[raw.stage.eq("fit")], scope)
    sample = cap_rows(one_native_view(possible))
    train = sample.merge(earlier[[*KEY, "label", "long", "short"]], on=KEY, validate="one_to_one").dropna(subset=["label"])
    assert train.mature.lt(FIT_CUT).all()
    oof, folds, models_by_year = earlier_forecasts(train, scope)
    meta = meta_fit(oof)
    final = component_fits(train)
    calibration, selection = early_gate(raw, earlier, scope)
    forecast_cal, _ = all_calls(calibration, final, meta)
    temps = {k: temperature_fit(p, calibration) for k, p in forecast_cal.items()}
    forecast_select, _ = all_calls(selection, final, meta)
    winner, ranking = select_single(selection, forecast_select, temps)
    detail = {
        "earlier_candidate_keys": len(sample), "label_supported_training_keys": len(train),
        "oof_keys": len(oof), "calibration_keys": len(calibration), "selection_keys": len(selection),
        "calibration_market_roster": sorted(calibration.market.unique()),
        "selection_market_roster": sorted(selection.market.unique()),
        "calibration_frames": [int(k) for k in sorted(calibration.frame.unique())],
        "selection_frames": [int(k) for k in sorted(selection.frame.unique())],
        "calibration_last_maturity": int(calibration.mature.max()), "selection_first_t": int(selection.t.min()),
        "selection_last_maturity": int(selection.mature.max()), "temperature": temps, "best_single": winner,
        "selection_three_class_brier": ranking, "model_footprint": meta["footprint"],
    }
    final_keys = [*KEY, "frame", "t", "mature", "oof_year", "latest_component_fit_maturity", "label",
                  *(f"oof_{a}_{k}" for a in FAMILIES for k in range(3))]
    table(f"OOF_{scope}.parquet", oof[list(dict.fromkeys(final_keys))])
    folds.append(fold_status(scope, train, "final", FIT_CUT, selection))
    model = {"oof_first_stage": models_by_year, "first_stage": final, "meta": meta, "temperature": temps,
             "best_single": winner, "scope": scope}
    print(scope, "final", detail["oof_keys"], winner, flush=True)
    return model, folds, detail


def call_frame(data, model):
    base_columns = [*KEY, "frame", "date", "date_id", "year", "stage", "fill", "exit", "mature", "feature_supported",
                    "last_source_start_minute", "archived_clock_seen", "trend", "remaining_range", "approach",
                    "volatility_scale", "prior_range_bps", "current_range_bps", "mid_decision"]
    f = data[base_columns].copy()
    seen = data.feature_supported.to_numpy().astype(bool)
    p, pay = all_calls(data.loc[seen], model["first_stage"], model["meta"], want_payoff=True)
    chosen = model["best_single"]
    for arm in ARMS:
        a = chosen if arm == "best_single" else arm
        probs = temp_scale(p[a], model["temperature"][a])
        values = pay[a]
        for j in range(3):
            col = np.full(len(f), np.nan)
            col[seen] = probs[:, j]
            f[f"{arm}_p{j}"] = col
        for j, side in enumerate(("long", "short")):
            col = np.full(len(f), np.nan)
            col[seen] = values[:, j]
            f[f"{arm}_{side}"] = col
    f["scope"] = model["scope"]
    assert f.last_source_start_minute.lt(f.t).all()
    return f


def call_file(market, regime):
    return f"CALLS_{market}_{regime}.parquet"


def register_fit():
    verify("REGISTRATION.json")
    seal("FIT_REGISTRATION.json", ("REGISTRATION.json", "fit_combinations.py", "score_combinations.py"),
         component_presets=BOOST, meta_logistic_C=STACK_C, direct_payoff_ridge_alpha=PAYOFF_ALPHA, forward_targets_read=0)


def run():
    verify("FIT_REGISTRATION.json")
    raw, early = [], []
    for market in MARKETS:
        verify(f"SOURCE_{market}.json")
        raw.append(pd.read_parquet(ROOT / f"PREFIX_{market}.parquet", use_threads=False))
        early.append(pd.read_parquet(ROOT / f"EARLIER_{market}.parquet", use_threads=False))
    roster, labels = pd.concat(raw, ignore_index=True), pd.concat(early, ignore_index=True)
    del raw, early
    assert labels.mature.lt(REHEARSAL_CUT).all()
    folds, models, details = [], {}, {}
    output = []
    for scope in SCOPES:
        model, stats, gate = run_scope(roster, labels, scope)
        models[scope] = model
        folds.extend(stats)
        details[scope] = gate
        output.append(f"OOF_{scope}.parquet")
    joblib.dump(models, ROOT / "MODELS.joblib", compress=3)
    table("FIRST_STAGE_CUTOFFS.csv", pd.DataFrame(folds))
    save("REHEARSAL.json", details)
    support = roster.loc[roster.stage.isin(("calibrate", "select", "forward"))]
    for scope in SCOPES:
        panel = held_evaluation(support) if scope == "held" else support
        for m, f in panel.groupby("market"):
            latest = pd.concat(
                [call_frame(a, models[scope]) for _, a in f.groupby("frame")], ignore_index=True
            )
            assert "label" not in latest and "entry_observed" not in latest
            name = call_file(m, scope)
            table(name, latest)
            output.append(name)
            print(scope, m, "issued roster rows", len(latest), flush=True)
    seal("FORECAST_LOCK.json", ("FIT_REGISTRATION.json", "MODELS.joblib", "FIRST_STAGE_CUTOFFS.csv", "REHEARSAL.json",
                                *(f"SOURCE_{m}.json" for m in MARKETS), *output),
         new_forward_outcome_joins=0, independent_2017_temperature_and_selection=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "register":
        register_fit()
    else:
        run()
