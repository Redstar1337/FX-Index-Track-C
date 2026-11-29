"""Compare fixed Shopster action-value estimators on the bounded development sample."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gzip
import json
from pathlib import Path
from platform import python_version
import warnings

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from .shopster_action_books import evaluate
from .shopster_action_states import FLAT_FEATURES, HELD_FEATURES
from .shopster_action_study import ENGINE, FLAT_CONTRASTS, HELD_CONTRASTS, source_files
from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _digest, _write
from .shopster_drive_minutes import CALIBRATION, EVALUATION
from .shopster_multiframe import ANCHOR_FEATURES, CONTEXT_FEATURES, SESSIONS
from .shopster_pilot_ticks import utc
from .shopster_tick_pilot import _json


SEEDS = (7, 19, 43)
MENUS = ("anchor", "context")
ESTIMATORS = ("EN_A", "HGB_A")
TARGETS = {"flat": FLAT_CONTRASTS, "held": HELD_CONTRASTS}
STATE_FEATURES = {"flat": FLAT_FEATURES, "held": HELD_FEATURES}


def _columns(kind, frame):
    names = (*ANCHOR_FEATURES, *STATE_FEATURES[kind])
    context = tuple((str(cadence), name) for cadence in SIGNAL_FRAMES if cadence != frame
                    for name in CONTEXT_FEATURES)
    return (*names, *(f"{cadence}m_{name}" for cadence, name in context)), context


def _load(path, kind, count):
    rows, values, numerics = [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            frame = row["frame"]
            names, others = _columns(kind, frame)
            blocks, state = row.pop("blocks"), row.pop("features")
            anchor_values = [blocks[str(frame)]["values"][name] for name in ANCHOR_FEATURES]
            state_values = [state[name] for name in STATE_FEATURES[kind]]
            context_values = [blocks[cadence]["values"][name] for cadence, name in others]
            numeric = np.array([*anchor_values, *state_values, *context_values], dtype=float)
            if len(numeric) != len(names) or np.any(np.isinf(numeric)) or row["local_session"] not in SESSIONS:
                raise ValueError("Invalid feature values")
            if row["week"] not in (*CALIBRATION, *EVALUATION) or row["pair"] not in SYMBOLS:
                raise ValueError("Action evidence lies outside the bounded comparison")
            row["source_row"] = index
            rows.append(row)
            numerics.append(numeric)
            values.append([int(row["local_session"] == name) for name in SESSIONS])
    if len(rows) != count:
        raise ValueError("Action source row count differs from its receipt")
    return rows, np.asarray(numerics), np.asarray(values, dtype=float)


def _weights(rows, indices):
    support = Counter(rows[index]["parent"] for index in indices)
    return np.array([1 / support[rows[index]["parent"]] for index in indices]), len(support)


def _metrics(y, predicted, rows, indices):
    weights, parents = _weights(rows, indices)
    error = np.abs(y[indices] - predicted[indices])
    return {
        "rows": len(indices), "parents": parents,
        "weighted_mae_r": float(np.average(error, weights=weights)) if parents else None,
        "median_absolute_error_r": float(np.median(error)) if parents else None,
    }


def _elastic_net(numeric, one_hot, train, y, weights):
    observed = ~np.isnan(numeric)
    supported = np.any(observed[train], axis=0)
    observed = observed & supported
    medians = np.zeros(numeric.shape[1])
    medians[supported] = np.nanmedian(numeric[train][:, supported], axis=0)
    filled = np.where(observed, numeric, medians)
    mean = np.average(filled[train], axis=0, weights=weights)
    centered = filled - mean
    # Direct squared deviations stay nonnegative for nearly constant features and tiny folds.
    scale = np.sqrt(np.average(centered[train] ** 2, axis=0, weights=weights))
    scale[(scale == 0) | (np.ptp(filled[train], axis=0) == 0)] = 1
    x = np.column_stack((centered / scale, observed.astype(float), one_hot))
    model = ElasticNet(alpha=.001, l1_ratio=.5, selection="cyclic", fit_intercept=True, max_iter=10000, tol=1e-7)
    with warnings.catch_warnings(record=True) as reported:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x[train], y[train], sample_weight=weights)
    failures = [str(warning.message) for warning in reported if issubclass(warning.category, ConvergenceWarning)]
    return (model.predict(x) if not failures else None), {
        "params": model.get_params(), "impute_medians": medians.tolist(),
        "train_supported": supported.tolist(), "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(), "iterations": int(model.n_iter_), "convergence_warnings": failures,
    }


def _boosted(numeric, one_hot, train, y, weights):
    x = np.column_stack((numeric, one_hot))
    predictions, params = [], []
    for seed in SEEDS:
        model = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=100, max_depth=3, max_leaf_nodes=7,
            min_samples_leaf=20, learning_rate=.03, l2_regularization=1, early_stopping=False, random_state=seed,
        )
        model.fit(x[train], y[train], sample_weight=weights)
        predictions.append(model.predict(x))
        params.append(model.get_params())
    return np.mean(predictions, axis=0), {"params_in_seed_order": params}


def _label_arrays(rows, target, cutoff):
    y, fit, score = [], [], []
    for index, row in enumerate(rows):
        value = row["contrasts"][target]
        observed = value["net_r"]
        y.append(observed if observed is not None else np.nan)
        if row["activation"] > row["decision"]:
            raise ValueError("A decision precedes its own parent activation")
        if observed is None or row["scenario"] != "base":
            continue
        matured = datetime.fromisoformat(value["mature_at"])
        decision = datetime.fromisoformat(row["decision"])
        if not np.isfinite(observed) or matured < decision:
            raise ValueError("Invalid target time or value")
        if row["week"] in CALIBRATION and decision < cutoff and matured < cutoff:
            fit.append(index)
        elif row["week"] in EVALUATION and decision >= cutoff:
            score.append(index)
    return np.array(y), np.array(fit, dtype=int), np.array(score, dtype=int)


def _fit_frame(kind, frame, rows, numeric, one_hot, matrix, predictions, scores, out, cutoff):
    indices = np.flatnonzero([row["frame"] == frame for row in rows])
    local = [rows[index] for index in indices]
    source_rows = np.array([row["source_row"] for row in local])
    x, sessions = numeric[indices], one_hot[indices]
    names, _ = _columns(kind, frame)
    file = out / f"{kind}-{frame}m.npz"
    arrays = {"source_rows": source_rows, "numeric": x, "numeric_names": names,
              "session": sessions, "session_names": SESSIONS}
    for target in TARGETS[kind]:
        y, train, forward = _label_arrays(local, target, cutoff)
        weights, parents = _weights(local, train)
        train_mean = float(np.average(y[train], weights=weights)) if parents else 0.0
        mean_scores = np.full(len(indices), train_mean)
        arrays.update({f"{target}_y": y, f"{target}_train": train, f"{target}_forward": forward,
                       f"{target}_train_weights": weights})
        predictions["train_mean"][target][indices] = mean_scores
        choosers = {"train_mean": (mean_scores, {"training_mean": train_mean if parents else None})}
        for menu in MENUS:
            width = len(ANCHOR_FEATURES) + len(STATE_FEATURES[kind]) if menu == "anchor" else len(names)
            for estimator, fit in (("EN_A", _elastic_net), ("HGB_A", _boosted)):
                ident = f"{menu}/{estimator}"
                if parents:
                    predicted, details = fit(x[:, :width], sessions, train, y, weights)
                    details["status"] = "fitted" if predicted is not None else "did_not_converge"
                else:
                    predicted = None
                    details = {"status": "no_mature_training_pairs"}
                details["numeric_predictors"] = names[:width]
                details["fit_counts"] = (1 if estimator == "EN_A" else len(SEEDS)) if parents else 0
                if predicted is None:
                    predicted = np.full(len(indices), np.nan)
                predictions[ident][target][indices] = predicted
                choosers[ident] = predicted, details
                arrays[f"{target}_{menu}_{estimator}"] = predicted
        for ident, (predicted, details) in choosers.items():
            available = details.get("status", "fitted") == "fitted"
            if available and not np.isfinite(predicted).all():
                raise ValueError("Nonfinite model predictions")
            metrics = ({pair: _metrics(y, predicted, local, [i for i in forward if local[i]["pair"] == pair])
                        for pair in SYMBOLS} if available else None)
            scores[f"{kind}/{frame}/{target}/{ident}"] = {
                **details, "train_rows": len(train), "train_parents": parents,
                "forward": _metrics(y, predicted, local, forward) if available else None, "by_market": metrics,
                "forward_distinct_predictions": len(np.unique(predicted[forward])) if available else None,
            }
    np.savez_compressed(file, **arrays)
    matrix[f"{kind}/{frame}"] = {"file": file.name, "sha256": _digest(file), "rows": len(indices)}


def _runnable(scores, models):
    needed = {"flat": ("enter_skip", "wait_skip"), "held": ("reduce_hold", "close_hold")}
    return {kind: {
        (frame, ident) for frame in SIGNAL_FRAMES for ident in models[kind]
        if all(scores[f"{kind}/{frame}/{target}/{ident}"]["train_parents"] > 0
               and scores[f"{kind}/{frame}/{target}/{ident}"].get("status", "fitted") == "fitted"
               for target in targets)
    } for kind, targets in needed.items()}


def run(actions, out):
    receipt = actions / "ACTIONS.json"
    upstream = json.loads(receipt.read_text(encoding="utf-8"))
    if (upstream["engine"] != ENGINE or upstream["sources"] != source_files()
            or upstream["fit_weeks"] != list(CALIBRATION) or upstream["forward_weeks"] != list(EVALUATION)):
        raise ValueError("Model input does not bind the verified action source and study weeks")
    sources = {name: _digest(Path(__file__).with_name(f"{name}.py"))
               for name in ("shopster_learning", "shopster_action_books")}
    inputs = _digest(receipt), upstream["files"]
    out.mkdir(parents=True, exist_ok=False)
    matrix, predictions, scores, sources_rows = {}, {}, {}, {}
    cutoff = utc(EVALUATION[0])
    for kind, targets in TARGETS.items():
        path = actions / f"{kind}.jsonl.gz"
        expected = inputs[1][kind]
        if _digest(path) != expected["sha256"]:
            raise ValueError("An action source differs from its verified hash")
        rows, numeric, sessions = _load(path, kind, expected["rows"])
        sources_rows[kind] = rows
        model_ids = ("train_mean", *(f"{menu}/{model}" for menu in MENUS for model in ESTIMATORS))
        predictions[kind] = {ident: {target: np.zeros(len(rows)) for target in targets} for ident in model_ids}
        for frame in SIGNAL_FRAMES:
            print(f"Fitting {kind} action comparisons for {frame}m", flush=True)
            with threadpool_limits(limits=2):
                _fit_frame(kind, frame, rows, numeric, sessions, matrix, predictions[kind], scores, out, cutoff)
        if _digest(path) != expected["sha256"]:
            raise ValueError("Action source changed during fit")

    path = out / "booked.jsonl.gz"
    runnable = _runnable(scores, predictions)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as stream:
        books = evaluate(sources_rows["flat"], sources_rows["held"], EVALUATION,
                         predictions["flat"], predictions["held"], runnable, lambda row: _write(stream, row))
    if upstream["sources"] != source_files() or _digest(receipt) != inputs[0] or any(
        _digest(Path(__file__).with_name(f"{name}.py")) != digest for name, digest in sources.items()
    ):
        raise ValueError("Model study inputs changed while open")
    result = {
        "scope": "bounded development diagnostic",
        "action_receipt_sha256": inputs[0], "action_ledgers": inputs[1],
        "sources": sources, "train_weeks": CALIBRATION, "forward_weeks": EVALUATION, "fit_cutoff": cutoff.isoformat(),
        "libraries": {"python": python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "menus": MENUS, "models": ESTIMATORS,
        "matrices": matrix, "trial_receipts": scores,
        "booked_variants": {kind: sorted(variants) for kind, variants in runnable.items()},
        "standalone_targets": TARGETS, "book_ledger_sha256": _digest(path), "books": books,
        "book_scope": "one market and anchor at a time, independently flat at each sampled week's start",
        "policy": "first flat action with strict wait continuation, or first held intervention under strict entry",
        "drawdown": "realized cash on resolved paths only. FX stress surcharge applied at closed path maturity",
    }
    _json(out / "MODELS.json", result)
    print(f"Saved {len(scores)} fit and control receipts and {len(books)} weekly book comparisons", flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--actions", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.actions, args.out)


if __name__ == "__main__":
    main()
