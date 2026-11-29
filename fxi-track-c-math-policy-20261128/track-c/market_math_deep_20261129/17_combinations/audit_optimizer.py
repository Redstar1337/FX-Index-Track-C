"""Numerical sensitivity on earlier OOF outcomes and unlabelled 2017 feature rows only."""

from build_combinations import COMPONENTS, KEY, MARKETS, ROOT, save, seal, table, verify
from fit_combinations import FAMILIES, SCOPES, STACK_C, allowed, component_calls, one_native_view, stack_variants, temp_scale, weights
from copy import deepcopy
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

NEW_CAP = 600


def diagnostics(model, x, y, w):
    prob = model.predict_proba(x)
    y_one_hot = np.eye(3)[y]
    q = (prob - y_one_hot) * w[:, None]
    score = -np.dot(w, np.log(prob[np.arange(len(y)), y].clip(1e-15))) / w.sum()
    objective = score + np.square(model.coef_).sum() / (2 * STACK_C * w.sum())
    grad = (q.T @ x + model.coef_ / STACK_C) / w.sum()
    max_grad = float(max(np.abs(grad).max(), np.abs(q.sum(axis=0) / w.sum()).max()))
    return float(objective), max_grad


def run():
    verify("FORECAST_LOCK.json")
    fields = list(dict.fromkeys([*KEY, "frame", "date_id", "stage", "feature_supported",
                                 *(name for cols in COMPONENTS.values() for name in cols)]))
    prefixes = pd.concat([
        pd.read_parquet(ROOT / f"PREFIX_{m}.parquet", columns=fields,
                        filters=[("stage", "in", ["fit", "calibrate", "select"])], use_threads=False)
        for m in MARKETS
    ], ignore_index=True)
    assert set(prefixes.stage.unique()) <= {"fit", "calibrate", "select"}
    locked = joblib.load(ROOT / "MODELS.joblib")
    results = []
    for scope in SCOPES:
        model = locked[scope]
        x = allowed(prefixes, scope)
        oof = pd.read_parquet(ROOT / f"OOF_{scope}.parquet", use_threads=False)
        fit = oof.merge(x.loc[x.stage.eq("fit")], on=[*KEY, "frame"], validate="one_to_one")
        p = {name: fit[[f"oof_{name}_{k}" for k in range(3)]].to_numpy() for name in FAMILIES}
        a = stack_variants(fit, p, model["meta"]["spec"])
        y = fit.label.to_numpy(int)
        w = weights(fit)
        early_gate = one_native_view(x.loc[x.stage.isin(("calibrate", "select"))])
        gate_matrix = stack_variants(early_gate, component_calls(early_gate, model["first_stage"]), model["meta"]["spec"])
        for name, mod in model["meta"]["p"].items():
            old_iter = int(mod.n_iter_[0])
            if old_iter < mod.max_iter:
                continue
            raw = a[name]
            start_obj, start_grad = diagnostics(mod, raw, y, w)
            improved = deepcopy(mod).set_params(max_iter=NEW_CAP, tol=1e-8, warm_start=True)
            with warnings.catch_warnings(record=True) as failure:
                warnings.simplefilter("always", ConvergenceWarning)
                improved.fit(raw, y, sample_weight=w)
            new_obj, new_grad = diagnostics(improved, raw, y, w)
            assert new_obj <= start_obj + 1e-9
            gate = gate_matrix[name]
            temp = model["temperature"][name]
            before = temp_scale(mod.predict_proba(gate), temp)
            after = temp_scale(improved.predict_proba(gate), temp)
            absolute = np.abs(after-before)
            rec = {
                "scope": scope, "arm": name, "sealed_iterations": old_iter, "extended_cap": NEW_CAP,
                "additional_iterations": int(improved.n_iter_[0]),
                "extended_solver_warning": any(issubclass(u.category, ConvergenceWarning) for u in failure),
                "earlier_oof_rows": len(fit), "held_2017_label_free_rows": len(early_gate),
                "frozen_objective": start_obj, "extended_objective": new_obj, "objective_reduction": start_obj - new_obj,
                "frozen_max_gradient": start_grad, "extended_max_gradient": new_grad,
                "largest_coefficient_shift": float(np.abs(improved.coef_ - mod.coef_).max()),
                "largest_intercept_shift": float(np.abs(improved.intercept_ - mod.intercept_).max()),
                "largest_calibrated_probability_shift": float(absolute.max()),
                "mean_calibrated_absolute_probability_shift": float(absolute.mean()),
                "argmax_changes": int(np.count_nonzero(np.argmax(before, axis=1) != np.argmax(after, axis=1))),
            }
            for stage in ("calibrate", "select"):
                mask = early_gate.stage.eq(stage).to_numpy()
                rec["max_abs_shift_" + stage] = float(absolute[mask].max())
            results.append(rec)
            print(scope, name, old_iter, int(improved.n_iter_[0]), float(absolute.max()), flush=True)
    report = pd.DataFrame(results)
    table("SOLVER_SENSITIVITY.csv", report)
    seal("SOLVER_SENSITIVITY.json", ("audit_optimizer.py", "SOLVER_SENSITIVITY.csv", "FORECAST_LOCK.json"),
         score_outputs_changed=False, OOF_objective_only=True, development_features_read=0, rehearsal_outcomes_read=0,
         max_probability_shift=float(report.largest_calibrated_probability_shift.max()),
         capped_heads=int(len(report)), max_objective_reduction=float(report.objective_reduction.max()))


if __name__ == "__main__":
    run()
