"""Freeze annual EURUSD predictions and score the four registered arms."""

from datetime import date, datetime, timezone
import json
import os
import sys
import warnings

for thread_setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_setting] = "1"

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge

from track_c_market import (ARMS, HERE, MIN, PairedMinutes, check_registration, day_start, digest, entry_labels,
                            iso, roster, save_csv, save_json, tracer)

YEARS = (2018, 2019, 2020, 2021)
Y = ["move", "long_net", "short_net"]
PRED = ["p_up", "move_hat", "long_hat", "short_hat"]


def read_csv(name):
    return pd.read_csv(HERE / name, float_precision="round_trip")


def check_files(record):
    if any(digest(HERE / name) != expected for name, expected in record.items()):
        raise ValueError("A frozen input or forecast digest differs")


def dated_receipt(name, record):
    path = HERE / name
    if path.exists():
        previous = json.loads(path.read_bytes())
        previous.pop("sealed_utc")
        if previous != record:
            raise ValueError(f"Record changed for {name}")
        return
    save_json(name, {**record, "sealed_utc": datetime.now(timezone.utc).isoformat()})


def fit_and_predict(train, test, columns):
    raw = train[columns].to_numpy()
    center, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale == 0] = 1
    x = (raw - center) / scale
    x_test = (test[columns].to_numpy() - center) / scale
    penalty = 0.02 * len(train)
    clf = LogisticRegression(C=1 / penalty, solver="lbfgs", tol=1e-10, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(x, train.up.astype(int))
    reg = Ridge(alpha=penalty, solver="svd").fit(x, train[Y].to_numpy())
    assert list(clf.classes_) == [0, 1]
    pred = np.column_stack([clf.predict_proba(x_test)[:, 1], reg.predict(x_test)])
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite forecast")
    model = {"columns": columns, "mean": center.tolist(), "sd": scale.tolist(),
             "logit_weights": clf.coef_[0].tolist(), "logit_intercept": float(clf.intercept_[0]),
             "logit_iterations": int(clf.n_iter_[0]), "ridge_targets": Y,
             "ridge_weights": reg.coef_.tolist(), "ridge_intercepts": reg.intercept_.tolist()}
    return pred, model


def forecasts():
    check_registration()
    code = {name: digest(HERE / name) for name in
            ("../REGISTRATION.json", "CHANGE.md", "PRECISION_PIN.json", "TRACER.json", "track_c_market.py", "first_comparison.py")}
    dated_receipt("IMPLEMENTATION_SEAL.json", {"files": code})
    tape = PairedMinutes()
    rows = []
    for t, year, hour in roster():
        state, features, _ = tape.features(t, hour)
        rows.append({"decision_ms": t, "year": year, "london_hour": hour, "state": state, **features})
    features = pd.DataFrame(rows)
    assert features.decision_ms.is_unique
    models, files, used_labels = {}, {}, {}
    for year in YEARS:
        start = day_start(date(year, 1, 1))
        past = features[(features.year < year) & features.state.eq("supported")]
        for t in past.decision_ms:
            if t not in used_labels:
                if t + 32 * MIN >= start:
                    raise ValueError("Unmatured training target")
                used_labels[t] = entry_labels(tape, t)
        labels = pd.DataFrame([used_labels[t] for t in past.decision_ms])
        train = past.merge(labels, on="decision_ms", validate="one_to_one").dropna(subset=["up", *Y])
        assert train.mature_ms.max() < start
        future = features[features.year.eq(year)].copy()
        ok = future.state.eq("supported")
        annual, arms = [], {}
        for arm, cols in ARMS.items():
            prediction, arms[arm] = fit_and_predict(train, future.loc[ok], cols)
            table = future[["decision_ms", "year", "london_hour", "state"]].copy()
            table["arm"] = arm
            table[PRED] = np.nan
            table.loc[ok, PRED] = prediction
            table["side"] = np.select(
                [(table.long_hat > 0) & (table.long_hat > table.short_hat),
                 (table.short_hat > 0) & (table.short_hat > table.long_hat)], [1, -1], default=0)
            annual.append(table)
        name = f"FORECASTS_{year}.csv"
        save_csv(name, pd.concat(annual, ignore_index=True))
        files[name] = digest(HERE / name)
        models[str(year)] = {"training_rows": len(train), "feature_supported_past": len(past),
                             "first_train_decision": iso(train.decision_ms.min()),
                             "latest_training_label_maturity": iso(train.mature_ms.max()),
                             "first_forward_decision": iso(future.decision_ms.min()), "arms": arms}
    save_json("FITS.json", models)
    dated_receipt("FORECAST_SEAL.json",
                  {"files": {**files, "FITS.json": digest(HERE / "FITS.json"),
                             "IMPLEMENTATION_SEAL.json": digest(HERE / "IMPLEMENTATION_SEAL.json")},
                   "scheduled_by_year": {str(k): int(v) for k, v in features.year.value_counts().sort_index().items()},
                   "source_row_groups": [tape.groups[0], tape.groups[-1]],
                   "max_physically_decoded_source_minute": iso(tape.max_decoded_ms),
                   "forward_labels_joined_in_prediction_stage": False})
    print("Sealed four annual forecast files", {y: models[str(y)]["training_rows"] for y in YEARS})


def metrics(scope, arm, rows):
    supported = rows.state.eq("supported")
    selected = rows.side.ne(0)
    priced = selected & rows.policy_net.notna()
    common = supported & rows.up.notna()
    f = rows[common]
    return {"period": scope, "arm": arm, "scheduled": len(rows), "feature_supported": int(supported.sum()),
            "forecast_graded": len(f), "up_moves": int(f.up.sum()), "ties": int(f.move.eq(0).sum()),
            "mean_p_up": f.p_up.mean(), "brier_up": (f.p_up - f.up).pow(2).mean(),
            "signed_move_mae_bps": (f.move_hat - f.move).abs().mean(),
            "long": int(rows.side.eq(1).sum()), "short": int(rows.side.eq(-1).sum()),
            "flat": int((~selected).sum()), "participation": selected.mean(),
            "witnessed_fills": int((selected & rows.entry_witness).sum()), "priced_trades": int(priced.sum()),
            "unresolved_orders": int((selected & ~priced).sum()),
            "sided_gross_bps_subtotal": rows.policy_gross.sum(),
            "fee_bps_subtotal": (rows.policy_gross - rows.policy_net).sum(),
            "known_net_bps_subtotal": rows.policy_net.sum(), "net_bps_per_opportunity": rows.policy_net.sum() / len(rows),
            "net_bps_per_priced_trade": rows.loc[priced, "policy_net"].mean()}


def paired_results(book):
    sides = book.pivot(index="decision_ms", columns="arm", values="side")
    payoffs = book.pivot(index="decision_ms", columns="arm", values="policy_net")
    numerator = pd.DataFrame({"fibonacci_absolute": payoffs.fibonacci})
    for other in ("price", "swing", "ordinary"):
        delta = payoffs.fibonacci - payoffs[other]
        numerator[f"fibonacci_minus_{other}"] = delta.mask(sides.fibonacci.eq(sides[other]), 0.0)
    stamps = pd.to_datetime(numerator.index, unit="ms", utc=True)
    all_results = []
    for period in [*YEARS, "all"]:
        subset = np.ones(len(numerator), dtype=bool) if period == "all" else stamps.year == period
        sub = numerator[subset]
        n = len(sub)
        for col in sub:
            all_results.append({"period": period, "comparison": col, "scheduled": n,
                                "unresolved_differences": int(sub[col].isna().sum()),
                                "known_bps_per_opportunity": sub[col].sum() / n})
    # Unresolved outcomes contribute only their known subtotal, and are disclosed separately.
    weekly = numerator.fillna(0).assign(scheduled=1).groupby(stamps.strftime("%G-%V")).sum()
    values = weekly.to_numpy()
    draws = np.random.default_rng(20261128).integers(0, len(values), size=(2000, len(values)))
    sums = values[draws].sum(axis=1)
    estimates = sums[:, :-1] / sums[:, -1, None]
    observed = numerator.sum().to_numpy() / len(numerator)
    margin = float(np.quantile(np.abs(estimates - observed).max(axis=1), 0.95))
    intervals = {}
    for i, name in enumerate(numerator):
        lo, hi = np.quantile(estimates[:, i], [.025, .975])
        intervals[name] = {"known_bps_per_opportunity": float(observed[i]),
                           "unresolved": int(numerator[name].isna().sum()),
                           "pointwise_95": [float(lo), float(hi)],
                           "simultaneous_95": [float(observed[i] - margin), float(observed[i] + margin)]}
    return pd.DataFrame(all_results), intervals, len(weekly)


def score():
    check_registration()
    seal = json.loads((HERE / "FORECAST_SEAL.json").read_bytes())
    check_files(seal["files"])
    check_files(json.loads((HERE / "IMPLEMENTATION_SEAL.json").read_bytes())["files"])
    forecasts = pd.concat([read_csv(f"FORECASTS_{y}.csv") for y in YEARS], ignore_index=True)
    tape = PairedMinutes()
    times = sorted(forecasts.decision_ms.unique().tolist())
    outcome = pd.DataFrame([entry_labels(tape, t) for t in times])
    save_csv("FORWARD_LABELS.csv", outcome)
    book = forecasts.merge(outcome, on="decision_ms", validate="many_to_one")
    assert len(book) == len(times) * len(ARMS)
    for name in ("net", "gross"):
        book[f"policy_{name}"] = np.select([book.side.eq(1), book.side.eq(-1)],
                                           [book[f"long_{name}"], book[f"short_{name}"]], default=0.0)
    records = [metrics(year, arm, rows) for (year, arm), rows in book.groupby(["year", "arm"])]
    records += [metrics("all", arm, rows) for arm, rows in book.groupby("arm")]
    results = pd.DataFrame(records)
    save_csv("SCORECARD.csv", results)
    pairs, intervals, weeks = paired_results(book)
    save_csv("PAIRED.csv", pairs)
    positive = int(((results.period != "all") & results.arm.eq("fibonacci") &
                    results.net_bps_per_opportunity.gt(0)).sum())
    passed = positive >= 3 and all(
        v["unresolved"] == 0 and v["simultaneous_95"][0] > 0 for v in intervals.values())
    states = forecasts[forecasts.arm.eq("price")].groupby(["year", "state"]).size()
    save_csv("COVERAGE.csv", states.rename("scheduled").reset_index())
    first = forecasts[(forecasts.arm == "fibonacci") & forecasts.state.eq("supported")].iloc[0]
    example = None
    for arm in ("fibonacci", "price"):
        for row in forecasts[(forecasts.arm == arm) & forecasts.side.ne(0)].itertuples():
            trace = tracer(tape, row.decision_ms, row.london_hour)
            if trace:
                example = {"arm": arm, "side": int(row.side),
                           "forecast": {key: float(getattr(row, key)) for key in PRED}, "path": trace}
                break
        if example:
            break
    save_json("FORWARD_CALL.json", {"first_supported_fibonacci": {"decision": iso(first.decision_ms),
              "side": int(first.side), **{key: float(first[key]) for key in PRED}},
              "first_witnessed_order": example})
    summary = {"market": "EURUSD", "clock_minutes": 5, "unit": "net basis points per scheduled opportunity",
               "distinct_scheduled_clocks": len(times), "distinct_iso_weeks": weeks,
               "first_forward": iso(times[0]), "last_forward": iso(times[-1]), "positive_fibonacci_years": positive,
               "intervals": intervals, "decision": "advance" if passed else "park this Fibonacci entry specification",
               "entry_threshold_tuned": False, "held_exit_fitted": False, "reserve_observations_decoded": 0}
    save_json("RESULT.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["forecast"]:
        forecasts()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise SystemExit("Use forecast or score")
