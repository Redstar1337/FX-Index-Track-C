"""Fit absolute-net Shopster Alpha diagnostics on the sealed response roster."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
from math import isfinite
from pathlib import Path
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from .shopster_development import BEGIN, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _digest
from .shopster_learning import _boosted, _elastic_net
from .shopster_multiframe import SESSIONS
from .shopster_nq_development import read_rows
from .shopster_pooling_data import training_weights
from .shopster_pooling_features import COHORT, COLUMNS, FEATURE_ENGINE, SINK, baseline_cell, feature_sources


ENGINE = "shopster_absolute_alpha_v1"
SCORED_YEARS = (2018, 2019, 2020, 2021)
ESTIMATORS = {"EN_A": _elastic_net, "HGB_A": _boosted}
UNKNOWN_STATUS = {"CENSORED", "UNSUPPORTED"}
OBSERVED_STATUS = {"CASH", "CLOSED"}
COST_FEATURE = "round_trip_cost_over_risk"
SESSION_WIDTH = len(SESSIONS)
NUMERIC_WIDTH = len(COLUMNS) - SESSION_WIDTH

SCHEMES = {
    "per_market": {pair: (pair,) for pair in SYMBOLS},
    "asset_class": {"FX": SYMBOLS[:2], "INDEX": SYMBOLS[2:]},
    "all_market": {"ALL": SYMBOLS},
}


def _utc(value):
    clock = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if clock.tzinfo is None or clock.utcoffset() is None:
        raise ValueError("Shopster clocks must include an explicit timezone")
    return clock.astimezone(timezone.utc)


def _ms(clock):
    return round(_utc(clock).timestamp() * 1_000)


def _year_open(year):
    return datetime(year, 1, 1, tzinfo=timezone.utc)


def native_base_label(path, decision):
    """Return only an observed base-path payoff; never read a modeled-stop label."""
    if not isinstance(path, dict):
        raise ValueError("The sealed base outcome is missing")
    status = path.get("status")
    if status in OBSERVED_STATUS:
        value = path.get("net_r")
        if value is None or not isfinite(float(value)):
            raise ValueError("An observed native payoff is missing or nonfinite")
        value = float(value)
        mature_at = _utc(path.get("mature_at"))
        decision_at = _utc(decision)
        if not decision_at <= mature_at < VALIDATION:
            raise ValueError("The observed native payoff is outside its decision/development clocks")
        if status == "CASH" and (path.get("opened") is not False or value != 0.0):
            raise ValueError("A zero no-fill target requires a proven unfilled CASH outcome")
        if status == "CLOSED" and path.get("opened") is not True:
            raise ValueError("A closed native payoff requires a confirmed opening")
        return value, mature_at.isoformat(), status
    if status in UNKNOWN_STATUS:
        if path.get("net_r") is not None:
            raise ValueError("An unresolved base outcome cannot carry an observed native payoff")
        return None, None, status
    raise ValueError(f"Unsupported native base outcome status: {status!r}")


def fold_masks(rows, score_year):
    """Return train, calibration, matured-calibration, and score masks for one fold."""
    if score_year not in SCORED_YEARS:
        raise ValueError("The Alpha score year must be one of 2018–2021")
    calibration_year = score_year - 1
    calibration_open = _year_open(calibration_year)
    score_open = _year_open(score_year)
    train, calibration, calibration_matured, score = [], [], [], []
    for row in rows:
        decision = row.get("_decision_dt") or _utc(row["decision"])
        activation = row.get("_activation_dt") or _utc(row["activation"])
        mature = row.get("_mature_dt")
        if mature is None and row.get("mature_at") is not None:
            mature = _utc(row["mature_at"])
        observed = row.get("native_net_r") is not None
        train_row = bool(observed and decision < calibration_open and activation < calibration_open
                         and mature is not None and mature < calibration_open)
        calibration_row = decision.year == calibration_year
        calibration_label = bool(calibration_row and observed and mature is not None and mature < score_open)
        score_row = decision.year == score_year
        train.append(train_row)
        calibration.append(calibration_row)
        calibration_matured.append(calibration_label)
        score.append(score_row)
    return tuple(np.asarray(mask, dtype=bool) for mask in (train, calibration, calibration_matured, score))


def _calibration_offset(rows, matured_mask, predictions, market_codes, members):
    """Equal-market mean of per-market residual means with complete member support."""
    residual_means = {}
    indices_by_market = {
        code: np.flatnonzero(matured_mask & (market_codes == code)) for code in members
    }
    counts = {SYMBOLS[code]: int(len(indices)) for code, indices in indices_by_market.items()}
    if any(count == 0 for count in counts.values()):
        return None, {"supported": False, "rows_by_market": counts, "residual_mean_by_market": residual_means}
    for code in members:
        indices = indices_by_market[code]
        residuals = np.asarray([float(rows[index]["native_net_r"]) - float(predictions[index])
                                for index in indices], dtype=float)
        if not np.isfinite(residuals).all():
            raise ValueError("A matured calibration residual is nonfinite")
        residual_means[SYMBOLS[code]] = float(np.mean(residuals))
    offset = float(np.mean(list(residual_means.values())))
    return offset, {"supported": True, "rows_by_market": counts, "residual_mean_by_market": residual_means}


def _parent_hash(parent):
    return int.from_bytes(sha256(f"shopster-market-pooling-v1/{parent}".encode()).digest()[:8], "big")


def _cost_control(rows, score_year, market_codes, cost_scores, parent_hashes):
    _, calibration, _, score = fold_masks(rows, score_year)
    selected = np.zeros(len(rows), dtype=bool)
    audit = {}
    for code, pair in enumerate(SYMBOLS):
        past = np.flatnonzero(calibration & (market_codes == code) & np.isfinite(cost_scores))
        forward = np.flatnonzero(score & (market_codes == code) & np.isfinite(cost_scores))
        keep = len(past) // 2
        details = {
            "prior_year_rows": int(len(past)), "kept_in_prior_year": int(keep),
            "score_rows_with_cost": int(len(forward)), "supported": bool(keep and len(forward)),
            "selection_rule": "lowest decision-time round-trip cost/risk; prior-year top half; stable parent-hash ties",
        }
        if keep and len(forward):
            order = np.lexsort((parent_hashes[past], -cost_scores[past]))
            last = past[order[keep - 1]]
            cutoff_score, cutoff_hash = cost_scores[last], parent_hashes[last]
            selected[forward] = ((cost_scores[forward] > cutoff_score)
                                 | ((cost_scores[forward] == cutoff_score) & (parent_hashes[forward] <= cutoff_hash)))
            details.update({"score_cutoff": float(cutoff_score), "tie_hash_cutoff": int(cutoff_hash)})
        else:
            details["abstention_reason"] = "no_prior_year_cost_support"
        audit[pair] = details
    return selected, audit


def _validate_row(source, frame):
    if not isinstance(source, dict):
        raise ValueError("An Alpha opportunity must be a mapping")
    pair = source.get("market", source.get("pair"))
    if pair not in SYMBOLS or int(source.get("frame", frame)) != frame:
        raise ValueError("An Alpha opportunity has an unsupported market or frame")
    if source.get("cohort") != COHORT:
        raise ValueError("Alpha input must explicitly bind the sealed London-or-New-York cohort")
    parent = source.get("parent")
    if not isinstance(parent, str) or not parent:
        raise ValueError("An Alpha opportunity needs its sealed parent identity")
    activation = _utc(source["activation"])
    decision = _utc(source["decision"])
    available = _utc(source.get("available", source["decision"]))
    if decision.year > 2021 or activation.year > 2021:
        raise ValueError("Alpha inputs must stop before 2022")
    if not BEGIN <= activation <= available == decision < VALIDATION:
        raise ValueError("An Alpha decision is outside its sealed feature clock")
    risk = float(source["risk_usd"])
    if not isfinite(risk) or risk <= 0:
        raise ValueError("An Alpha opportunity needs positive finite initial risk")
    raw_features = source.get("features")
    if not isinstance(raw_features, (list, tuple)) or len(raw_features) != len(COLUMNS):
        raise ValueError("An Alpha opportunity does not match the sealed ordered feature list")
    features = np.asarray([np.nan if value is None else float(value) for value in raw_features], dtype=float)
    if np.isinf(features).any():
        raise ValueError("An Alpha feature is infinite")
    session = features[-SESSION_WIDTH:]
    if (not np.isfinite(session).all() or not np.isin(session, (0.0, 1.0)).all()
            or float(session.sum()) != 1.0):
        raise ValueError("The sealed feature row lacks exactly one decision-time session")
    value = source.get("native_net_r")
    status = source.get("label_status")
    mature_at = source.get("mature_at")
    if value is None:
        if status not in UNKNOWN_STATUS or mature_at is not None:
            raise ValueError("An unresolved outcome must remain absent from fitting")
        mature = None
    else:
        value = float(value)
        if not isfinite(value) or status not in OBSERVED_STATUS or mature_at is None:
            raise ValueError("A fitted native target needs a finite observed payoff and maturity clock")
        mature = _utc(mature_at)
        if not decision <= mature < VALIDATION:
            raise ValueError("A native target maturity is outside the development clock")
        if status == "CASH" and (source.get("opened") is not False or value != 0.0):
            raise ValueError("A zero no-fill target requires a proven unfilled CASH outcome")
        if status == "CLOSED" and source.get("opened") is not True:
            raise ValueError("A closed native payoff requires a confirmed opening")
    row = dict(source)
    row.update({
        "market": pair, "frame": frame, "parent": parent,
        "activation": activation.isoformat(), "decision": decision.isoformat(), "available": available.isoformat(),
        "features": features.tolist(), "native_net_r": value, "mature_at": mature.isoformat() if mature else None,
        "label_status": status, "risk_usd": risk,
        "_market_code": SYMBOLS.index(pair), "_activation_dt": activation, "_decision_dt": decision,
        "_mature_dt": mature, "_features_array": features,
    })
    return row


def _validate_rows(rows, frame):
    if frame not in SIGNAL_FRAMES:
        raise ValueError("The requested frame is outside the sealed feature grid")
    if not rows:
        raise ValueError("The Alpha stage needs a nonempty opportunity roster")
    normalized, seen = [], set()
    for source in rows:
        row = _validate_row(source, frame)
        if row["parent"] in seen:
            raise ValueError("A parent appears more than once in one frame")
        seen.add(row["parent"])
        normalized.append(row)
    return normalized


def fit_opportunities(rows, frame, *, years=SCORED_YEARS, emit=None, fitters=None):
    """Fit the fold models and stream parent+frame forecasts to an optional sink."""
    years = tuple(years)
    if not years or tuple(sorted(set(years))) != years or any(year not in SCORED_YEARS for year in years):
        raise ValueError("Requested score years must be an ordered subset of 2018–2021")
    normalized = _validate_rows(rows, frame)
    fitters = ESTIMATORS if fitters is None else dict(fitters)
    if tuple(fitters) != tuple(ESTIMATORS):
        raise ValueError("The compact preset order is locked to EN_A then HGB_A")

    markets = np.asarray([row["_market_code"] for row in normalized], dtype=int)
    decision_ms = np.asarray([_ms(row["_decision_dt"]) for row in normalized], dtype=np.int64)
    maturity_ms = np.asarray([_ms(row["_mature_dt"]) if row["_mature_dt"] else 0 for row in normalized], dtype=np.int64)
    labels = np.asarray([np.nan if row["native_net_r"] is None else row["native_net_r"] for row in normalized], dtype=float)
    features = np.asarray([row["_features_array"] for row in normalized], dtype=float)
    numeric, one_hot = features[:, :NUMERIC_WIDTH], features[:, NUMERIC_WIDTH:]
    if one_hot.shape[1] != SESSION_WIDTH or features.shape[1] != len(COLUMNS):
        raise ValueError("The decision feature matrix no longer matches its sealed schema")
    parent_hashes = np.asarray([_parent_hash(row["parent"]) for row in normalized], dtype=np.uint64)
    if len(np.unique(parent_hashes)) != len(parent_hashes):
        raise ValueError("The stable decision tie key is not unique")
    cost_index = COLUMNS.index(COST_FEATURE)
    cost_scores = -features[:, cost_index]
    forecast_count = 0
    forecasts = []
    fold_audit = []
    support_audit = []

    def send(record):
        nonlocal forecast_count
        forecast_count += 1
        if emit is None:
            forecasts.append(record)
        else:
            emit(record)

    for year in years:
        train_mask, calibration_mask, calibration_matured_mask, score_mask = fold_masks(normalized, year)
        cost_selected, cost_audit = _cost_control(normalized, year, markets, cost_scores, parent_hashes)
        for pair, code in zip(SYMBOLS, range(len(SYMBOLS)), strict=True):
            indices = np.flatnonzero(score_mask & (markets == code))
            if len(indices):
                observed = int(np.isfinite(labels[indices]).sum())
                support_audit.append({
                    "market": pair, "score_year": year, "cohort": COHORT,
                    "opportunities": int(len(indices)), "observed_native_labels": observed,
                    "unresolved_labels": int(len(indices) - observed),
                    "observed_zero_native_labels": int(np.count_nonzero(labels[indices] == 0.0)),
                    "activation_year_crossing_opportunities": int(sum(
                        normalized[index]["_activation_dt"].year < normalized[index]["_decision_dt"].year
                        for index in indices)),
                })

        for scheme, groups in SCHEMES.items():
            for group_name, members in groups.items():
                member_codes = tuple(SYMBOLS.index(pair) for pair in members)
                in_group = np.isin(markets, member_codes)
                train_indices = np.flatnonzero(train_mask & in_group)
                score_indices = np.flatnonzero(score_mask & in_group)
                if not len(score_indices):
                    continue
                train_counts = {pair: int(np.count_nonzero(markets[train_indices] == code))
                                for pair, code in zip(members, member_codes, strict=True)}
                calibration_crossings = {
                    pair: int(sum(normalized[index]["_activation_dt"].year < normalized[index]["_decision_dt"].year
                                  for index in np.flatnonzero(calibration_mask & (markets == code))))
                    for pair, code in zip(members, member_codes, strict=True)}
                score_crossings = {
                    pair: int(sum(normalized[index]["_activation_dt"].year < normalized[index]["_decision_dt"].year
                                  for index in score_indices if markets[index] == code))
                    for pair, code in zip(members, member_codes, strict=True)}
                train_supported = all(train_counts.values())
                if train_supported:
                    weights = training_weights(train_indices, markets, decision_ms, maturity_ms)
                    if len(weights) != len(train_indices) or not np.isfinite(weights).all() or np.any(weights <= 0):
                        raise ValueError("Equal-market overlap weights are invalid")
                else:
                    weights = None

                for estimator, fitter in fitters.items():
                    record = {
                        "scheme": scheme, "model_group": group_name, "members": list(members),
                        "score_year": year, "estimator": estimator,
                        "target": "observed_native_base_net_r", "target_transform": "identity",
                        "calibration_method": "equal-market mean of per-market mean residuals",
                        "training_cutoff_exclusive": _year_open(year - 1).isoformat(),
                        "calibration_year_open": _year_open(year - 1).isoformat(),
                        "score_year_open": _year_open(year).isoformat(),
                        "training_rows": int(len(train_indices)), "training_rows_by_market": train_counts,
                        "training_year_crossings_by_market": {
                            pair: int(sum(normalized[index]["_activation_dt"].year < normalized[index]["_decision_dt"].year
                                          for index in train_indices if markets[index] == code))
                            for pair, code in zip(members, member_codes, strict=True)},
                        "calibration_opportunities_by_market": {
                            pair: int(np.count_nonzero(calibration_mask & (markets == code)))
                            for pair, code in zip(members, member_codes, strict=True)},
                        "calibration_year_crossings_by_market": calibration_crossings,
                        "score_year_crossings_by_market": score_crossings,
                        "legacy_activation_year_split_exclusions_by_market": {
                            pair: {"calibration": calibration_crossings[pair], "score": score_crossings[pair],
                                   "total": calibration_crossings[pair] + score_crossings[pair]}
                            for pair in members},
                    }
                    raw_predictions = None
                    if not train_supported:
                        status = "unsupported_training_labels"
                        details = {"status": status, "fit_counts": 0}
                    else:
                        predicted, details = fitter(numeric, one_hot, train_indices, labels, weights)
                        if predicted is None:
                            status = "did_not_converge"
                        else:
                            raw_predictions = np.asarray(predicted, dtype=float)
                            if raw_predictions.shape != (len(normalized),) or np.isinf(raw_predictions).any():
                                raise ValueError("A compact estimator returned an invalid prediction array")
                            status = "fit"
                    cal_labels = calibration_matured_mask & in_group
                    cal_label_counts = {
                        pair: int(np.count_nonzero(calibration_matured_mask & (markets == code)))
                        for pair, code in zip(members, member_codes, strict=True)}
                    if status == "fit":
                        offset, cal_support = _calibration_offset(
                            normalized, cal_labels, raw_predictions, markets, member_codes)
                    else:
                        offset = None
                        cal_support = {
                            "supported": False,
                            "rows_by_market": cal_label_counts,
                            "residual_mean_by_market": {},
                        }
                    calibration_indices = np.flatnonzero(calibration_mask & in_group)
                    per_market_cal = {}
                    for pair, code in zip(members, member_codes, strict=True):
                        selected = calibration_matured_mask & (markets == code)
                        idx = np.flatnonzero(selected)
                        per_market_cal[pair] = {
                            "matured_rows": int(len(idx)),
                            "latest_maturity": (max(normalized[index]["mature_at"] for index in idx) if len(idx) else None),
                        }
                    record.update({
                        "status": status, "fit_details": details,
                        "latest_training_maturity": (max(normalized[index]["mature_at"] for index in train_indices)
                                                      if len(train_indices) else None),
                        "latest_training_maturity_by_market": {
                            pair: (max(normalized[index]["mature_at"] for index in train_indices
                                       if markets[index] == code)
                                   if np.any(markets[train_indices] == code) else None)
                            for pair, code in zip(members, member_codes, strict=True)},
                        "latest_training_decision_by_market": {
                            pair: (max(normalized[index]["decision"] for index in train_indices
                                       if markets[index] == code)
                                   if np.any(markets[train_indices] == code) else None)
                            for pair, code in zip(members, member_codes, strict=True)},
                        "calibration_rows": int(len(calibration_indices)),
                        "calibration_labels_matured_before_score_year": cal_support["rows_by_market"],
                        "calibration_latest_maturity": per_market_cal,
                        "calibration_residual_mean_by_market": cal_support["residual_mean_by_market"],
                        "calibration_offset_r": offset,
                        "calibration_supported": bool(offset is not None),
                        "score_opportunities": int(len(score_indices)),
                        "evaluation_support_by_market": {},
                        "known_label_mae_r_by_market": {},
                    })
                    for pair, code in zip(members, member_codes, strict=True):
                        idx = score_indices[markets[score_indices] == code]
                        known = idx[np.isfinite(labels[idx])]
                        calibrated = (raw_predictions[known] + offset
                                      if raw_predictions is not None and offset is not None else np.asarray([], dtype=float))
                        record["evaluation_support_by_market"][pair] = {
                            "opportunities": int(len(idx)), "observed_native_labels": int(len(known)),
                            "unresolved_labels": int(len(idx) - len(known)),
                            "observed_zero_native_labels": int(np.count_nonzero(labels[known] == 0.0)),
                            "activation_year_crossing_opportunities": int(sum(
                                normalized[index]["_activation_dt"].year < normalized[index]["_decision_dt"].year
                                for index in idx)),
                        }
                        record["known_label_mae_r_by_market"][pair] = (
                            float(np.mean(np.abs(labels[known] - calibrated)))
                            if len(known) and offset is not None and len(calibrated) == len(known) else None)

                    fold_audit.append(record)
                    for index in score_indices:
                        raw = (float(raw_predictions[index])
                               if raw_predictions is not None and np.isfinite(raw_predictions[index]) else None)
                        net = float(raw + offset) if raw is not None and offset is not None else None
                        admissible = bool(net is not None and net > 0.0)
                        reason = None
                        if raw_predictions is None:
                            reason = status
                        elif offset is None:
                            reason = "unsupported_matured_calibration_labels"
                        elif raw is None:
                            reason = "unsupported_prediction"
                        elif net <= 0.0:
                            reason = "nonpositive_calibrated_net_prediction"
                        cost_value = float(cost_scores[index]) if np.isfinite(cost_scores[index]) else None
                        prior_cost_supported = bool(cost_audit[normalized[index]["market"]]["supported"])
                        cost_supported = bool(prior_cost_supported and cost_value is not None)
                        send({
                            "market": normalized[index]["market"], "parent": normalized[index]["parent"],
                            "frame": frame, "activation": normalized[index]["activation"],
                            "decision": normalized[index]["decision"],
                            "activation_year": normalized[index]["_activation_dt"].year, "score_year": year,
                            "cohort": COHORT, "model_scope": scheme, "model_group": group_name,
                            "model_members": list(members), "estimator": estimator, "model_status": status,
                            "raw_prediction_net_r": raw, "calibration_offset_r": offset,
                            "calibrated_prediction_net_r": net, "admissible": admissible,
                            "abstention_reason": reason,
                            "calibration_rows_by_market": cal_support["rows_by_market"],
                            "calibration_supported": bool(offset is not None),
                            "decision_time_cost_score": cost_value,
                            "cost_control_supported": cost_supported,
                            "cost_control_selected": bool(cost_supported and cost_selected[index]),
                            "cost_control_abstention_reason": (
                                None if cost_supported else "no_prior_year_cost_support" if not prior_cost_supported
                                else "decision_time_cost_unsupported"),
                            "cash_control_selected": False,
                        })

    audit = {
        "engine": ENGINE, "frame": frame, "cohort": COHORT,
        "unsupported_cohorts": {"all_hours": "not present in the sealed London-or-New-York feature pack"},
        "score_years": list(years), "target": "observed native base-path net R; identity scale; no market/year centering",
        "label_policy": "CASH with opened=false and native net_r=0 is observed; CENSORED/UNSUPPORTED are excluded from fitting and retained in evaluation support",
        "fold_policy": "assign calibration and score by native response decision year; train labels mature strictly before prior-year opening; calibration labels mature strictly before score-year opening",
        "activation_year_crossing_policy": "include year-crossing response parents by decision year and record crossing counts; legacy pooling masks required activation_year == decision_year",
        "calibration_policy": "additive prior-year mean residual; equal-market mean of per-market residual means; every member market needs matured support",
        "cost_control": "decision-time low-cost ranking only, cut from that market's prior-year candidate block; stable parent-hash ties",
        "cash_control": "all-cash reference is represented by cash_control_selected=false for every opportunity; BookCash rebooking remains with the A0 worker",
        "feature_columns": list(COLUMNS), "estimators": list(fitters),
        "forecast_rows": forecast_count, "evaluation_support": support_audit,
        "cost_control_by_year": {str(year): _cost_control(normalized, year, markets, cost_scores, parent_hashes)[1]
                                 for year in years},
        "folds": fold_audit,
    }
    return forecasts, audit


def _source_hashes():
    names = ("shopster_absolute_alpha.py", "shopster_learning.py", "shopster_pooling_data.py",
             "shopster_development.py", "shopster_nq_development.py", "shopster_multiframe.py")
    return {
        **feature_sources(),
        **{f"fx_index/{name}": _digest(Path(__file__).with_name(name)) for name in names},
    }


def _load_frame(baseline, features, frame):
    if frame not in SIGNAL_FRAMES:
        raise ValueError("The requested frame is outside the sealed feature grid")
    audited_sources = feature_sources()
    rows, inputs, bindings = [], {}, []
    for market, pair in enumerate(SYMBOLS):
        cell, baseline_receipt, baseline_hash = baseline_cell(
            baseline, pair, frame, check_files=("signals.jsonl.gz",))
        folder = features / pair / f"{frame}m"
        receipt_path = folder / "FEATURES.json"
        feature_receipt_bytes = receipt_path.read_bytes()
        feature_receipt_hash = sha256(feature_receipt_bytes).hexdigest()
        manifest = json.loads(feature_receipt_bytes)
        feature_path = folder / SINK
        feature_hash = _digest(feature_path)
        if (manifest["engine"] != FEATURE_ENGINE or manifest["pair"] != pair or manifest["frame"] != frame
                or manifest["cohort"] != COHORT or manifest["smoke"]
                or manifest["source_files"] != audited_sources or manifest["columns"] != list(COLUMNS)
                or manifest["development_receipt_sha256"] != baseline_hash
                or manifest["source_binding"] != baseline_receipt["source_binding"]
                or feature_hash != manifest["feature_sha256"]):
            raise ValueError(f"The {pair} feature receipt differs from its sealed development source")
        expected = baseline_receipt["counts"]["by_cohort"][COHORT]["price_response"]
        if expected != manifest["counts"]["rows"]:
            raise ValueError("The published feature roster count differs from the baseline receipt")
        observed = {}
        for feature in read_rows(feature_path):
            if feature["parent"] in observed:
                raise ValueError("The sealed feature roster has duplicate parents")
            observed[feature["parent"]] = feature
        if len(observed) != expected:
            raise ValueError("The published feature roster is incomplete")
        signal_path = cell / "signals.jsonl.gz"
        for signal in read_rows(signal_path):
            if COHORT not in signal["cohorts"]:
                continue
            feature = observed.pop(signal["parent"], None)
            if feature is None:
                raise ValueError("A baseline response has no sealed feature row")
            active, decision, available = (_utc(feature[name]) for name in ("activation", "decision", "available"))
            if (feature["decision"] != signal["decision"] or feature["pair"] != pair
                    or feature["frame"] != frame or len(feature["features"]) != len(COLUMNS)
                    or not BEGIN <= active <= available == decision < VALIDATION
                    or decision.year > 2021 or active.year > 2021 or signal["risk_usd"] <= 0):
                raise ValueError("Feature availability and native replay identity differ")
            base = signal.get("paths", {}).get("base")
            value, mature_at, label_status = native_base_label(base, decision)
            rows.append({
                "market": pair, "market_index": market, "parent": signal["parent"], "frame": frame,
                "cohort": COHORT,
                "activation": active.isoformat(), "decision": decision.isoformat(), "available": available.isoformat(),
                "risk_usd": float(signal["risk_usd"]), "features": feature["features"],
                "native_net_r": value, "mature_at": mature_at, "label_status": label_status,
                "opened": base["opened"],
            })
        if observed:
            raise ValueError("The feature pack has rows outside the sealed response roster")
        if (_digest(cell / "DEVELOPMENT.json") != baseline_hash
                or _digest(signal_path) != baseline_receipt["file_sha256"]["signals.jsonl.gz"]
                or _digest(receipt_path) != feature_receipt_hash
                or _digest(feature_path) != manifest["feature_sha256"]):
            raise ValueError("A sealed feature or development input changed during its read")
        inputs[pair] = {
            "development_receipt_sha256": baseline_hash,
            "signals_sha256": baseline_receipt["file_sha256"]["signals.jsonl.gz"],
            "feature_receipt_sha256": feature_receipt_hash,
            "feature_sha256": manifest["feature_sha256"],
            "rows": expected, "cohort": COHORT,
            "feature_support": manifest["feature_support"],
            "start_inclusive": baseline_receipt["start_inclusive"],
            "availability_cutoff_exclusive": baseline_receipt["availability_cutoff_exclusive"],
        }
        bindings.append({
            "market": pair, "development_receipt": cell / "DEVELOPMENT.json",
            "development_sha256": baseline_hash, "signals": signal_path,
            "signals_sha256": baseline_receipt["file_sha256"]["signals.jsonl.gz"],
            "feature_receipt": receipt_path, "feature_receipt_sha256": feature_receipt_hash,
            "features": feature_path, "feature_sha256": manifest["feature_sha256"],
        })
    return rows, inputs, bindings


def load_frame(baseline, features, frame):
    """Load only the sealed London-or-New-York roster and native base outcomes."""
    rows, inputs, _ = _load_frame(Path(baseline), Path(features), frame)
    return rows, inputs


def run(baseline, features, frame, out):
    """Bind the existing receipts, fit the diagnostic, and write joinable forecasts."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Output path already exists: {out}")
    source_hashes = _source_hashes()
    rows, inputs, bindings = _load_frame(Path(baseline), Path(features), frame)
    out.mkdir(parents=True, exist_ok=False)
    forecast_path = out / "forecasts.jsonl.gz"
    with gzip.open(forecast_path, "wt", encoding="utf-8", compresslevel=3) as stream:
        def write_forecast(record):
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        with threadpool_limits(limits=2):
            _, audit = fit_opportunities(rows, frame, emit=write_forecast)
    for binding in bindings:
        if (_digest(binding["development_receipt"]) != binding["development_sha256"]
                or _digest(binding["signals"]) != binding["signals_sha256"]
                or _digest(binding["feature_receipt"]) != binding["feature_receipt_sha256"]
                or _digest(binding["features"]) != binding["feature_sha256"]):
            raise ValueError("A sealed source input changed during the Alpha fit")
    if _source_hashes() != source_hashes:
        raise ValueError("A bound Alpha source file changed during the fit")
    audit.update({
        "inputs": inputs, "source_sha256": source_hashes,
        "forecast_sha256": _digest(forecast_path),
        "versions": {"numpy": np.__version__},
    })
    with (out / "ALPHA.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(audit, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--frame", required=True, type=int, choices=SIGNAL_FRAMES)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    audit = run(args.baseline, args.features, args.frame, args.out)
    print(f"{audit['engine']} {args.frame}m forecasts: {audit['forecast_rows']:,}", flush=True)


if __name__ == "__main__":
    main()
