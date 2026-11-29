"""Bind feature rows and independent entry outcomes for the pooling comparison."""

from datetime import datetime
import json
from math import fsum, isfinite

import numpy as np

from . import cfd_quotes
from .futures_costs import TICK_POINTS
from .shopster_development import BEGIN, MINUTE_MS, SYMBOLS, VALIDATION, _digest, _ms
from .shopster_nq_development import read_rows
from .shopster_outcomes import _settings
from .shopster_pooling_features import COHORT, COLUMNS, FEATURE_ENGINE, SINK, baseline_cell, feature_sources
from .shopster_positions import STARTING_UNITS


CASES = ("base", "stress")
TARGETS = ("observed", "assumed_index_stop")


def native_payoff(pair, case, path):
    """Realized USD-equivalent R, including the established FX stress overlay."""
    value = path["net_r"]
    if value is None:
        return None
    if pair not in cfd_quotes.PROXIES and case == "stress" and path["status"] == "CLOSED":
        value = path["stress_net_r"]
    if value is None or not isfinite(value) or path["status"] not in ("CASH", "CLOSED"):
        raise ValueError("A native target lacks its observed payoff")
    return value


def assumed_stop(row, path, execution):
    """Hypothetical net R if a possible intraminute index stop filled."""
    if (execution is None or path["reason"] != "AMBIGUOUS_PROXY_STOP_TOUCH" or not path["opened"]
            or path["net_r"] is not None or path["flat_at"] is None):
        return None
    side = row["side"]
    exits = path["exits"]
    remaining = STARTING_UNITS - sum(leg["units"] for leg in exits)
    if (side not in (-1, 1) or not 0 < remaining <= STARTING_UNITS
            or any(leg["kind"] != "REDUCE" for leg in exits)):
        raise ValueError("Unsupported remaining position in the modeled stop scenario")
    stop_price = row["initial_stop"] - side * execution.scenario.slippage_ticks_per_side * TICK_POINTS
    gross = remaining * execution.contract.point_value_usd * side * (stop_price - path["entry_price"])
    net = (fsum(leg["gross_usd"] - leg["fee_usd"] for leg in exits) - path["entry_fee_usd"]
           + gross - remaining * execution.fee_usd_per_side)
    return net / row["risk_usd"]


def _labels(pair, row, executions):
    labels = {}
    paths = row["paths"]
    decision = _ms(datetime.fromisoformat(row["decision"]))
    for case in CASES:
        path = paths.get(case, paths["base"])
        value = native_payoff(pair, case, path)
        stop = assumed_stop(row, path, executions.get(case))
        source_clock = path["mature_at"] if value is not None else path["flat_at"] if stop is not None else None
        if source_clock is None:
            if value is not None or stop is not None:
                raise ValueError("A modeled outcome has no evidence clock")
            known = None
        else:
            stamp = datetime.fromisoformat(source_clock)
            if not BEGIN <= stamp < VALIDATION:
                raise ValueError("An outcome is outside development")
            known = max(decision, _ms(stamp))
        labels[case] = {"native": value, "assumed_stop": stop, "known_ms": known}
    return labels


def load_frame(baseline, features, frame):
    rows, inputs = [], {}
    audited_sources = feature_sources()
    for market, pair in enumerate(SYMBOLS):
        cell, baseline_receipt, baseline_hash = baseline_cell(
            baseline, pair, frame, check_files=("signals.jsonl.gz",))
        folder = features / pair / f"{frame}m"
        receipt = folder / "FEATURES.json"
        manifest = json.loads(receipt.read_bytes())
        source = folder / SINK
        if (manifest["engine"] != FEATURE_ENGINE or manifest["pair"] != pair or manifest["frame"] != frame
                or manifest["cohort"] != COHORT or manifest["smoke"] or manifest["source_files"] != audited_sources
                or manifest["columns"] != list(COLUMNS) or manifest["development_receipt_sha256"] != baseline_hash
                or manifest["source_binding"] != baseline_receipt["source_binding"]
                or _digest(source) != manifest["feature_sha256"]):
            raise ValueError(f"The {pair} feature and replay bindings differ")
        observed = {row["parent"]: row for row in read_rows(source)}
        expected = baseline_receipt["counts"]["by_cohort"][COHORT]["price_response"]
        if expected != len(observed) or expected != manifest["counts"]["rows"]:
            raise ValueError("The published feature roster is incomplete")
        executions = _settings(pair, stress=True)
        for signal in read_rows(cell / "signals.jsonl.gz"):
            if COHORT not in signal["cohorts"]:
                continue
            feat = observed.pop(signal["parent"])
            active, decision, available = (datetime.fromisoformat(feat[name])
                                           for name in ("activation", "decision", "available"))
            if (feat["decision"] != signal["decision"] or feat["pair"] != pair or feat["frame"] != frame
                    or len(feat["features"]) != len(COLUMNS) or not BEGIN <= active <= available == decision < VALIDATION
                    or signal["risk_usd"] <= 0):
                raise ValueError("Feature availability and replay identity differ")
            rows.append({
                "market": market, "pair": pair, "parent": signal["parent"], "decision": signal["decision"],
                "activation": feat["activation"], "decision_ms": _ms(decision), "year": decision.year,
                "activation_year": active.year, "week": decision.toordinal() - decision.weekday(),
                "risk_usd": signal["risk_usd"], "features": feat["features"],
                "paths": signal["paths"], "results": _labels(pair, signal, executions),
            })
        if observed or _digest(source) != manifest["feature_sha256"]:
            raise ValueError("Unmatched or changed feature rows")
        inputs[pair] = {"feature_manifest_sha256": _digest(receipt), "feature_sha256": manifest["feature_sha256"],
                        "baseline_receipt_sha256": baseline_hash, "baseline": baseline_receipt, "rows": expected}
    return rows, inputs


def training_weights(indices, markets, decisions, clocks):
    """Average uniqueness within each market, with equal market weight."""
    weights = np.empty(len(indices), dtype=float)
    groups = np.unique(markets[indices])
    for group in groups:
        active = np.flatnonzero(markets[indices] == group)
        selected = indices[active]
        start = decisions[selected]
        end = np.maximum(start + MINUTE_MS, clocks[selected])
        knots = np.unique(np.r_[start, end])
        left, right = np.searchsorted(knots, start), np.searchsorted(knots, end)
        events = np.zeros(len(knots), dtype=int)
        np.add.at(events, left, 1)
        np.add.at(events, right, -1)
        concurrent = np.cumsum(events)[:-1]
        widths = np.diff(knots)
        inverse = np.divide(widths, concurrent, out=np.zeros(len(widths)), where=concurrent > 0)
        integral = np.r_[0, np.cumsum(inverse)]
        uniqueness = (integral[right] - integral[left]) / (end - start)
        if np.any(uniqueness <= 0):
            raise ValueError("Training label has impossible overlap support")
        weights[active] = uniqueness * (len(indices) / (len(groups) * uniqueness.sum()))
    return weights


def centered_training(targets, indices, markets, years, weights):
    """Remove each training market-year location without using calibration outcomes."""
    values = targets[indices].copy()
    cells = 10_000 * markets[indices] + years[indices]
    for cell in np.unique(cells):
        inside = cells == cell
        values[inside] -= np.average(values[inside], weights=weights[inside])
    return values
