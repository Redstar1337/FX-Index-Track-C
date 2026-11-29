"""Compare Shopster market pooling under identical annual development folds."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from threadpoolctl import threadpool_limits

from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _digest, _ms
from .shopster_learning import _boosted, _elastic_net
from .shopster_multiframe import SESSIONS
from .shopster_pooling_data import CASES, TARGETS, centered_training, load_frame, training_weights
from .shopster_pooling_features import COHORT, COLUMNS, feature_sources
from .shopster_tick_pilot import _json
from .shopster_timing_policies import book


YEARS = (2018, 2019, 2020, 2021)
SCHEMES = {
    "per_market": ((0,), (1,), (2,), (3,)),
    "asset_class": ((0, 1), (2, 3)),
    "all_market": ((0, 1, 2, 3),),
}
ESTIMATORS = {"EN_A": _elastic_net, "HGB_A": _boosted}
CONTROLS = ("fixed_response", "lower_cost_over_risk", "half_by_hash")
BLOCKED = {"BLOCKED_BUSY", "BLOCKED_FLAT_UNOBSERVED", "CONFLICT"}
ENGINE = "shopster_market_pooling_v1"


def study_sources():
    filenames = ("shopster_pooling_study.py", "shopster_pooling_data.py", "shopster_learning.py")
    return {**feature_sources(), **{f"fx_index/{name}": _digest(Path(__file__).with_name(name)) for name in filenames}}


def _new_year(year):
    return datetime(year, 1, 1, tzinfo=timezone.utc)


def split_year(rows, year, label_clock, values):
    """One prior-year calibration block. All label information predates that year."""
    cutoff = _ms(_new_year(year - 1))
    decision = np.asarray([row["decision_ms"] for row in rows])
    activation = np.asarray([row["activation_year"] for row in rows])
    years = np.asarray([row["year"] for row in rows])
    train = (decision < cutoff) & (activation < year - 1) & (label_clock < cutoff) & np.isfinite(values)
    cal = (activation == year - 1) & (years == year - 1)
    test = (activation == year) & (years == year)
    return train, cal, test


def _order(scores, keys):
    return np.lexsort((keys, -scores))


def threshold(cal_scores, cal_keys, scored, keys):
    """Past top-half cutoff with a stable tie rule. Scoring rows never set the cutoff."""
    keep = len(cal_scores) // 2
    if not keep or not np.isfinite(cal_scores).all() or not np.isfinite(scored).all():
        raise ValueError("A calibrated filter requires finite scores and enough earlier rows")
    last = _order(cal_scores, cal_keys)[keep - 1]
    value, tie = cal_scores[last], cal_keys[last]
    flags = (scored > value) | ((scored == value) & (keys <= tie))
    return flags, {"score": float(value), "largest_tie_key": int(tie),
                   "calibration_rows": len(cal_scores), "kept_in_calibration": keep}


def _half(scores, keys):
    return _order(scores, keys)[:len(scores) // 2]


def _hash(key):
    return int.from_bytes(sha256(f"shopster-market-pooling-v1/{key}".encode()).digest()[:8], "big")


def _arrays(rows, case):
    native = np.array([row["results"][case]["native"] for row in rows], dtype=float)
    stop = np.array([row["results"][case]["assumed_stop"] for row in rows], dtype=float)
    clocks = np.array([row["results"][case]["known_ms"] or 0 for row in rows], dtype=np.int64)
    return native, stop, clocks


def _policy(size):
    return {"selected": np.ones(size, dtype=bool), "matched": np.zeros(size, dtype=bool),
            "scores": np.full(size, np.nan), "calibration": {}}


def _calibrate(policy, pair, year, train_scores, cal, test, scores, hashes):
    policy["selected"][test], diagnostics = threshold(train_scores, hashes[cal], scores, hashes[test])
    policy["matched"][test] = False
    policy["matched"][test[_half(scores, hashes[test])]] = True
    policy["scores"][test] = scores
    policy["calibration"][f"{pair}/{year}"] = {
        **diagnostics, "scored_rows": len(test), "selected": int(policy["selected"][test].sum()),
        "matched_count": int(policy["matched"][test].sum()),
    }


def predictions(rows):
    markets = np.array([row["market"] for row in rows])
    years = np.array([row["year"] for row in rows])
    decision = np.array([row["decision_ms"] for row in rows])
    fields = np.asarray([row["features"] for row in rows], dtype=float)
    if np.isinf(fields).any() or fields.shape[1] != len(COLUMNS):
        raise ValueError("The features contain invalid numbers or ordering")
    width = len(SESSIONS)
    hashes = np.array([_hash(row["parent"]) for row in rows], dtype=np.uint64)
    if len(np.unique(hashes)) != len(rows):
        raise ValueError("The stable decision tie key is not unique")
    native, stop, clocks = _arrays(rows, "base")
    target_values = {"observed": native, "assumed_index_stop": np.where(np.isfinite(stop), stop, native)}
    policies = {name: _policy(len(rows)) for name in CONTROLS}
    policies["fixed_response"]["matched"][:] = True
    cost_scores = -fields[:, COLUMNS.index("round_trip_cost_over_risk")]
    hash_scores = np.zeros(len(rows))
    trials = []
    for year in YEARS:
        _, cal, test = split_year(rows, year, clocks, native)
        for market, pair in enumerate(SYMBOLS):
            prior = np.flatnonzero(cal & (markets == market))
            score = np.flatnonzero(test & (markets == market))
            for name, values in (("lower_cost_over_risk", cost_scores), ("half_by_hash", hash_scores)):
                _calibrate(policies[name], pair, year, values[prior], prior, score, values[score], hashes)
        cache = {}
        for label, values in target_values.items():
            train, _, _ = split_year(rows, year, clocks, values)
            for scheme, groups in SCHEMES.items():
                for group in groups:
                    support = np.isin(markets, group)
                    fit = np.flatnonzero(train & support)
                    use = np.flatnonzero(support & (cal | test))
                    if not len(fit) or len(set(markets[fit])) != len(group):
                        raise ValueError("A market is missing from the common training window")
                    weights = training_weights(fit, markets, decision, clocks)
                    y = np.r_[centered_training(values, fit, markets, years, weights), np.zeros(len(use))]
                    samples = np.r_[fit, use]
                    fitted = np.arange(len(fit))
                    novel = int(np.count_nonzero(np.isfinite(stop[fit]))) if label == "assumed_index_stop" else 0
                    names = [SYMBOLS[member] for member in group]
                    for estimator, fit_model in ESTIMATORS.items():
                        key = (group, estimator, bool(novel))
                        reused = key in cache
                        if not reused:
                            x = fields[samples]
                            scores, params = fit_model(x[:, :-width], x[:, -width:], fitted, y, weights)
                            cache[key] = (None if scores is None else scores[len(fit):], params)
                        scores, params = cache[key]
                        name = f"{label}/{scheme}/{estimator}"
                        if name not in policies:
                            policies[name] = _policy(len(rows))
                        policy = policies[name]
                        trials.append({
                            "policy": name, "score_year": year, "markets": names, "rows_by_market":
                                {SYMBOLS[m]: int(np.count_nonzero(markets[fit] == m)) for m in group},
                            "label_exclusive_cutoff": _new_year(year - 1).isoformat(),
                            "latest_training_payoff_ms": int(np.max(clocks[fit])),
                            "train_rows": len(fit), "training_assumed_stops": novel,
                            "weighted_effective_rows": float(weights.sum() ** 2 / (weights @ weights)),
                            "reused_identical_fit": reused, "status": "fit" if scores is not None else "nonconvergent",
                            "parameters": params,
                        })
                        if scores is None:
                            policy["complete"] = False
                            continue
                        for market, pair in zip(group, names, strict=True):
                            calibration = (markets[use] == market) & cal[use]
                            results = (markets[use] == market) & test[use]
                            _calibrate(policy, pair, year, scores[calibration], use[calibration], use[results],
                                       scores[results], hashes)
        print(f"{rows[0]['parent'].split('/')[1]}m forecasts through {year}, {len(trials)} fit records", flush=True)
    return policies, trials


def _risk_and_cash(values, rows, indices):
    known = [i for i in indices if np.isfinite(values[i])]
    return fsum(values[i] for i in known), fsum(values[i] * rows[i]["risk_usd"] for i in known)


def _outcomes(rows, case, indices, native, stop):
    payout_r, payout_usd = _risk_and_cash(native, rows, indices)
    stop_r, stop_usd = _risk_and_cash(stop, rows, indices)
    counts = Counter()
    unclear_cash = 0.
    for i in indices:
        path = rows[i]["paths"].get(case, rows[i]["paths"]["base"])
        counts["opened"] += int(path["opened"])
        counts["closed"] += int(path["status"] == "CLOSED")
        if not np.isfinite(native[i]):
            key = "confirmed_unresolved" if path["opened"] else "unknown_open"
            counts[key] += 1
            if path["opened"]:
                unclear_cash += rows[i]["risk_usd"]
        counts["assumed_stop_fills"] += int(np.isfinite(stop[i]))
    unit_scale = 10_000 if rows[0]["pair"].endswith("USD") else 1
    return {
        "considered": len(indices), "known": int(np.isfinite(native[indices]).sum()),
        **{name: counts[name] for name in ("opened", "closed", "confirmed_unresolved", "unknown_open", "assumed_stop_fills")},
        "net_r": payout_r, "net_cash": payout_usd * unit_scale,
        "cash_unit": "summed_trade_bps" if unit_scale == 10_000 else "modeled_usd",
        "with_modeled_stop_net_r": payout_r + stop_r, "with_modeled_stop_net_cash": (payout_usd + stop_usd) * unit_scale,
        "one_r_loss_net_r": payout_r - counts["confirmed_unresolved"],
        "one_r_loss_net_cash": (payout_usd - unclear_cash) * unit_scale,
    }


def _booked(rows, flags, case, native, stop):
    keys = {row["parent"]: i for i, row in enumerate(rows)}
    choices = [(row["parent"], row["risk_usd"], row["paths"].get(case, row["paths"]["base"]) if keep else None)
               for row, keep in zip(rows, flags, strict=True)]
    full, ledger = book(choices)
    fills = defaultdict(list)
    intent_rows = Counter()
    occupancy = defaultdict(float)
    for parent, disposition, path in ledger:
        i = keys[parent]
        year = rows[i]["year"]
        if year not in YEARS:
            continue
        intent_rows[year] += 1
        if disposition in BLOCKED:
            continue
        if path["flat_at"] is not None:
            end = datetime.fromisoformat(path["flat_at"])
            start = datetime.fromisoformat(path["order_decision"])
            occupancy[year] += (end - start).total_seconds() / 60
        fills[year].append(i)
    scored = [i for year in YEARS for i in fills[year]]
    years = np.array([row["year"] for row in rows])
    overall = _outcomes(rows, case, np.array(scored, dtype=int), native, stop)
    annual = {year: {
        **_outcomes(rows, case, np.asarray(fills[year], dtype=int), native, stop),
        "eligible_signals": int(np.count_nonzero(years == year)),
        "selected_signals": int(np.count_nonzero((years == year) & flags)),
        "intent_rows": intent_rows[year], "known_occupancy_minutes": occupancy[year],
    } for year in YEARS}
    overall.update(
        eligible_signals=sum(value["eligible_signals"] for value in annual.values()),
        selected_signals=sum(value["selected_signals"] for value in annual.values()),
        intent_rows=sum(intent_rows.values()), known_occupancy_minutes=fsum(occupancy.values()),
    )
    return overall, annual, full


def _paired(values, selected, control):
    keep, drop = selected & ~control, ~selected & control
    realized = float(np.nansum(values[keep]) - np.nansum(values[drop]))
    unresolved_kept = int(np.count_nonzero(keep & ~np.isfinite(values)))
    unresolved_rejected = int(np.count_nonzero(drop & ~np.isfinite(values)))
    return {
        "resolved_delta_r": realized, "discordant_unresolved_kept": unresolved_kept,
        "discordant_unresolved_rejected": unresolved_rejected,
        "one_r_adverse_disagreement_sensitivity": realized - unresolved_kept - unresolved_rejected,
        "one_r_favorable_disagreement_sensitivity": realized + unresolved_kept + unresolved_rejected,
    }


def evaluate(rows, inputs, policies):
    results = {}
    for pair in SYMBOLS:
        indices = np.asarray([i for i, row in enumerate(rows) if row["pair"] == pair], dtype=int)
        local = [rows[i] for i in indices]
        valid = np.asarray([row["year"] in YEARS for row in local])
        common = np.asarray([row["activation_year"] == row["year"] for row in local]) & valid
        all_policies = {}
        for name, policy in policies.items():
            if policy.get("complete") is False:
                continue
            selected, matched = policy["selected"][indices], policy["matched"][indices]
            cases = {}
            for case in CASES:
                native, stop, _ = _arrays(local, case)
                modeled = np.where(np.isfinite(stop), stop, native)
                booked, years, full = _booked(local, selected, case, native, stop)
                if name == "fixed_response":
                    expected = inputs[pair]["baseline"]["books"][COHORT][case]
                    if full != {k: v for k, v in expected.items() if k != "resting_stop_only"}:
                        raise ValueError("The control did not reproduce the audited continuous book")
                cases[case] = {
                    "booked": booked, "by_year": years, "continuous_from_2013": full,
                    "opportunity_selected": _outcomes(local, case, np.flatnonzero(valid & selected), native, stop),
                    "matched_count_opportunity": _outcomes(local, case, np.flatnonzero(common & matched), native, stop),
                    "matched_vs_cost": _paired(modeled[common], matched[common],
                                              policies["lower_cost_over_risk"]["matched"][indices][common]),
                }
            all_policies[name] = cases
        results[pair] = {"active_year_matches_decision": int(common.sum()),
                         "boundary_opportunities": int(np.count_nonzero(valid & ~common)), "policies": all_policies}
    return results


def _write_forecasts(out, rows, policies):
    scored = np.asarray([row["year"] in YEARS for row in rows])
    data = {name: [row[name] for row, keep in zip(rows, scored, strict=True) if keep]
            for name in ("pair", "parent", "activation", "decision", "risk_usd")}
    for name, policy in policies.items():
        if policy.get("complete") is False:
            continue
        data[f"{name}/selected"] = policy["selected"][scored]
        if name != "fixed_response":
            data[f"{name}/matched_only"] = policy["matched"][scored]
            values = policy["scores"][scored]
            data[f"{name}/score"] = pa.array(values, mask=np.isnan(values))
    path = out / "forecasts.parquet"
    pq.write_table(pa.table(data), path, compression="zstd")
    return path


def run(baseline, features, frame, out):
    hashes = study_sources()
    rows, inputs = load_frame(baseline, features, frame)
    out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=3):
        policies, trials = predictions(rows)
    results = evaluate(rows, inputs, policies)
    forecast = _write_forecasts(out, rows, policies)
    if study_sources() != hashes:
        raise ValueError("Trial source bytes changed")
    for pair, identity in inputs.items():
        identity.pop("baseline")
        record = features / pair / f"{frame}m" / "FEATURES.json"
        if _digest(record) != identity["feature_manifest_sha256"]:
            raise ValueError("A feature receipt changed after comparison")
    document = {
        "engine": ENGINE, "frame": frame, "cohort": COHORT, "scored_years": YEARS, "feature_order": COLUMNS,
        "inputs": inputs, "source_sha256": hashes, "trials": trials, "results": results,
        "thresholds": {name: value["calibration"] for name, value in policies.items()},
        "policies_with_incomplete_fits": [name for name, value in policies.items() if value.get("complete") is False],
        "forecast_sha256": _digest(forecast), "versions": {"scikit_learn": sklearn.__version__, "numpy": np.__version__},
        "training": "Independent entry payoff, within-market average uniqueness, equal weight by market and "
                    "training-only market/year centering. Labels mature before the prior-year calibration block.",
        "matched_comparison": "Exact half by held-year predicted ranking, exploratory candidate metric without booking",
        "unresolved": "Original confirmed payouts or a separate conditional stop payout for ambiguous index touches",
    }
    _json(out / "WALK_FORWARD.json", document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--frame", type=int, choices=SIGNAL_FRAMES, required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.baseline, args.features, args.frame, args.out)


if __name__ == "__main__":
    main()
