"""Predeclared, label-only gate for the frozen Shopster C pre-arm review sample."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from .shopster_c_prearm_pilot import (
    FRESH_WINDOWS, PAIRS, _canonical_sha, _digest, _json, fresh_cases,
)
from .shopster_pilot_ticks import EPOCH, MILLISECOND, timestamp, utc
from .shopster_c_prearm_entry import c_prearm_intent
from .shopster_tick_entry import LATENCIES, case_for, execute


ARM_NAMES = ("strict", "earlier_price", "earlier_macd", "c_prearm")
COHORTS = ("ordinary", "sweep_reclaim")
LABELS = ("clear", "chop", "ambiguous")
PRIMARY_LATENCY_MS = 250
SENSITIVITY_LATENCIES_MS = (0, 1000)
GATE_FILE = "GATE_PREREGISTRATION_R2.json"


def gate_spec() -> dict:
    return {
        "arms": list(ARM_NAMES),
        "price_only_arm": "earlier_price",
        "hard_macd_arm": "earlier_macd",
        "candidate_arm": "c_prearm",
        "primary_latency_ms": PRIMARY_LATENCY_MS,
        "sensitivity_latency_ms": list(SENSITIVITY_LATENCIES_MS),
        "clear_superiority": "candidate must add at least one eligible clear case versus hard MACD across both pairs",
        "clear_retention": "candidate must not lose eligible clear cases versus hard MACD in either pair",
        "price_only_chop_denominator": "price-only eligible chop count at 250 ms, evaluated per pair",
        "hard_chop_reduction": "price-only chop count minus hard-MACD chop count; must be positive in each pair",
        "candidate_chop_retention": "candidate must preserve at least 3/4 of hard-MACD chop reduction versus price-only in each pair",
        "price_only_cohort_support": "each pair must have at least one eligible price-only case in both ordinary and sweep_reclaim strata",
        "gate_uses": "visual labels and eligible quote dispositions only; no returns, model fitting, or post-hoc thresholds",
    }


def _selection_map(evidence: Path) -> tuple[dict, list[dict]]:
    pair_orders = {}
    rows = []
    index = 1
    for pair in PAIRS:
        roster = json.loads((evidence / pair / "masked-roster.json").read_bytes())
        pair_orders[pair] = roster["case_order"]
        for case_id in sorted(roster["case_order"]):
            rows.append({
                "review_id": f"Review-{index:03}",
                "pair": pair,
                "case": case_id,
                "identity": roster["case_order"][case_id],
                "sha256": _digest(evidence / "reviewer-charts" / f"Review-{index:03}.png"),
            })
            index += 1
    return {"pairs": pair_orders, "review_id_map": rows}, rows


def verify_freeze(evidence: Path) -> tuple[dict, dict[str, dict], list[dict]]:
    freeze_path = evidence / "FREEZE.json"
    freeze_raw = freeze_path.read_bytes()
    freeze = json.loads(freeze_raw)
    if freeze.get("status") != "FROZEN_BEFORE_REVIEW":
        raise ValueError("The masked sample is not frozen before review")
    if _canonical_sha(freeze["rules"]) != freeze["rules_sha256"]:
        raise ValueError("Frozen rule hash does not match its rules")
    selection, review_map = _selection_map(evidence)
    if (_canonical_sha(selection) != freeze["selection_sha256"]
            or _canonical_sha(review_map) != freeze["reviewer_id_map_sha256"]):
        raise ValueError("Frozen selection hash does not match the two pair rosters")
    if len(review_map) != 96 or freeze["selection_case_count"] != 96:
        raise ValueError("The frozen reviewer selection is not 96 cases")

    pair_proofs = {}
    for pair in PAIRS:
        folder = evidence / pair
        roster_path = folder / "masked-roster.json"
        full_path = folder / "full-roster.json"
        proof_path = folder / "quote-clock-proof.json"
        template_path = folder / "label-template.json"
        receipt = freeze["pair_evidence"][pair]
        for key, path in (("masked_roster_sha256", roster_path),
                          ("full_roster_sha256", full_path),
                          ("quote_clock_proof_sha256", proof_path),
                          ("blank_label_template_sha256", template_path)):
            if _digest(path) != receipt[key]:
                raise ValueError(f"{pair} frozen {key} changed")
        roster = json.loads(roster_path.read_bytes())
        proof = json.loads(proof_path.read_bytes())
        labels = json.loads(template_path.read_bytes())
        if (roster["status"] != "MASKED_48_CASE_BALANCED_ROSTER"
                or roster["case_count"] != 48 or set(labels.values()) != {""}):
            raise ValueError(f"{pair} roster or blank label template changed")
        if (not proof["fresh_week_search_reads_only_before_anchor"]
                or any(row["search_max_read_end_exclusive"] > proof["safe_search_ceiling_exclusive"]
                       for row in proof["fresh_windows"])):
            raise ValueError(f"{pair} source search crossed its verified anchor")
        if proof["source_module_sha256"] != freeze["source_module_sha256"]:
            raise ValueError(f"{pair} mask rule source pins differ from the freeze")
        module_dir = Path(__file__).parent
        if any(_digest(module_dir / name) != digest for name, digest in proof["source_module_sha256"].items()):
            raise ValueError("A frozen mask or control source changed after review preparation")
        pair_proofs[pair] = proof

    reviewer = evidence / "reviewer-charts"
    expected_files = {"index.html", *(f"Review-{index:03}.png" for index in range(1, 97))}
    if {path.name for path in reviewer.iterdir()} != expected_files:
        raise ValueError("Reviewer folder contains files outside the frozen chart-only set")
    if _digest(reviewer / "index.html") != freeze["reviewer_index_sha256"]:
        raise ValueError("Chart-only reviewer index changed")
    expected_hashes = {row["file"]: row["sha256"] for row in freeze["reviewer_chart_hashes"]}
    if set(expected_hashes) != expected_files - {"index.html"}:
        raise ValueError("Frozen chart receipt does not cover all reviewer images")
    if any(_digest(reviewer / name) != digest for name, digest in expected_hashes.items()):
        raise ValueError("A chart-only reviewer image changed after freeze")
    return freeze, pair_proofs, review_map


def preregister_gate(evidence: Path) -> None:
    path = evidence / GATE_FILE
    if path.exists():
        raise FileExistsError(path)
    freeze, _, _ = verify_freeze(evidence)
    spec = gate_spec()
    previous = evidence / "GATE_PREREGISTRATION.json"
    record = {
        "status": "PREDECLARED_BEFORE_BLIND_LABEL_JOIN",
        "freeze_sha256": _digest(evidence / "FREEZE.json"),
        "supersedes_gate_preregistration_sha256": _digest(previous) if previous.exists() else None,
        "rules_sha256": _canonical_sha(spec),
        "rules": spec,
        "source_sha256": _digest(Path(__file__)),
        "primary_pair_order": list(PAIRS),
        "blind_labels_expected": {
            "reviewer": "string",
            "labels": {"case_id": "PNG stem Review-001 through Review-096",
                       "label": list(LABELS), "reason": "string"},
            "label_count": 96,
        },
        "masked_selection_sha256": freeze["selection_sha256"],
        "score_written": False,
        "model_fit": False,
    }
    _json(path, record)


def verify_gate(evidence: Path) -> tuple[dict, dict, dict[str, dict], list[dict]]:
    freeze, pair_proofs, review_map = verify_freeze(evidence)
    path = evidence / GATE_FILE
    gate = json.loads(path.read_bytes())
    spec = gate_spec()
    if (gate.get("status") != "PREDECLARED_BEFORE_BLIND_LABEL_JOIN"
            or gate.get("freeze_sha256") != _digest(evidence / "FREEZE.json")
            or gate.get("masked_selection_sha256") != freeze["selection_sha256"]
            or gate.get("rules") != spec or gate.get("rules_sha256") != _canonical_sha(spec)
            or gate.get("source_sha256") != _digest(Path(__file__))):
        raise ValueError("Gate preregistration, frozen review, or scorer source changed")
    return freeze, gate, pair_proofs, review_map


def _labels(path: Path, review_map: list[dict]) -> tuple[dict[str, str], str, str]:
    raw = path.read_bytes()
    document = json.loads(raw)
    if set(document) != {"reviewer", "labels"} or not isinstance(document["reviewer"], str):
        raise ValueError("Blind label result has an unexpected top-level shape")
    rows = document["labels"]
    if not isinstance(rows, list) or len(rows) != 96:
        raise ValueError("Blind label result must contain exactly 96 cases")
    labels = {}
    for row in rows:
        if set(row) != {"case_id", "label", "reason"}:
            raise ValueError("Blind label row has an unexpected shape")
        case_id, label, reason = row["case_id"], row["label"], row["reason"]
        if (not isinstance(case_id, str) or label not in LABELS or not isinstance(reason, str)
                or case_id in labels):
            raise ValueError("Blind label row is invalid or duplicated")
        labels[case_id] = label
    expected = {row["review_id"] for row in review_map}
    if set(labels) != expected:
        raise ValueError("Blind labels do not match the frozen PNG identities")
    return labels, sha256(raw).hexdigest(), document["reviewer"]


def _count_rows(rows: list[dict]) -> dict:
    counts = {}
    for delay in LATENCIES:
        counts[str(delay)] = {}
        for arm in ARM_NAMES:
            subset = [row for row in rows if row["policy"] == arm and row["latency_ms"] == delay]
            eligible = [row for row in subset if row["status"] == "ELIGIBLE_QUOTE"]
            counts[str(delay)][arm] = {
                "intents": sum(row["decision_utc"] is not None for row in subset),
                "eligible_quotes": len(eligible),
                "by_label": {label: sum(row["label"] == label for row in eligible) for label in LABELS},
                "by_cohort": {
                    cohort: {label: sum(row["cohort"] == cohort and row["label"] == label for row in eligible)
                             for label in LABELS}
                    for cohort in COHORTS
                },
                "by_side": {
                    str(side): {label: sum(row["side"] == side and row["label"] == label for row in eligible)
                                for label in LABELS}
                    for side in (-1, 1)
                },
                "dispositions": dict(Counter(row["status"] for row in subset)),
            }
    return counts


def progression(counts: dict) -> dict:
    comparisons = {}
    total_clear_superiority = 0
    all_pair_retention = True
    for pair in PAIRS:
        subset = counts[pair][str(PRIMARY_LATENCY_MS)]
        price_only = subset["earlier_price"]
        hard = subset["earlier_macd"]
        candidate = subset["c_prearm"]
        price_chop = price_only["by_label"]["chop"]
        hard_chop = hard["by_label"]["chop"]
        candidate_chop = candidate["by_label"]["chop"]
        hard_reduction = price_chop - hard_chop
        candidate_reduction = price_chop - candidate_chop
        additional_clear = candidate["by_label"]["clear"] - hard["by_label"]["clear"]
        total_clear_superiority += additional_clear
        clear_retained = candidate["by_label"]["clear"] >= hard["by_label"]["clear"]
        price_support = all(price_only["by_cohort"][cohort]["clear"]
                            + price_only["by_cohort"][cohort]["chop"]
                            + price_only["by_cohort"][cohort]["ambiguous"] > 0
                            for cohort in COHORTS)
        chop_retained = 4 * candidate_reduction >= 3 * hard_reduction
        pair_pass = clear_retained and price_support and chop_retained
        all_pair_retention &= pair_pass
        comparisons[pair] = {
            "eligible_clear_price_only": price_only["by_label"]["clear"],
            "eligible_clear_hard_macd": hard["by_label"]["clear"],
            "eligible_clear_c_prearm": candidate["by_label"]["clear"],
            "candidate_additional_clear_vs_hard": additional_clear,
            "candidate_clear_not_below_hard": clear_retained,
            "eligible_chop_price_only_denominator": price_chop,
            "eligible_chop_hard_macd": hard_chop,
            "eligible_chop_c_prearm": candidate_chop,
            "hard_chop_reduction_vs_price_only": hard_reduction,
            "candidate_chop_reduction_vs_price_only": candidate_reduction,
            "candidate_retains_at_least_three_quarters_of_hard_reduction": chop_retained,
            "price_only_support_in_both_cohorts": price_support,
            "pair_gate_pass": pair_pass,
        }
    superiority = total_clear_superiority >= 1
    return {
        "primary_latency_ms": PRIMARY_LATENCY_MS,
        "aggregate_additional_clear_vs_hard_macd": total_clear_superiority,
        "clear_superiority_pass": superiority,
        "both_pair_retention_pass": all_pair_retention,
        "advances": superiority and all_pair_retention,
        "pair_checks": comparisons,
    }


def _outcomes_for_case(case, label: str, first_ms: int, review_id: str) -> list[dict]:
    tape, episode = case.tape, case.episode
    control = case_for(tape, episode, case.week, first_ms)
    c_attempt, c_reason = c_prearm_intent(tape, episode, first_ms)
    intents = {
        "strict": episode.strict,
        "earlier_price": None if control is None else control.price_intent,
        "earlier_macd": None if control is None else control.macd_intent,
        "c_prearm": c_attempt,
    }
    rows = []
    for policy in ARM_NAMES:
        intent = intents[policy]
        for delay in LATENCIES:
            quote = execute(tape.ticks, episode, intent, delay)
            decision = None if intent is None else intent.quote
            executed = quote.quote
            rows.append({
                "review_case": review_id,
                "pair": case.pair,
                "local_case": case.case_id,
                "identity": case.identity,
                "week": case.week,
                "session": case.session,
                "side": episode.side,
                "cohort": case.review_stratum,
                "review_stratum": case.review_stratum,
                "label": label,
                "policy": policy,
                "latency_ms": delay,
                "status": quote.status,
                "decision_utc": None if decision is None else timestamp(int(tape.ticks[decision, 0])).isoformat(timespec="milliseconds"),
                "decision_price": None if intent is None else intent.price / 100_000,
                "quote_utc": None if executed is None else timestamp(int(tape.ticks[executed, 0])).isoformat(timespec="milliseconds"),
                "quote_bid": None if executed is None else quote.bid / 100_000,
                "quote_ask": None if executed is None else quote.ask / 100_000,
                "entry_price": None if executed is None else quote.price / 100_000,
                "c_utc": None if intent is None else timestamp(int(tape.ticks[intent.c_quote, 0])).isoformat(timespec="milliseconds"),
                "c_bid": None if intent is None else intent.c_price / 100_000,
                "signed_c_macd": None if intent is None else intent.c_macd,
                "c_prearm_reason": c_reason if policy == "c_prearm" else None,
                "earlier_macd_reason": None if control is None or policy != "earlier_macd" else control.macd_reason,
            })
    return rows


def score(data: Path, evidence: Path, labels_path: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    freeze, gate, _, review_map = verify_gate(evidence)
    labels, label_hash, reviewer = _labels(labels_path, review_map)
    label_by_pair_case = {
        (row["pair"], row["case"]): labels[row["review_id"]]
        for row in review_map
    }
    all_rows, counts = [], {}
    for pair in PAIRS:
        cases, full, missing, proof = fresh_cases(data, pair)
        if missing or len(cases) != 48:
            raise ValueError(f"{pair} fresh source no longer reproduces its frozen balance")
        expected_roster = json.loads((evidence / pair / "masked-roster.json").read_bytes())
        expected_proof = json.loads((evidence / pair / "quote-clock-proof.json").read_bytes())
        if ({case.case_id: case.identity for case in cases} != expected_roster["case_order"]
                or proof != expected_proof):
            raise ValueError(f"{pair} source window or selected identities changed before label join")
        pair_rows = []
        for case in cases:
            key = (pair, case.case_id)
            if key not in label_by_pair_case:
                raise ValueError("Frozen local case has no blind label")
            first_ms = (utc(case.week) + timedelta(days=1) - EPOCH) // MILLISECOND
            review_id = next(row["review_id"] for row in review_map
                             if row["pair"] == pair and row["case"] == case.case_id)
            pair_rows.extend(_outcomes_for_case(case, label_by_pair_case[key], first_ms, review_id))
        counts[pair] = _count_rows(pair_rows)
        all_rows.extend(pair_rows)

    result = {
        "status": "SCORED_AFTER_BLIND_LABEL_JOIN",
        "reviewer": reviewer,
        "freeze_sha256": _digest(evidence / "FREEZE.json"),
        "gate_preregistration_sha256": _digest(evidence / GATE_FILE),
        "label_file_sha256": label_hash,
        "rules_sha256": gate["rules_sha256"],
        "selection_sha256": freeze["selection_sha256"],
        "counts": counts,
        "primary_gate": progression(counts),
        "outcomes_scored": False,
        "performance_estimated": False,
        "models_fitted": False,
        "price_only_chop_denominator": "earlier_price eligible chop count at 250 ms, per pair",
    }
    out.mkdir(parents=True)
    _json(out / "outcomes.json", all_rows)
    _json(out / "summary.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preregister-gate", "score"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.stage == "preregister-gate":
        preregister_gate(args.evidence)
    elif args.data and args.labels and args.out:
        score(args.data, args.evidence, args.labels, args.out)
    else:
        parser.error("score requires --data, --labels, and a new --out directory")


if __name__ == "__main__":
    main()
