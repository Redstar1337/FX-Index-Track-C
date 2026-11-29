"""Bind a read-only semantic inventory to the published source and stage receipts."""
import csv
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from inventory_rows import DEEP_ROWS, WAVE_ROWS

OUT = Path(__file__).resolve().parent
EVIDENCE_ROOT = OUT.parents[3]
LANE = EVIDENCE_ROOT / "fxi-track-c-math-policy-20261128/track-c"
DEEP = LANE / "market_math_deep_20261129"
WAVE = LANE / "market_math_wave1_20261129"
REWARD = LANE / "ustech_5m_reward_risk_search_20261129"
CROSS = EVIDENCE_ROOT / "fxi-track-b-cross-timeframe-20261126/run"
INHERITED = EVIDENCE_ROOT / "fxi-two-tracks-20261126/track-b"
ARCHIVE_FIELDS = ("macd", "macd_change", "macd_signal", "macd_gap", "macd_slope",
                  "macd_curvature", "rads_level", "rads_gap", "rads_slope")
AXES = {"feature_axis", "feature_blocks", "fields", "fit_columns", "features_at_issue",
        "raw_columns", "raw_fields", "momentum_additions", "price",
        "sets", "ordinary_feature_families", "columns", "interval_features",
        "predicates", "feature_counts", "reused_common_definitions"}
ALIASES = re.compile(r"macd|histogram|aligned_rads|^m[12]$|^flag20$|^mom_delta$|^known_project$", re.I)
PUBLISHED_WAVE = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
PUBLISHED_CROSS = "4178b9c2408a1f4bc276e5e28b00578a62640bac6b62e8cb8e598f80f51464de"
RECORD = {}


def relative(path):
    return path.relative_to(EVIDENCE_ROOT).as_posix()


@lru_cache(maxsize=None)
def payload(path):
    assert path.suffix in {".py", ".json", ".md", ".csv"}, path
    assert path.stat().st_size < 2_000_000, path
    return path.read_bytes()


def doc(path):
    return json.loads(payload(path))


def walk_menus(value, location="", active=False):
    """Read feature axis metadata, including fit-time observed feature counts."""
    if isinstance(value, dict):
        for key, child in value.items():
            point = f"{location}/{key}"
            inside = active or key in AXES
            if inside and ALIASES.search(key) and isinstance(child, (str, int, float)):
                yield point, child
            yield from walk_menus(child, point, inside)
    if isinstance(value, list) and active:
        for key in value:
            if isinstance(key, str) and ALIASES.search(key):
                yield f"{location}/{key}", True


def bind(path, parent=None, expected=None, base=None, key=None):
    """Compare the small file with its preexisting receipt without reading payload tables."""
    if parent:
        parent_key = key or path.relative_to(base or parent.parent).as_posix()
        value = doc(parent)["files"][parent_key]
        assert expected is None or expected == value, path
        expected = value
    actual = sha256(payload(path)).hexdigest()
    assert expected is None or actual == expected, path
    rel = relative(path)
    item = RECORD.setdefault(rel, {"sha256": actual, "bytes": path.stat().st_size, "bound_by": []})
    if parent:
        link = f"{relative(parent)}:{parent_key}"
    elif expected:
        link = "published digest"
    else:
        link = "audit snapshot"
    if link not in item["bound_by"]:
        item["bound_by"].append(link)
    if path.suffix == ".json" and path.name != "DELIVERY.json":
        j = doc(path)
        menus = dict(walk_menus(j))
        if menus:
            item["saved_menu_oscillator_entries"] = menus
        files = j.get("files", {}) if isinstance(j, dict) else {}
        if isinstance(files, dict):
            issued = {n: a for n, a in files.items() if Path(n).suffix in (".joblib", ".parquet", ".npy")
                      and re.search(r"call|issue|forecast|oof|model|fit|prefix|fields|book", n, re.I)
                      and not re.search(r"outcome|label|^forward_", n, re.I)}
            if issued:
                item["published_artifact_digests_only"] = issued
    return rel


def markers(path, *needles):
    lines = payload(path).decode("utf8").splitlines()
    checked = {needle: [n for n, line in enumerate(lines, 1) if needle in line] for needle in needles}
    assert all(checked.values()), (path, checked)
    rel = relative(path)
    assert rel in RECORD, path
    RECORD[rel]["operand_and_consumer_lines"] = checked
    return rel


def git_blob(checkout, commit, name):
    rev = f"{commit}:{name}"
    blob = subprocess.check_output(["git", "-C", checkout, "rev-parse", rev]).decode().strip()
    data = subprocess.check_output(["git", "-C", checkout, "cat-file", "blob", blob])
    return data.decode("utf8"), {"commit": commit, "path": name, "git_blob": blob,
                                  "sha256": sha256(data).hexdigest()}


def archive():
    cross_delivery = CROSS / "DELIVERY.json"
    prior_delivery = INHERITED / "DELIVERY.json"
    reader = DEEP / "project_features.py"
    proof = DEEP / "PROJECT_FEATURE_AUDIT.json"
    bind(cross_delivery, expected=PUBLISHED_CROSS)
    cross = doc(cross_delivery)
    bind(prior_delivery, expected=cross["prior_delivery_sha256"])
    bind(proof)
    bind(reader, expected=doc(proof)["files_sha256"][reader.name])
    markers(reader, 'MOMENTUM=("macd","macd_change"', 'EXTRA=("macd_signal","macd_gap"',
            "cols=np.array([names.index(name)", 'columns=["decision_minute"]', "signs[keep,None]==-1")

    versions = {}
    for role, version in (("inherited_5m_15m", cross["prior_study_tip"]),
                          ("regenerated_1m_3m_30m", cross["runner_head"])):
        digits, record = git_blob(cross["runner_checkout"], version, "fx_index/track_b_features.py")
        keys = ("m = local_dema(p, adjacent, 12) - local_dema(p, adjacent, 24)",
                '"macd": divide(m, unit)', "m - lag(m)", "signal = local_dema(m, adjacent, 9)",
                '("macd_gap", m - signal', '("macd_slope", slope(m)',
                '"rads_gap": (k - d) / 100.', 'hist - float_line')
        seen = {key: [n for n, line in enumerate(digits.splitlines(), 1) if key in line] for key in keys}
        assert all(seen.values()), role
        versions[role] = {**record, "definition_lines": seen}
    writer, record = git_blob(cross["runner_checkout"], cross["runner_head"], "fx_index/track_b_cross_data.py")
    lines = {key: [n for n, line in enumerate(writer.splitlines(), 1) if key in line]
             for key in ("source = pq.ParquetFile(path /", "if width in (5, 15):", "definition = json.loads",
                         "new_data(tape, p, grid", "output.reshape(-1, len(order))[count:stop, i]")}
    assert all(lines.values())
    versions["clock_tape_writer"] = {**record, "definition_lines": lines}

    bindings, common_axes = {}, {}
    for market in ("EURUSD", "GBPUSD", "USA500", "USTech"):
        for frame in (1, 3, 5, 15, 30):
            key = f"{market}-{frame}m"
            rel = f"04_development_tapes/{key}"
            complete = CROSS / rel / "COMPLETE.json"
            fields = complete.with_name("FIELDS.json")
            bind(complete, expected=cross["partitions_sha256"][f"{rel}/COMPLETE.json"])
            bind(fields, complete)
            complete_doc = doc(complete)
            menu = doc(fields)
            names = menu["names"]
            assert (complete_doc["start"], complete_doc["end"]) == ("2013-01-01", "2022-01-01")
            assert not any("hist" in n for n in names)
            assert {"macd", "macd_change", "rads_level", "rads_gap"}.issubset(names)
            assert ("macd_gap" in names) == (frame in (5, 15))
            subset = {name: menu["definition"][name] for name in ARCHIVE_FIELDS if name in names}
            assert common_axes.setdefault(len(names), subset) == subset
            files = {"complete": relative(complete), "fields": relative(fields),
                     "field_tensor_sha256_recorded": complete_doc["files"]["FIELDS.npy"]}
            if frame in (5, 15):
                original = INHERITED / "07_development" / key / "COMPLETE.json"
                inherited_fields = original.with_name("FEATURES.json")
                bind(original, expected=complete_doc["inherited_seal_sha256"])
                bind(inherited_fields, original)
                inherited_menu = doc(inherited_fields)["features"]
                assert all(inherited_menu[n] == row for n, row in subset.items())
                files.update(inherited_complete=relative(original), inherited_field_definitions=relative(inherited_fields),
                             inherited_tensor_sha256_recorded=doc(original)["files"]["FEATURES.parquet"])
            bindings[key] = files
    return {
        "cells": bindings, "archived_indicator_axes_by_field_count": common_axes, "pinned_git_sources": versions,
        "definitions": {
            "Shopster MT4 columns": "main DEMA12 minus DEMA24",
            "project archive macd": "signed main / current TR20, exact timestamp",
            "project archive macd_change": "signed adjacent change in main / current TR20",
            "project archive macd_signal": "signed DEMA9 of main / current TR20",
            "project archive macd_gap": "signed (main minus its DEMA9) / current TR20",
            "project archive macd_slope and macd_curvature": "main slope and change in main slope / current TR20",
            "project archive rads_gap": "(native masked K minus D) / 100 and direction sign",
            "Local main conventions": "2*EMA12−EMA12(EMA12) less 2*EMA24−EMA24(EMA24). Preserve the study-specific native bar, segment, seed, sign and scale, never infer equality across conventions.",
            "Other actual histogram": "Track B's unselected wide-menu HMA 61/89/37 histogram and floating SMA89 are separate explicit definitions. They are absent from the Track C exact-clock 37/48-field menus.",
            "Historical Shopster broad hist aliases": "The archived broad/setup hist aliases from the separate correction describe main-minus-signal level/recovery/efficiency. They cannot be identified from the word histogram. No such alias was a fitted Track C input in the 40 study rows.",
            "HistGradientBoosting": "Histogram is estimator binning in the learner name, not an oscillator input.",
            "Outcome labels": "Training and grade values derive from the experiment's recorded price endpoints or paid paths. Oscillator-derived bits are predictors, probe flags or masks.",
        },
    }


def reward_dependencies():
    rr_sources = REWARD / "inputs/INPUTS.json"
    selected = REWARD / "learn/FORECAST_SEAL.json"
    reach = REWARD / "reach/REACH_FORECAST_SEAL.json"
    continuity = DEEP / "stack_solver_review/DELIVERY.json"
    continued = continuity.with_name("FORECAST_LOCK.json")
    for path in (selected, reach, continuity):
        bind(path)
    bind(rr_sources, selected, base=REWARD)
    reward_doc = doc(rr_sources)
    bind(continued, continuity, expected=reward_doc["source_files"][
        "market_math_deep_20261129/stack_solver_review/FORECAST_LOCK.json"])
    bind(continuity.with_name("review_solver.py"), continuity)
    for name, receipt, base in (("inputs/build_prefix.py", rr_sources, rr_sources.parent),
                                ("learn/run_learning.py", selected, REWARD),
                                ("learn/pooled_model.py", selected, REWARD),
                                ("reach/reach_model.py", reach, REWARD),
                                ("economics/replay.py", selected, REWARD)):
        bind(REWARD/name, receipt, base=base)
    for relative_path, digest in reward_doc["source_files"].items():
        link = LANE / relative_path
        if link.suffix == ".json":
            bind(link, expected=digest)
        else:
            rule = {
                "PREFIX_USTech.parquet": "SOURCE_USTech.json", "CALENDAR_USTech.csv": "SOURCE_USTech.json",
                "ISSUED_USTech_5.parquet": "ISSUED_USTech_5.json", "FORECASTS.parquet": "FORECAST_LOCK.json",
            }[link.name]
            assert digest == doc(link.with_name(rule))["files"][link.name]
    assert doc(selected)["files"]["inputs/PREFIX.parquet"] == reward_doc["files"]["PREFIX.parquet"]
    assert doc(reach)["files"]["inputs/PREFIX.parquet"] == reward_doc["files"]["PREFIX.parquet"]
    assert doc(selected)["selected_config_ids"] == doc(reach)["selected_config_ids"]
    markers(REWARD/"inputs/build_prefix.py", '"converged_additive_p{cls}"', '"best_single_p{cls}"',
            '"p_move": forecasts[additive[0]] + forecasts[additive[2]]',
            '"p_price": forecasts[price[0]] + forecasts[price[2]]', 'prefix["adr_issued"] & prefix["forecast_valid"]')
    markers(REWARD/"learn/pooled_model.py", 'FEATURE_NAMES = (*ORDINARY_COLUMNS, "adr_bps", "p_move")')
    markers(REWARD/"reach/reach_model.py", '("augmented",[*BASE,"p_move"])')
    return {
        "frozen_inputs": relative(rr_sources), "selected_forecast": relative(selected),
        "reach_forecast": relative(reach), "solver_review": relative(continuity),
        "selected_config_ids_at_read": doc(selected)["selected_config_ids"],
        "scheduled_rows": reward_doc["scheduled_rows"], "eligible_rows": reward_doc["eligible_rows"],
        "p_move_chain": ["verified project main/change", "#17 momentum_path HGB probabilities",
                         "#17 OOF component log-odds and plain main effects",
                         "stocked additive probability head, then same-temperature solver continuation",
                         "converged p0+p2", "reward/risk augmented reach and pooled EV inputs"],
        "p_price_chain": ["#17 price_vol HGB with ordinary price/vol, no oscillator values",
                          "frozen best_single p0+p2, plus p2−p0 directional contrast",
                          "ordinary reward/risk controls"],
        "other_features": "#17 prefix price/calendar plus #04 issued/seen and lagged ADR. The selected #04 state head, its explicit gap feature and all forward outcome columns are outside this join.",
        "paid_consumer": "The proof is of inputs to the in-progress reach/pooled EV and fixed bracket book. The audit did not load economics bodies or evaluate a counterfactual change in decisions.",
    }


def operand_witnesses():
    details = [
        (WAVE/"paths.py", ("result[k]=(2*a12-b12)-(2*a24-b24)", "mac[k]-mac[k-3]", "o2>o1")),
        (WAVE/"forecast.py", ('S=P+["bar_return"', '("price",P),("full",S)')),
        (WAVE/"secondary.py", ("np.tanh(f.return60/f.sep_bps)", '"latest":b+["m2"]')),
        (WAVE/"routes.py", ("side_choice(a.full_net)",)),
        (DEEP/"01_setup_free/study_paths.py", ("m.choices(signed.augmented",)),
        (DEEP/"02_memory/memory_data.py", ("(2. * e12 - e2_12) - (2. * e24 - e2_24)",)),
        (DEEP/"03_range/range_fit.py", ('"tree_path": s.LOCAL + s.CONTEXT + s.PATH',)),
        (DEEP/"04_remaining_adr/remaining_adr.py", ('project.MOMENTUM + ("macd_gap", "rads_slope")',)),
        (DEEP/"07_hazard/score.py", ('r.wait_score(book, "hazard_indicators")',)),
        (DEEP/"08_events/model_events.py", ('"scheduled", *FLAGS), C)', '"scheduled", *FLAGS, *MOMENTUM), C)')),
        (DEEP/"10_fibonacci/fibonacci_data.py", ("*PROJECT,",)),
        (DEEP/"11_native_ew/study.py", ("+OSCS",)),
        (DEEP/"12_periods/period_data.py", ('BASE = RAW + tuple("p_" + x for x in PROJECT_FIELDS)',)),
        (DEEP/"13_primes/fit_primes.py", ('"ordinary": learn_main(f, (*PRICE, *MOMENTUM)',)),
        (DEEP/"14_zeta/zeta_models.py", ("rows[list(d.BASE)]",)),
        (DEEP/"15_sat/study.py", ('"native_macd","native_rads_level"',)),
        (DEEP/"16_transfer/build_transfer.py", ("dema(price, adjacent, 12) - dema(price, adjacent, 24)",)),
        (DEEP/"17_combinations/build_combinations.py", ('"momentum_path": (*COMMON, *archive.MOMENTUM',
             '"price_vol": (*COMMON, *LOCAL, *NATIVE_PRICE', 'archive.lookup(market, frame', '"trend": safe_div(local["return15"][k]')),
        (DEEP/"17_combinations/fit_combinations.py", ("payoff = {name: Ridge", "base = normalized(raw_stack")),
        (DEEP/"18_swing/swing_carry.py", ('"ml": STATES + s.FEATURES_MARKET', "side = 1 if plan.mean_rich > 0 else -1")),
        (DEEP/"19_routing/route_input.py", ("odds.augmented,evens.augmented",)),
        (DEEP/"20_repeat_visit/repeat_data.py", ("(2*a-b)-(2*c-e)", "direction*(z[q]-z[q-3])/adr", 'u["m2"]>u["m1"]')),
    ]
    for path, checks in details:
        markers(path, *checks)


def make_rows():
    rows = []
    series = DEEP/"DELIVERY.json"
    wave_delivery = WAVE/"DELIVERY.json"
    wave_lock = WAVE/"FORECAST_LOCK.json"
    bind(series)
    bind(wave_delivery, expected=PUBLISHED_WAVE)
    bind(wave_lock, wave_delivery)
    wave_names = {int(row["id"]): row["experiment"] for row in csv.DictReader(
        payload(WAVE/"REVIEWED_20.csv").decode("utf8").splitlines())}
    bind(WAVE/"REVIEWED_20.csv", wave_delivery)
    all_deep = doc(series)["experiments"]
    for i in range(1, 21):
        folder, usage, names, detail, forecast, paid = DEEP_ROWS[i]
        dest = DEEP/folder
        delivery = dest/"DELIVERY.json"
        assert all_deep[str(i)]["directory"] == folder
        files = [bind(delivery, expected=all_deep[str(i)]["delivery_sha256"])]
        for name in names.split():
            parent = dest/"FORECAST_LOCK.json" if i == 17 and name == "SOURCE_USTech.json" else delivery
            files.append(bind(dest/name, parent))
        if i == 7:
            native = DEEP/"native_timing"
            native_delivery = native/"DELIVERY.json"
            assert doc(native_delivery)["parent_lock"] == RECORD[relative(dest/"FORECAST_LOCK.json")]["sha256"]
            files.extend((bind(native_delivery), bind(native/"run.py", native_delivery),
                          bind(native/"RESULT.json", native_delivery)))
        state = "verified_no_value" if usage == "no_value" else "verified_source_semantics"
        rows.append(dict(wave="deep", experiment_id=i, experiment=wave_names[i], status=state,
                         confirmed_substitution=False, decision_delta_quantified=False,
                         indicator_use=usage, fitted_features_and_masks=detail, dependent_forecasts=forecast,
                         paid_or_held_consumers=paid, evidence=files))
        names, feature_detail, paid = WAVE_ROWS[i]
        files = [relative(wave_delivery), relative(wave_lock)]
        files += [bind(WAVE/name, wave_delivery) for name in names.split()]
        usage = "local_values" if i == 20 else "lookup_or_materialization_only"
        state = "verified_source_semantics" if i == 20 else "verified_no_value"
        rows.append(dict(wave="wave1", experiment_id=i, experiment=wave_names[i], status=state,
                         confirmed_substitution=False, decision_delta_quantified=False,
                         indicator_use=usage, fitted_features_and_masks=feature_detail,
                         dependent_forecasts="Local oscillator columns exist in the shared panel. " +
                         ("Latest/paired/swap heads use these direct operands." if i == 20 else
                          "The fitted model slices exclude those columns."),
                         paid_or_held_consumers=paid, evidence=files))

    # Upstream price-break status enters the older forecast with no oscillator.
    early = LANE/"early_entry_windows_20261129"
    leg = LANE/"adr_leg_experiment_20261129_r2"
    for folder, pin, name in (
        (early, "d94d0bb58e3424eeac9f56f698e707784475656d7f020f1d82272aad88bf2d58", "bar_data.py"),
        (leg, "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a", "leg_watch.py"),
    ):
        receipt = folder/"DELIVERY.json"
        bind(receipt, expected=pin)
        for entry in rows:
            if entry["wave"] == "wave1":
                entry["evidence"].append(bind(folder/name, receipt))
    return rows


def write(out, value):
    with (OUT/out).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    rows = make_rows()
    sources = archive()
    rr = reward_dependencies()
    operand_witnesses()
    # Verify every selected small source and manifest again after all reads.
    for key, value in RECORD.items():
        file = EVIDENCE_ROOT/key
        assert sha256(file.read_bytes()).hexdigest() == value["sha256"], key
    assert len(rows) == len({(r["wave"], r["experiment_id"]) for r in rows}) == 40
    summaries = {wave: dict(Counter(row["status"] for row in rows if row["wave"] == wave))
                 for wave in ("deep", "wave1")}
    summary = {
        "study_rows": 40, "per_wave": summaries, "confirmed_substitutions": 0,
        "confirmed_affected_outcomes_or_action_rows": 0,
        "unresolved_operand_rows": 0, "counterfactual_decision_effect_quantified_rows": 0,
        "row_20_direct_numeric_fixture": "separate coordinator-owned check",
        "historical_rows_refit": 0, "raw_price_outcome_or_forecast_bodies_read": 0,
        "reserve_rows_read": 0, "small_as_run_files_compared_twice": len(RECORD),
    }
    write("EVIDENCE.json", {"files": RECORD, "conventions": sources, "reward_risk": rr})
    write("INVENTORY.json", {"summary": summary, "rows": rows})
    with (OUT/"INVENTORY.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "evidence": " | ".join(row["evidence"])} for row in rows)
    report = OUT/"REPORT.md"
    assert report.is_file()
    artifacts = ("inventory_rows.py", "verify_inventory.py", "REPORT.md", "EVIDENCE.json", "INVENTORY.json", "INVENTORY.csv")
    write("DELIVERY.json", {
        "status": "READBACK_VERIFIED", "audit": "track_c_macd_semantics",
        "utc": datetime.now(timezone.utc).isoformat(), **summary,
        "files": {n: sha256((OUT/n).read_bytes()).hexdigest() for n in artifacts},
    })
    print(summaries, "bound metadata/code files:", len(RECORD))
    print("DELIVERY_SHA256", sha256((OUT/"DELIVERY.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
