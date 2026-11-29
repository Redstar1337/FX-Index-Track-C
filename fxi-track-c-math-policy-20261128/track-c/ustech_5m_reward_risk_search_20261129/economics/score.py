"""Verify the frozen call book and score only its released 2020–21 geometries."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from evidence import matched_clock_edge, paired_effect, simultaneous_intervals, summarize_book
from replay import PathBook, UNAVAILABLE, build_schedule, replay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from packet import INPUT, ROOT, check, geometry, json_out, parquet_out, read, seal, sha, verify


HERE = Path(__file__).resolve().parent
CALL_LOCK = ROOT / "EVAL_CALL_LOCK.json"
DESIGN_LOCK = ROOT / "DESIGN_LOCK.json"
INPUT_LOCK = INPUT.with_name("INPUTS.json")
FORECAST = ROOT / "learn/2020_2021_FORECASTS.parquet"
ECONOMICS = HERE / "ECONOMICS.json"
SESSIONS = HERE / "SESSION_BOOKS.parquet"
ORDERS = HERE / "ORDER_BOOKS.parquet"
RESULTS_LOCK = HERE / "ECONOMICS_LOCK.json"
OUTPUTS = (ECONOMICS, SESSIONS, ORDERS)
KEY = ["date_id", "t"]
PREFIX_COLUMNS = [*KEY, "year", "offset", "session_end", "eligible"]
FORECAST_COLUMNS = [*KEY, "config_id", "ordinary_long_bps", "ordinary_short_bps", "plus_long_bps",
                    "plus_short_bps", "ordinary_action", "plus_action", "fixed_action"]
PATH_COLUMNS = [*KEY, "side", "config_id", "status", "entry_t", "release_t", "net_bps", "stress_bps",
                "gross_bps", "sided_bps", "stop_gap_bps", "target_gap_bps", "reward_risk"]
CONTRASTS = {"ordinary_minus_cash": ("ordinary", "cash"),
             "ordinary_minus_fixed": ("ordinary", "fixed"),
             "augmented_minus_cash": ("augmented", "cash"),
             "augmented_minus_ordinary": ("augmented", "ordinary"),
             "augmented_minus_fixed": ("augmented", "fixed")}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def load_locked():
    call_hash = sha(CALL_LOCK)
    calls = verify(CALL_LOCK)
    check(CALL_LOCK, call_hash)
    configs = calls["selected_config_ids"]
    if (not isinstance(configs, list) or not 1 <= len(configs) <= 3
            or any(type(config) is not int or not 0 <= config < 56 for config in configs)
            or configs != sorted(set(configs))):
        raise ValueError("expected 1–3 unique selected geometries in the call lock")
    forecast_hash = calls["files"][relative(FORECAST)]
    design = verify(DESIGN_LOCK)
    input_lock_hash = design["files"][relative(INPUT_LOCK)]
    prefix_hash = verify(INPUT_LOCK)["files"][INPUT.name]
    check(INPUT_LOCK, input_lock_hash)
    prefix = pd.read_parquet(INPUT, columns=PREFIX_COLUMNS)
    check(INPUT, prefix_hash)
    forecast = pd.read_parquet(FORECAST, columns=FORECAST_COLUMNS)
    check(FORECAST, forecast_hash)
    if sorted(forecast.config_id.unique().tolist()) != configs:
        raise ValueError("forecast geometry set differs from its call lock")

    bindings = {CALL_LOCK: call_hash, INPUT_LOCK: input_lock_hash, INPUT: prefix_hash, FORECAST: forecast_hash}
    path_frames = []
    for year in (2020, 2021):
        path = ROOT / f"paths/PATHS_{year}.parquet"
        manifest = path.with_suffix(".json")
        manifest_hash = sha(manifest)
        receipt = read(manifest)
        if (receipt["year"] != year or receipt["phase"] != "evaluation" or receipt["config_ids"] != configs
                or receipt["files"].get(relative(CALL_LOCK)) != call_hash
                or receipt["design_sha256"] != design["design_sha256"]):
            raise ValueError(f"path seal does not match frozen {year} evaluation calls")
        verify(manifest)
        check(manifest, manifest_hash)
        frame = pd.read_parquet(path, columns=PATH_COLUMNS, filters=[("config_id", "in", configs)])
        path_hash = receipt["files"][relative(path)]
        check(path, path_hash)
        check(manifest, manifest_hash)
        expected = 2 * len(configs) * int((prefix.year == year).sum())
        actual_years = frame.date_id.to_numpy().astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        if len(frame) != expected or receipt["rows"] != expected or not np.all(actual_years == year):
            raise ValueError(f"path row coverage differs from the scheduled {year} clock grid")
        bindings.update({path: path_hash, manifest: manifest_hash})
        path_frames.append(frame)
    return prefix, forecast, pd.concat(path_frames, ignore_index=True), configs, bindings


def roster_and_schedule(prefix):
    prefix = prefix.sort_values(KEY, ignore_index=True)
    actual_years = prefix.date_id.to_numpy().astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    if set(prefix.year) != {2018, 2019, 2020, 2021} or not np.array_equal(prefix.year, actual_years):
        raise ValueError("prefix dates must contain the four registered calendar years")
    if prefix.duplicated(KEY).any() or prefix.eligible.dtype != bool:
        raise ValueError("prefix must give one record and causal support flag per scheduled clock")
    grouped = prefix.groupby("date_id", sort=True)
    if (len(grouped) != 975 or not (grouped.size() == 71).all()
            or not np.array_equal(prefix.offset.to_numpy(), np.tile(np.arange(5, 356, 5), 975))):
        raise ValueError("native roster must have all 975 scheduled dates and 71 clocks per date")
    session_open = prefix.t - prefix.offset
    if not (prefix.session_end - session_open == 390).all() or not (session_open.groupby(prefix.date_id).nunique() == 1).all():
        raise ValueError("prefix session duration and absolute clock do not reconcile")

    roster = {}
    roles = {2018: "initial_fit", 2019: "selection_and_refit", 2020: "frozen_development", 2021: "frozen_development"}
    for year, rows in prefix.groupby("year", sort=True):
        roster[str(year)] = {
            "role": roles[year],
            "scheduled_sessions": int(rows.date_id.nunique()),
            "eligible_sessions": int(rows.loc[rows.eligible, "date_id"].nunique()),
            "scheduled_decisions": len(rows),
            "eligible_decisions": int(rows.eligible.sum()),
            "first_date_id": int(rows.date_id.iloc[0]),
            "last_date_id": int(rows.date_id.iloc[-1]),
        }
    evaluation = prefix.loc[prefix.year.isin([2020, 2021])].reset_index(drop=True)
    sessions = evaluation.drop_duplicates("date_id")
    schedule = build_schedule(sessions.date_id, evaluation.date_id, evaluation.t,
                              sessions.session_end - sessions.t + sessions.offset)
    eligible = evaluation.eligible.to_numpy()
    masks = {"pooled_2020_2021": None, **{str(year): sessions.year.to_numpy() == year for year in (2020, 2021)}}
    return roster, evaluation, schedule, eligible, masks


def policy_books(schedule, paths, evaluation, eligible, forecast):
    forecast = forecast.sort_values(KEY, ignore_index=True)
    if not np.array_equal(forecast[KEY].to_numpy(), evaluation[KEY].to_numpy()):
        raise ValueError("frozen policy and evaluation clock keys differ")
    if not np.array_equal(paths.status != UNAVAILABLE, np.broadcast_to(eligible[:, None], paths.status.shape)):
        raise ValueError("path support differs from source eligibility")

    actions = {}
    for name, value_prefix, action_name in (("ordinary", "ordinary", "ordinary_action"),
                                            ("augmented", "plus", "plus_action")):
        long_bp = forecast[f"{value_prefix}_long_bps"].to_numpy()
        short_bp = forecast[f"{value_prefix}_short_bps"].to_numpy()
        if not np.all(np.isfinite(long_bp[eligible]) & np.isfinite(short_bp[eligible])):
            raise ValueError("eligible clocks require finite sealed conditional values")
        if not np.all(np.isnan(long_bp[~eligible]) & np.isnan(short_bp[~eligible])):
            raise ValueError("unavailable clocks must keep conditional values missing")
        sealed = forecast[action_name].to_numpy()
        strict_choice = np.where((long_bp > 0) & (long_bp > short_bp), 1,
                                 np.where((short_bp > 0) & (short_bp > long_bp), -1, 0))
        if not np.array_equal(sealed, strict_choice):
            raise ValueError(f"frozen {name} action disagrees with the registered strict nomination rule")
        actions[name] = sealed

    fixed = forecast.fixed_action.to_numpy()
    fixed_support = np.unique(fixed[eligible])
    if len(fixed_support) != 1 or fixed_support[0] not in (-1, 0, 1) or np.any(fixed[~eligible] != 0):
        raise ValueError("frozen fixed rule must apply one constant side on all eligible clocks")
    actions.update(fixed=fixed, fixed_long=eligible.astype(np.int8), fixed_short=-eligible.astype(np.int8),
                   cash=np.zeros(len(eligible), dtype=np.int8))
    books = {name: replay(schedule, paths, signal) for name, signal in actions.items()}
    return actions, books, int(fixed_support[0])


def book_rows(config_id, name, result):
    """Materialize replay rows for independent order and cash-flow readback."""
    schedule = result.schedule
    orders = result.orders
    sessions = pd.DataFrame({
        "config_id": config_id,
        "policy": name,
        "date_id": schedule.session_date_ids,
        "scheduled_decisions": schedule.decision_counts,
        "nominated_signals": result.signal_counts,
        "blocked_position": result.blocked_by_position_counts,
        "blocked_unknown": result.blocked_by_unknown_counts,
        "priced_trades": result.priced_counts,
        "unknown": result.unknown,
        "known_net_bps": result.known_net_bps,
        "known_stress_bps": result.known_stress_bps,
        "net_bps": result.net_bps,
        "stress_bps": result.stress_bps,
    })
    order_rows = pd.DataFrame({"config_id": config_id, "policy": name,
                               "date_id": schedule.session_date_ids[orders.session_index],
                               "t": schedule.decision_t[orders.row],
                               **{field: getattr(orders, field) for field in (
                                   "side", "status", "entry_t", "release_t", "net_bps", "stress_bps", "gross_bps",
                                   "sided_bps", "stop_gap_bps", "target_gap_bps", "reward_risk")}})
    return sessions, order_rows


def contrast_id(config_id, contrast):
    return f"config_{config_id:02d}.{contrast}"


def numeric_gate(config_id, summary, intervals):
    pooled = summary["periods"]["pooled_2020_2021"]
    gates = {}
    for name in ("ordinary", "augmented"):
        book = pooled["books"][name]
        normal = book["normal"]["all_scheduled_mean_net_bps"]
        stress = book["stressed_same_action"]["all_scheduled_mean_net_bps"]
        checks = {"positive_all_scheduled_normal": normal is not None and normal > 0,
                  "positive_all_scheduled_stress": stress is not None and stress > 0}
        for other in ("cash", "fixed"):
            key = f"{name}_minus_{other}"
            contrast = pooled["contrasts"][key]["normal"]
            lower = intervals[contrast_id(config_id, key)]["lower_bps"]
            checks[f"identified_{other}_contrast"] = contrast["unresolved_sessions"] == 0
            checks[f"positive_lower_bound_vs_{other}"] = lower is not None and lower > 0
        gates[name] = {"numeric_gate_passed": all(checks.values()), "checks": checks}
    incremental = "augmented_minus_ordinary"
    incremental_lower = intervals[contrast_id(config_id, incremental)]["lower_bps"]
    incremental_checks = {
        "augmented_absolute_numeric_gate": gates["augmented"]["numeric_gate_passed"],
        "identified_ordinary_contrast": pooled["contrasts"][incremental]["normal"]["unresolved_sessions"] == 0,
        "positive_lower_bound_vs_ordinary": incremental_lower is not None and incremental_lower > 0,
    }
    gates["incremental_movement"] = {"numeric_gate_passed": all(incremental_checks.values()), "checks": incremental_checks}
    return gates


def calculate(prefix, forecast, path_rows, configs):
    roster, evaluation, schedule, eligible, masks = roster_and_schedule(prefix)
    sides = {}
    session_frames = []
    order_frames = []
    paired = {}
    for config_id in configs:
        paths = PathBook.from_rows(schedule, path_rows.loc[path_rows.config_id == config_id])
        actions, books, fixed_side = policy_books(schedule, paths, evaluation, eligible,
                                                  forecast.loc[forecast.config_id == config_id])
        target, stop, expiry = geometry(config_id)
        config = {"geometry": {"target_adr14_multiple": target, "stop_adr14_multiple_or_structure": stop,
                               "expiry_elapsed_minutes": expiry},
                  "frozen_fixed_side": fixed_side, "periods": {}}
        for period, mask in masks.items():
            config["periods"][period] = {
                "books": {name: summarize_book(book, eligible, mask) for name, book in books.items()},
                "contrasts": {name: {"normal": paired_effect(books[left], books[right], mask),
                                     "stressed_same_action": paired_effect(books[left], books[right], mask, stress=True)}
                              for name, (left, right) in CONTRASTS.items()},
                "matched_clock_equal_side_diagnostic": {
                    name: {"all_nominated": matched_clock_edge(books[name], paths, mask, actions[name]),
                           "issued": matched_clock_edge(books[name], paths, mask)}
                    for name in ("ordinary", "augmented")},
            }
        for name, book in books.items():
            session_frame, order_frame = book_rows(config_id, name, book)
            session_frames.append(session_frame)
            order_frames.append(order_frame)
        for name, (left, right) in CONTRASTS.items():
            paired[contrast_id(config_id, name)] = books[left].net_bps - books[right].net_bps
        sides[str(config_id)] = config

    family = simultaneous_intervals(schedule.session_date_ids, paired)
    for config_id in configs:
        config = sides[str(config_id)]
        config["economics_gate_pending_independent_verification"] = numeric_gate(config_id, config, family["intervals"])
    return ({"selected_config_ids": configs, "scheduled_roster": roster, "scheduled_total_2018_2021": 975,
             "scheduled_evaluation_total": len(schedule.session_date_ids), "normal_joint_contrast_family": family,
             "by_config": sides}, pd.concat(session_frames, ignore_index=True), pd.concat(order_frames, ignore_index=True))


def main():
    if RESULTS_LOCK.exists():
        verify(RESULTS_LOCK)
        print(f"Verified {RESULTS_LOCK.name} {sha(RESULTS_LOCK)}")
        return
    if any(path.exists() for path in OUTPUTS):
        raise FileExistsError("unsealed economic output exists and requires reconciliation")
    prefix, forecasts, paths, configs, bindings = load_locked()
    results, session_books, order_books = calculate(prefix, forecasts, paths, configs)
    for path, expected_hash in bindings.items():
        check(path, expected_hash)
    json_out(ECONOMICS, results)
    parquet_out(SESSIONS, session_books)
    parquet_out(ORDERS, order_books)
    seal(relative(RESULTS_LOCK), [*OUTPUTS, *bindings, HERE / "score.py", HERE / "evidence.py", HERE / "replay.py"],
         selected_config_ids=configs, session_book_rows=len(session_books), order_book_rows=len(order_books))
    verify(RESULTS_LOCK)
    print(f"Sealed {RESULTS_LOCK.name} {sha(RESULTS_LOCK)}")


if __name__ == "__main__":
    main()
