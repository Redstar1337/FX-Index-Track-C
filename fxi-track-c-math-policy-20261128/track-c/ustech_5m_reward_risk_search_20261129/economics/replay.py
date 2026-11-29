"""Single-position books and the year-2019 selection rules."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np


UNAVAILABLE, CANCELLED, ENTRY_UNKNOWN, EXIT_UNKNOWN, PRICED = range(5)
MINUTES_PER_DAY = 1440


def _integer_vector(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return array.astype(np.int64, copy=False)


@dataclass(frozen=True)
class Schedule:
    session_date_ids: np.ndarray
    row_session_index: np.ndarray
    decision_t: np.ndarray
    row_order: np.ndarray
    decision_counts: np.ndarray
    duration_minutes: np.ndarray | None


def build_schedule(session_date_ids, row_date_ids, decision_t, duration_minutes=None):
    """Keep the complete scheduled roster and preserve the caller's policy row order."""
    dates = _integer_vector(session_date_ids, "session_date_ids")
    row_dates = _integer_vector(row_date_ids, "row_date_ids")
    minutes = _integer_vector(decision_t, "decision_t")
    if not len(dates) or np.any(np.diff(dates) <= 0):
        raise ValueError("session_date_ids must be nonempty, unique and increasing")
    if row_dates.shape != minutes.shape or np.any(minutes // MINUTES_PER_DAY != row_dates):
        raise ValueError("every decision minute must belong to its supplied UTC date")
    row_sessions = np.searchsorted(dates, row_dates)
    if np.any(row_sessions == len(dates)) or np.any(dates[row_sessions] != row_dates):
        raise ValueError("decision row outside scheduled dates")
    order = np.argsort(minutes, kind="stable")
    if np.any(np.diff(minutes[order]) == 0):
        raise ValueError("duplicate scheduled decision minute")
    durations = None
    if duration_minutes is not None:
        durations = _integer_vector(duration_minutes, "duration_minutes")
        if durations.shape != dates.shape or np.any((durations <= 0) | (durations > MINUTES_PER_DAY)):
            raise ValueError("duration_minutes must give one positive duration per scheduled date")
    return Schedule(dates, row_sessions, minutes, order, np.bincount(row_sessions, minlength=len(dates)), durations)


@dataclass(frozen=True)
class PathBook:
    """One geometry, mapped to policy rows with the short and long columns in that order."""

    schedule: Schedule
    status: np.ndarray
    release_t: np.ndarray
    entry_t: np.ndarray
    net_bps: np.ndarray
    stress_bps: np.ndarray
    gross_bps: np.ndarray
    sided_bps: np.ndarray
    stop_gap_bps: np.ndarray
    target_gap_bps: np.ndarray
    reward_risk: np.ndarray

    @classmethod
    def from_rows(cls, schedule, rows):
        """Join exactly one keyed path per scheduled decision and side."""
        dates = _integer_vector(rows["date_id"], "path date_id")
        times = _integer_vector(rows["t"], "path t")
        sides = _integer_vector(rows["side"], "path side")
        if dates.shape != times.shape or dates.shape != sides.shape:
            raise ValueError("path key columns differ in length")
        if np.any(times // MINUTES_PER_DAY != dates) or np.any(np.abs(sides) != 1):
            raise ValueError("invalid path date/minute/side key")
        if "config_id" in rows and len(np.unique(rows["config_id"])) > 1:
            raise ValueError("PathBook requires exactly one geometry")
        sorted_minutes = schedule.decision_t[schedule.row_order]
        positions = np.searchsorted(sorted_minutes, times)
        if np.any(positions == len(sorted_minutes)) or np.any(sorted_minutes[positions] != times):
            raise ValueError("path contains a decision outside the policy roster")
        keyed_rows = schedule.row_order[positions]
        keyed_sides = (sides + 1) // 2
        shape = (len(sorted_minutes), 2)
        if np.any(np.bincount(2 * keyed_rows + keyed_sides, minlength=2 * shape[0]) != 1):
            raise ValueError("each decision requires exactly one path for each side")

        def scatter(values, name):
            vector = np.asarray(values)
            if vector.shape != times.shape:
                raise ValueError(f"invalid shape for path {name}")
            matrix = np.empty(shape, dtype=vector.dtype)
            matrix[keyed_rows, keyed_sides] = vector
            return matrix

        def numeric(name, required=False):
            values = rows[name] if required or name in rows else np.full(len(times), np.nan)
            return scatter(np.asarray(values, dtype=float), name)

        status = scatter(_integer_vector(rows["status"], "path status"), "status")
        release = scatter(_integer_vector(rows["release_t"], "path release_t"), "release_t")
        entry = scatter(_integer_vector(rows["entry_t"], "path entry_t"), "entry_t")
        normal = numeric("net_bps", required=True)
        stress = numeric("stress_bps", required=True)
        if np.any((status < UNAVAILABLE) | (status > PRICED)):
            raise ValueError("unrecognized path status")
        decisions = np.broadcast_to(schedule.decision_t[:, None], shape)
        priced = status == PRICED
        cancelled = status == CANCELLED
        unknown = (status == ENTRY_UNKNOWN) | (status == EXIT_UNKNOWN)
        if np.any(release[cancelled] != decisions[cancelled] + 1):
            raise ValueError("cancelled entries must release at T+1")
        if np.any(entry[priced] != decisions[priced] + 1) or np.any(release[priced] < entry[priced]):
            raise ValueError("priced entries require valid next-minute entry and exit times")
        if np.any(release[priced] // MINUTES_PER_DAY != decisions[priced] // MINUTES_PER_DAY):
            raise ValueError("priced position carried outside its UTC date")
        if not np.all(np.isfinite(normal[priced]) & np.isfinite(stress[priced])):
            raise ValueError("priced paths require finite normal and stressed P&L")
        if np.any((normal[cancelled] != 0) | (stress[cancelled] != 0)):
            raise ValueError("cancelled orders must have zero P&L")
        unpriced = (status == UNAVAILABLE) | unknown
        if np.any(~np.isnan(normal[unpriced]) | ~np.isnan(stress[unpriced])):
            raise ValueError("unavailable and unresolved paths must have missing P&L")
        return cls(schedule, status, release, entry, normal, stress, numeric("gross_bps"), numeric("sided_bps"),
                   numeric("stop_gap_bps"), numeric("target_gap_bps"), numeric("reward_risk"))


@dataclass(frozen=True)
class Orders:
    row: np.ndarray
    session_index: np.ndarray
    side: np.ndarray
    status: np.ndarray
    entry_t: np.ndarray
    release_t: np.ndarray
    net_bps: np.ndarray
    stress_bps: np.ndarray
    gross_bps: np.ndarray
    sided_bps: np.ndarray
    stop_gap_bps: np.ndarray
    target_gap_bps: np.ndarray
    reward_risk: np.ndarray


@dataclass(frozen=True)
class Replay:
    schedule: Schedule
    orders: Orders
    signal_counts: np.ndarray
    blocked_by_position_counts: np.ndarray
    blocked_by_unknown_counts: np.ndarray
    priced_counts: np.ndarray
    unknown: np.ndarray
    known_net_bps: np.ndarray
    known_stress_bps: np.ndarray
    net_bps: np.ndarray
    stress_bps: np.ndarray

    @property
    def scheduled_session_count(self):
        return len(self.schedule.session_date_ids)

    @property
    def complete_session_count(self):
        return self.scheduled_session_count - self.unknown_session_count

    @property
    def unknown_session_count(self):
        return int(self.unknown.sum())

    @property
    def priced_trade_count(self):
        return int(self.priced_counts.sum())

    @property
    def net_bps_per_session(self):
        return float(self.net_bps.mean())

    @property
    def complete_session_mean_bps(self):
        return _mean(self.net_bps[~self.unknown])


def replay(schedule, paths, actions):
    """Accept the first valid signal while flat and stop each unresolved session."""
    if paths.schedule is not schedule:
        raise ValueError("construct paths and replay from the same schedule")
    policy = _integer_vector(actions, "actions")
    if policy.shape != schedule.decision_t.shape or np.any((policy < -1) | (policy > 1)):
        raise ValueError("actions must align with policy rows and take values -1, 0 or +1")
    rows = schedule.row_order[policy[schedule.row_order] != 0]
    side_columns = (policy[rows] + 1) // 2
    selected_status = paths.status[rows, side_columns]
    if np.any(selected_status == UNAVAILABLE):
        bad_row = rows[np.flatnonzero(selected_status == UNAVAILABLE)[0]]
        raise ValueError(f"policy attempted an as-of ineligible side at minute {schedule.decision_t[bad_row]}")

    sessions = schedule.row_session_index[rows]
    n_sessions = len(schedule.session_date_ids)
    signal_counts = np.bincount(sessions, minlength=n_sessions)
    blocked_by_position = np.zeros(n_sessions, dtype=np.int64)
    blocked_by_unknown = np.zeros(n_sessions, dtype=np.int64)
    unresolved = np.zeros(n_sessions, dtype=bool)
    available_after = np.full(n_sessions, -1, dtype=np.int64)
    accepted = []
    for row, column, status, session in zip(rows, side_columns, selected_status, sessions, strict=True):
        if unresolved[session]:
            blocked_by_unknown[session] += 1
        elif schedule.decision_t[row] <= available_after[session]:
            blocked_by_position[session] += 1
        else:
            accepted.append(row)
            if status in (ENTRY_UNKNOWN, EXIT_UNKNOWN):
                unresolved[session] = True
            else:
                available_after[session] = paths.release_t[row, column]

    accepted_rows = np.asarray(accepted, dtype=np.int64)
    accepted_side = policy[accepted_rows]
    key = (accepted_rows, (accepted_side + 1) // 2)
    orders = Orders(accepted_rows, schedule.row_session_index[accepted_rows], accepted_side,
                    paths.status[key], paths.entry_t[key], paths.release_t[key], paths.net_bps[key],
                    paths.stress_bps[key], paths.gross_bps[key], paths.sided_bps[key],
                    paths.stop_gap_bps[key], paths.target_gap_bps[key], paths.reward_risk[key])
    priced = orders.status == PRICED
    priced_sessions = orders.session_index[priced]
    priced_counts = np.bincount(priced_sessions, minlength=n_sessions)
    known_normal = np.bincount(priced_sessions, weights=orders.net_bps[priced], minlength=n_sessions)
    known_stress = np.bincount(priced_sessions, weights=orders.stress_bps[priced], minlength=n_sessions)
    return Replay(schedule, orders, signal_counts, blocked_by_position, blocked_by_unknown, priced_counts,
                  unresolved, known_normal, known_stress, np.where(unresolved, np.nan, known_normal),
                  np.where(unresolved, np.nan, known_stress))


def _mean(values):
    return float(values.mean()) if len(values) else None


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def trade_metrics(values, session_index):
    wins = values[values > 0]
    losses = values[values < 0]
    win_mean = _mean(wins)
    loss_mean = _mean(-losses)
    return {
        "priced_trades": len(values),
        "priced_trade_dates": len(np.unique(session_index)),
        "wins": len(wins),
        "losses": len(losses),
        "flat_trades": len(values) - len(wins) - len(losses),
        "expected_net_bps_per_priced_trade": _mean(values),
        "average_net_win_bps": win_mean,
        "absolute_average_net_loss_bps": loss_mean,
        "payoff_ratio": win_mean / loss_mean if len(wins) and len(losses) else None,
        "net_hit_rate": _ratio(len(wins), len(values)),
        "profit_factor": _ratio(wins.sum(), -losses.sum()),
    }


def require_same_dates(*results):
    dates = results[0].schedule.session_date_ids
    if any(not np.array_equal(dates, result.schedule.session_date_ids) for result in results[1:]):
        raise ValueError("comparison requires identical scheduled dates")
    return dates


def _selection_row(result, common):
    orders = result.orders
    priced_common = (orders.status == PRICED) & common[orders.session_index]
    trades = trade_metrics(orders.net_bps[priced_common], orders.session_index[priced_common])
    common_total = float(result.net_bps[common].sum())
    known_total = float(result.known_net_bps.sum())
    return {
        "scheduled_sessions": result.scheduled_session_count,
        "complete_sessions": result.complete_session_count,
        "unknown_sessions": result.unknown_session_count,
        "common_complete_sessions": int(common.sum()),
        "common_complete_cash_no_fill_sessions": int((common & (result.priced_counts == 0)).sum()),
        "common_complete_net_bps_total": common_total,
        "common_mean_net_bps_per_session": _mean(result.net_bps[common]),
        "known_net_bps_total": known_total,
        "all_scheduled_net_bps_per_session": _mean(result.net_bps) if not result.unknown_session_count else None,
        "all_scheduled_breakeven_mean_unresolved_residual_bps": (
            -known_total / result.unknown_session_count if result.unknown_session_count else None
        ),
        **trades,
    }


def rank_profiles(ordinary_by_config: Mapping[int, Replay]):
    """Rank ordinary learned geometries over the same complete selection dates."""
    config_ids = sorted(ordinary_by_config)
    if not config_ids:
        raise ValueError("ordinary ranking requires at least one book")
    results = [ordinary_by_config[config] for config in config_ids]
    dates = require_same_dates(*results)
    common = ~np.logical_or.reduce([result.unknown for result in results])
    rows = [{"config_id": int(config), **_selection_row(result, common)}
            for config, result in zip(config_ids, results, strict=True)]
    eligible = []
    for row in rows:
        row["eligible_win_payoff"] = (row["common_complete_net_bps_total"] > 0 and row["priced_trades"] >= 50
                                      and row["priced_trade_dates"] >= 30 and row["wins"] >= 5 and row["losses"] >= 5)
        if row["eligible_win_payoff"]:
            eligible.append(row)

    def select(pool, metric):
        if not pool:
            return None
        return max(pool, key=lambda row: (row[metric], row["common_mean_net_bps_per_session"], -row["config_id"]))

    ev = select(rows, "common_mean_net_bps_per_session") if np.any(common) else None
    payoff = select(eligible, "payoff_ratio")
    hit = select(eligible, "net_hit_rate")
    selected = {"ev": ev, "payoff": payoff, "win_rate": hit}
    return {
        "selected": {name: row["config_id"] if row is not None else None for name, row in selected.items()},
        "ev_positive_on_common_dates": bool(ev and ev["common_complete_net_bps_total"] > 0),
        "scheduled_sessions": len(dates),
        "common_complete_sessions": int(common.sum()),
        "excluded_date_ids": dates[~common].tolist(),
        "rows": rows,
    }


def choose_fixed(long_result, short_result):
    """Select constant long, short or cash, with ties resolved before evaluation."""
    dates = require_same_dates(long_result, short_result)
    common = ~(long_result.unknown | short_result.unknown)
    long_row = _selection_row(long_result, common)
    short_row = _selection_row(short_result, common)
    long_total = long_row["common_complete_net_bps_total"]
    short_total = short_row["common_complete_net_bps_total"]
    side = 0
    if max(long_total, short_total) > 0:
        side = 1 if long_total >= short_total else -1
    return {"selected_side": side, "scheduled_sessions": len(dates), "common_complete_sessions": int(common.sum()),
            "excluded_date_ids": dates[~common].tolist(), "long": long_row, "short": short_row}
