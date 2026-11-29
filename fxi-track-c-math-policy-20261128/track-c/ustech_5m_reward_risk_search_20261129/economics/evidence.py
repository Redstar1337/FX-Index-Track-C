"""Economic endpoints for the registered USTech development replay."""

import numpy as np

from replay import CANCELLED, ENTRY_UNKNOWN, EXIT_UNKNOWN, PRICED, UNAVAILABLE, require_same_dates, trade_metrics


BLOCK_DAYS = 28
BLOCK_ANCHOR = "2019-12-30"
DRAW_COUNT = 8192
RNG_SEED = 291129


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def _date_mask(result, date_mask):
    if date_mask is None:
        return np.ones(result.scheduled_session_count, dtype=bool)
    mask = np.asarray(date_mask)
    if mask.shape != result.unknown.shape or mask.dtype != bool:
        raise ValueError("date mask must be a boolean vector over the scheduled roster")
    return mask


def _session_pnl(identified, known, unresolved):
    known_total = float(known.sum())
    complete = identified[~unresolved]
    unresolved_count = int(unresolved.sum())
    all_mean = None
    drawdown = None
    if not unresolved_count and len(identified):
        all_mean = _mean(identified)
        cumulative = np.concatenate(([0.0], np.cumsum(identified)))
        drawdown = float(np.max(np.maximum.accumulate(cumulative) - cumulative))
    return {
        "all_scheduled_mean_net_bps": all_mean,
        "complete_session_mean_net_bps": _mean(complete),
        "complete_session_net_bps_total": float(complete.sum()),
        "full_schedule_known_net_bps_subtotal": known_total,
        "breakeven_mean_unresolved_residual_bps": -known_total / unresolved_count if unresolved_count else None,
        "max_arithmetic_drawdown_bps": drawdown,
    }


def _finite_stats(values):
    values = values[np.isfinite(values)]
    return {
        "count": len(values),
        "total_bps": float(values.sum()),
        "mean_bps": _mean(values),
        "min_bps": float(values.min()) if len(values) else None,
        "max_bps": float(values.max()) if len(values) else None,
    }


def summarize_book(result, eligible, date_mask=None):
    """Report the complete roster, priced-trade economics and unresolved exposure."""
    mask = _date_mask(result, date_mask)
    eligible_rows = np.asarray(eligible)
    schedule = result.schedule
    if eligible_rows.dtype != bool or eligible_rows.shape != schedule.decision_t.shape:
        raise ValueError("eligible must be a boolean policy-row mask")
    n_sessions = result.scheduled_session_count
    eligible_counts = np.bincount(schedule.row_session_index[eligible_rows], minlength=n_sessions)
    active_counts = result.signal_counts[mask]
    complete_mask = mask & ~result.unknown
    orders = result.orders
    accepted = mask[orders.session_index]
    priced = accepted & (orders.status == PRICED)
    priced_sessions = orders.session_index[priced]
    cancellation_count = int((accepted & (orders.status == CANCELLED)).sum())
    entry_unknown_count = int((accepted & (orders.status == ENTRY_UNKNOWN)).sum())
    exit_unknown_count = int((accepted & (orders.status == EXIT_UNKNOWN)).sum())
    complete_no_fill = int((complete_mask & (result.priced_counts == 0)).sum())
    duration = (orders.release_t - orders.entry_t)[priced]
    duration_by_session = np.bincount(priced_sessions, weights=duration, minlength=n_sessions)
    complete_exposure_minutes = int(duration_by_session[complete_mask].sum())
    complete_scheduled_minutes = None
    if schedule.duration_minutes is not None:
        complete_scheduled_minutes = int(schedule.duration_minutes[complete_mask].sum())

    normal = {
        **_session_pnl(result.net_bps[mask], result.known_net_bps[mask], result.unknown[mask]),
        **trade_metrics(orders.net_bps[priced], priced_sessions),
    }
    stressed = {
        **_session_pnl(result.stress_bps[mask], result.known_stress_bps[mask], result.unknown[mask]),
        **trade_metrics(orders.stress_bps[priced], priced_sessions),
    }
    for pnl in (normal, stressed):
        pnl["profit_factor_is_infinite"] = pnl["wins"] > 0 and pnl["losses"] == 0

    gross = orders.gross_bps[priced]
    sided = orders.sided_bps[priced]
    net = orders.net_bps[priced]
    stress = orders.stress_bps[priced]
    stop_gap = orders.stop_gap_bps[priced]
    target_gap = orders.target_gap_bps[priced]
    nominal_ratio = orders.reward_risk[priced & np.isfinite(orders.reward_risk)]
    return {
        "coverage": {
            "scheduled_sessions": int(mask.sum()),
            "eligible_sessions": int((mask & (eligible_counts > 0)).sum()),
            "complete_sessions": int(complete_mask.sum()),
            "unknown_sessions": int((mask & result.unknown).sum()),
            "complete_cash_no_fill_sessions": complete_no_fill,
            "complete_priced_trade_sessions": int(complete_mask.sum()) - complete_no_fill,
            "scheduled_decisions": int(schedule.decision_counts[mask].sum()),
            "eligible_decisions": int(eligible_counts[mask].sum()),
            "unavailable_decisions": int((schedule.decision_counts[mask] - eligible_counts[mask]).sum()),
            "eligible_policy_passes": int((eligible_counts[mask] - active_counts).sum()),
            "nominated_signals": int(active_counts.sum()),
            "blocked_by_position_or_reservation": int(result.blocked_by_position_counts[mask].sum()),
            "blocked_after_unknown": int(result.blocked_by_unknown_counts[mask].sum()),
            "issued_orders": int(accepted.sum()),
            "cancelled_orders": cancellation_count,
            "entry_unknown_orders": entry_unknown_count,
            "exit_unknown_orders": exit_unknown_count,
            "priced_orders": int(priced.sum()),
            "unknown_date_ids": schedule.session_date_ids[mask & result.unknown].tolist(),
        },
        "normal": normal,
        "stressed_same_action": stressed,
        "costs_priced_trades": {
            "gross_midpoint": _finite_stats(gross),
            "sided_before_commission": _finite_stats(sided),
            "modeled_crossing_drag": _finite_stats(gross - sided),
            "commission_drag": _finite_stats(sided - net),
            "normal_total_drag": _finite_stats(gross - net),
            "additional_stress_drag": _finite_stats(net - stress),
            "stressed_total_drag": _finite_stats(gross - stress),
        },
        "realized_gaps_priced_trades": {
            "stop_trigger_gap_bps": _finite_stats(stop_gap),
            "adverse_stop_gap_count": int(np.count_nonzero(stop_gap > 0)),
            "signed_target_trigger_gap_bps": _finite_stats(target_gap),
            "adverse_target_gap_count": int(np.count_nonzero(target_gap < 0)),
            "favorable_target_gap_count": int(np.count_nonzero(target_gap > 0)),
        },
        "nominal_reward_risk_of_priced_trades": {
            "count": len(nominal_ratio),
            "mean": _mean(nominal_ratio),
            "min": float(nominal_ratio.min()) if len(nominal_ratio) else None,
            "max": float(nominal_ratio.max()) if len(nominal_ratio) else None,
        },
        "exposure": {
            "priced_long_trades": int((priced & (orders.side == 1)).sum()),
            "priced_short_trades": int((priced & (orders.side == -1)).sum()),
            "priced_holding_minutes": int(duration.sum()),
            "mean_holding_minutes_per_priced_trade": _mean(duration),
            "max_holding_minutes_of_priced_trade": int(duration.max()) if len(duration) else None,
            "complete_session_exposure_minutes": complete_exposure_minutes,
            "complete_session_scheduled_minutes": complete_scheduled_minutes,
            "complete_session_exposure_fraction": _ratio(complete_exposure_minutes, complete_scheduled_minutes)
            if complete_scheduled_minutes is not None else None,
            "unresolved_positions_or_fills": entry_unknown_count + exit_unknown_count,
        },
    }


def paired_effect(left, right, date_mask=None, stress=False):
    """Calculate a paired contrast and the residual needed to overturn its full-schedule sign."""
    dates = require_same_dates(left, right)
    mask = _date_mask(left, date_mask)
    unresolved = (left.unknown | right.unknown) & mask
    paired_complete = ~unresolved & mask
    actual_left = left.stress_bps if stress else left.net_bps
    actual_right = right.stress_bps if stress else right.net_bps
    known_left = left.known_stress_bps if stress else left.known_net_bps
    known_right = right.known_stress_bps if stress else right.known_net_bps
    difference = actual_left[paired_complete] - actual_right[paired_complete]
    known_delta = float((known_left[mask] - known_right[mask]).sum())
    n_unresolved = int(unresolved.sum())
    return {
        "scheduled_sessions": int(mask.sum()),
        "complete_paired_sessions": int(paired_complete.sum()),
        "unresolved_sessions": n_unresolved,
        "unresolved_date_ids": dates[unresolved].tolist(),
        "all_scheduled_mean_delta_bps": _mean(difference) if not n_unresolved else None,
        "complete_paired_mean_delta_bps": _mean(difference),
        "full_schedule_known_delta_bps_subtotal": known_delta,
        "breakeven_mean_unresolved_delta_residual_bps": -known_delta / n_unresolved if n_unresolved else None,
    }


def matched_clock_edge(result, paths, date_mask=None, actions=None):
    """Compare nominated or issued orders against a blend on those same clocks."""
    dates = _date_mask(result, date_mask)
    if actions is None:
        orders = result.orders
        mask = dates[orders.session_index]
        selected_rows = orders.row[mask]
        selected_sides = orders.side[mask]
    else:
        policy = np.asarray(actions)
        if policy.shape != result.schedule.decision_t.shape or not np.all(np.isin(policy, (-1, 0, 1))):
            raise ValueError("actions for the matched diagnostic must align with policy rows")
        selected_rows = np.flatnonzero((policy != 0) & dates[result.schedule.row_session_index])
        selected_sides = policy[selected_rows]
    status = paths.status[selected_rows]
    unavailable = np.any(status == UNAVAILABLE, axis=1)
    resolved = np.all((status == PRICED) | (status == CANCELLED), axis=1)
    normal_blend = paths.net_bps[selected_rows[resolved]].mean(axis=1)
    stress_blend = paths.stress_bps[selected_rows[resolved]].mean(axis=1)
    key = (selected_rows[resolved], ((selected_sides[resolved] + 1) // 2).astype(int))
    normal_selected = paths.net_bps[key]
    stress_selected = paths.stress_bps[key]
    return {
        "selected_clocks": len(selected_rows),
        "resolved_two_side_attempts": int(resolved.sum()),
        "two_side_attempts_with_both_priced": int(np.all(status == PRICED, axis=1).sum()),
        "counterparty_side_unavailable_attempts": int(unavailable.sum()),
        "unresolved_two_side_attempts": int((~resolved & ~unavailable).sum()),
        "normal_selected_mean_bps": _mean(normal_selected),
        "normal_equal_side_blend_mean_bps": _mean(normal_blend),
        "normal_selected_minus_blend_mean_bps": _mean(normal_selected - normal_blend),
        "stressed_selected_mean_bps": _mean(stress_selected),
        "stressed_equal_side_blend_mean_bps": _mean(stress_blend),
        "stressed_selected_minus_blend_mean_bps": _mean(stress_selected - stress_blend),
    }


def simultaneous_intervals(session_date_ids, paired_differences):
    """Two-sided max-standardized intervals on resolved pairs with synchronized signs."""
    dates = np.asarray(session_date_ids)
    if dates.ndim != 1 or dates.dtype.kind not in "iu" or not len(dates) or np.any(np.diff(dates) <= 0):
        raise ValueError("intervals require ordered, unique integer scheduled date IDs")
    if not paired_differences:
        raise ValueError("name at least one registered contrast")
    anchor_id = int(np.datetime64(BLOCK_ANCHOR, "D").astype(np.int64))
    block_index = (dates - anchor_id) // BLOCK_DAYS
    if block_index[0] < 0:
        raise ValueError("evaluation schedule begins before the registered calendar anchor")
    block_count = int(block_index[-1]) + 1
    stats = {}
    scaled_scores = {}
    for name, difference in paired_differences.items():
        values = np.asarray(difference, dtype=float)
        if values.shape != dates.shape or np.any(np.isinf(values)):
            raise ValueError(f"invalid paired contrast {name}")
        present = np.isfinite(values)
        sample = values[present]
        point = _mean(sample)
        occupied = len(np.unique(block_index[present]))
        stat = {"paired_sessions": len(sample), "occupied_blocks": occupied, "mean_bps": point,
                "standard_error_bps": None, "lower_bps": None, "upper_bps": None, "inference_status": None}
        stats[name] = stat
        if len(sample) and np.all(sample == 0):
            stat.update(standard_error_bps=0.0, lower_bps=0.0, upper_bps=0.0, inference_status="constant_zero")
            continue
        if occupied < 2:
            stat["inference_status"] = "fewer_than_two_occupied_blocks"
            continue
        centered_scores = np.bincount(block_index[present], weights=sample - point, minlength=block_count)
        norm = float(np.linalg.norm(centered_scores))
        if norm == 0:
            stat["inference_status"] = "zero_block_variation"
            continue
        stat["standard_error_bps"] = norm / len(sample) * np.sqrt(occupied / (occupied - 1))
        stat["inference_status"] = "conditional_paired" if len(sample) != len(dates) else "complete_schedule"
        scaled_scores[name] = centered_scores / norm

    critical = None
    if scaled_scores:
        rng = np.random.default_rng(RNG_SEED)
        multipliers = 2.0 * rng.integers(0, 2, size=(DRAW_COUNT, block_count), dtype=np.int8) - 1.0
        maxima = np.abs(multipliers @ np.column_stack(list(scaled_scores.values()))).max(axis=1)
        critical = float(np.quantile(maxima, 0.95, method="higher"))
        for name in scaled_scores:
            stat = stats[name]
            distance = critical * stat["standard_error_bps"]
            stat["lower_bps"] = stat["mean_bps"] - distance
            stat["upper_bps"] = stat["mean_bps"] + distance
    return {
        "block_anchor_utc": BLOCK_ANCHOR,
        "block_days": BLOCK_DAYS,
        "block_count": block_count,
        "draws": DRAW_COUNT,
        "seed": RNG_SEED,
        "confidence_level": 0.95,
        "critical_max_abs_standardized_statistic": critical,
        "family_size": len(stats),
        "studentizable_contrasts": len(scaled_scores),
        "intervals": stats,
    }
