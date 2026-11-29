"""Independent single-position replay and paired inference."""

from collections import Counter
from datetime import date
from math import ceil, sqrt

import numpy as np
import pandas as pd


KEY = ["date_id", "t", "config_id"]
SIDES = (-1, 1)
OBSERVED = (1, 4)
OUTCOMES = ["status", "entry_t", "release_t", "net_bps", "stress_bps", "target_first_lo", "target_first_hi"]


def close(actual, expected, name):
    if actual is None or expected is None:
        if actual is not expected:
            raise AssertionError((name, actual, expected))
    elif (isinstance(actual, (float, np.floating)) or isinstance(expected, (float, np.floating))):
        if not np.isclose(actual, expected, rtol=3e-11, atol=3e-10, equal_nan=True):
            raise AssertionError((name, actual, expected))
    elif actual != expected:
        raise AssertionError((name, actual, expected))


def compare_fields(reference, candidate, context):
    for name, value in reference.items():
        close(candidate[name], value, (context, name))


def average(values):
    return float(np.mean(values)) if len(values) else None


def trade_summary(priced, field="net_bps"):
    positive = priced[priced[field] > 0][field]
    negative = -priced[priced[field] < 0][field]
    n = len(priced)
    return {
        "priced_trades": n,
        "priced_trade_dates": int(priced.date_id.nunique()),
        "wins": len(positive),
        "losses": len(negative),
        "flat_trades": n - len(positive) - len(negative),
        "expected_net_bps_per_priced_trade": average(priced[field]),
        "average_net_win_bps": average(positive),
        "absolute_average_net_loss_bps": average(negative),
        "payoff_ratio": float(positive.mean() / negative.mean()) if len(positive) and len(negative) else None,
        "net_hit_rate": len(positive) / n if n else None,
        "profit_factor": float(positive.sum() / negative.sum()) if len(negative) else None,
    }


def nominate(short, long, eligible):
    # This formulation checks each side against both cash and the opposing side.
    short_wins = eligible & (short > np.maximum(long, 0))
    long_wins = eligible & (long > np.maximum(short, 0))
    return long_wins.astype(np.int8) - short_wins.astype(np.int8)


def paths_by_side(paths):
    sh = paths.loc[paths.side.eq(-1), ["t", *OUTCOMES]].set_index("t", verify_integrity=True).sort_index()
    lg = paths.loc[paths.side.eq(1), ["t", *OUTCOMES]].set_index("t", verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(sh.index, lg.index)
    return {-1: sh, 1: lg}


def run_policy(calls, sides, action):
    """A local state machine records every scheduled action and its actual disposition."""
    if not calls.t.is_monotonic_increasing or calls.t.duplicated().any():
        raise ValueError("calls must be keyed by increasing unique decision time")
    if not set(action) <= {-1, 0, 1} or (action[~calls.eligible] != 0).any():
        raise ValueError("invalid action or unavailable order")
    for s in SIDES:
        if not np.array_equal(calls.t, sides[s].index):
            raise ValueError("counterfactuals lack the complete call roster")
        if not np.array_equal(calls.eligible, sides[s].status != 0):
            raise ValueError("path book disagrees with the prior eligibility")
    counters = {}
    orders = []
    dispositions = []
    status_names = {1: "cancelled", 2: "entry_unknown", 3: "exit_unknown", 4: "priced"}
    matrices = {s: sides[s].to_numpy() for s in SIDES}
    for i, (day, t, eligible, side) in enumerate(zip(calls.date_id, calls.t, calls.eligible, action, strict=True)):
        if day not in counters:
            counters[day] = {"release": -1, "unknown": None, "known": 0., "stressed": 0., "counts": Counter()}
        current = counters[day]
        counts = current["counts"]
        counts["scheduled"] += 1
        counts["eligible"] += bool(eligible)
        if not side:
            state = "pass" if eligible else "unavailable"
        elif current["unknown"] is not None:
            state = "blocked_unknown"
        elif t <= current["release"]:
            state = "blocked_position"
        else:
            status, entry, release, net, stress, _, _ = matrices[side][i]
            state = status_names[status]
            if status in (2, 3):
                current["unknown"] = int(t), int(side), int(status)
            else:
                current["release"] = release
                current["known"] += net
                current["stressed"] += stress
            orders.append((int(day), int(t), int(side), int(status), int(entry), int(release), float(net), float(stress)))
        counts[state] += 1
        dispositions.append(state)
    records = []
    for day, d in counters.items():
        records.append({"date_id": day, "known_net": d["known"], "known_stress": d["stressed"],
                        "net": d["known"] if d["unknown"] is None else np.nan,
                        "stress": d["stressed"] if d["unknown"] is None else np.nan,
                        "unknown_key": d["unknown"], **d["counts"]})
    daily = pd.DataFrame(records).fillna({name: 0 for name in set(status_names.values()) |
                                         {"pass", "unavailable", "blocked_unknown", "blocked_position"}})
    for name in set(status_names.values()) | {"pass", "unavailable", "blocked_unknown", "blocked_position"}:
        if name not in daily:
            daily[name] = 0
    order = pd.DataFrame(orders, columns=["date_id", "t", "side", "status", "entry_t", "release_t", "net_bps", "stress_bps"])
    return daily.set_index("date_id", verify_integrity=True), order, np.array(dispositions)


def validate_metrics(daily, orders, report, name):
    complete = daily.net.notna()
    priced = orders.loc[orders.status.eq(4)]
    coverage = {
        "scheduled_sessions": len(daily),
        "eligible_sessions": int(daily.eligible.gt(0).sum()),
        "complete_sessions": int(complete.sum()),
        "unknown_sessions": int((~complete).sum()),
        "complete_cash_no_fill_sessions": int((complete & daily.priced.eq(0)).sum()),
        "complete_priced_trade_sessions": int((complete & daily.priced.gt(0)).sum()),
        "scheduled_decisions": int(daily.scheduled.sum()),
        "eligible_decisions": int(daily.eligible.sum()),
        "unavailable_decisions": int(daily.unavailable.sum()),
        "eligible_policy_passes": int(daily["pass"].sum()),
        "nominated_signals": int((daily.eligible - daily["pass"]).sum()),
        "blocked_by_position_or_reservation": int(daily.blocked_position.sum()),
        "blocked_after_unknown": int(daily.blocked_unknown.sum()),
        "issued_orders": len(orders),
        "cancelled_orders": int(daily.cancelled.sum()),
        "entry_unknown_orders": int(daily.entry_unknown.sum()),
        "exit_unknown_orders": int(daily.exit_unknown.sum()),
        "priced_orders": len(priced),
        "unknown_date_ids": daily.index[~complete].tolist(),
    }
    compare_fields(coverage, report["coverage"], (name, "coverage"))
    for branch, field, daily_field in (("normal", "net_bps", "net"), ("stressed_same_action", "stress_bps", "stress")):
        known_total = float(daily[f"known_{daily_field}"].sum())
        realized = daily.loc[complete, daily_field]
        cumulative = np.r_[0., np.cumsum(realized)]
        summary = {
            **trade_summary(priced, field),
            "all_scheduled_mean_net_bps": average(realized) if complete.all() else None,
            "complete_session_mean_net_bps": average(realized),
            "complete_session_net_bps_total": float(realized.sum()),
            "full_schedule_known_net_bps_subtotal": known_total,
            "breakeven_mean_unresolved_residual_bps": -known_total / int((~complete).sum()) if not complete.all() else None,
            "max_arithmetic_drawdown_bps": float(np.max(np.maximum.accumulate(cumulative) - cumulative))
            if complete.all() else None,
        }
        compare_fields(summary, report[branch], (name, branch))
    durations = priced.release_t - priced.entry_t
    exposure = {
        "priced_long_trades": int(priced.side.eq(1).sum()),
        "priced_short_trades": int(priced.side.eq(-1).sum()),
        "priced_holding_minutes": int(durations.sum()),
        "mean_holding_minutes_per_priced_trade": average(durations),
        "max_holding_minutes_of_priced_trade": int(durations.max()) if len(priced) else None,
    }
    compare_fields(exposure, report["exposure"], (name, "exposure"))
    return len(coverage) + 2 * len(summary) + len(exposure)


def common_selection(books):
    available = pd.DataFrame({tag: daily.net.notna() for tag, (daily, _) in books.items()}).all(axis=1)
    covered_dates = available.index[available]
    results = {}
    for tag, (daily, orders) in books.items():
        realised = daily.loc[covered_dates, "net"]
        priced = orders.loc[orders.status.eq(4) & orders.date_id.isin(covered_dates)]
        total = float(realised.sum())
        known = float(daily.known_net.sum())
        unknown = int(daily.net.isna().sum())
        results[tag] = {"scheduled_sessions": len(daily), "complete_sessions": len(daily) - unknown,
                        "unknown_sessions": unknown, "common_complete_sessions": len(covered_dates),
                        "common_complete_cash_no_fill_sessions": int((daily.loc[covered_dates, "priced"] == 0).sum()),
                        "common_complete_net_bps_total": total,
                        "common_mean_net_bps_per_session": average(realised),
                        "known_net_bps_total": known, "all_scheduled_net_bps_per_session": known / len(daily)
                        if not unknown else None, "all_scheduled_breakeven_mean_unresolved_residual_bps": -known / unknown
                        if unknown else None, **trade_summary(priced)}
    return results, available


def paired_pnl(a, b, stress=False):
    pd.testing.assert_index_equal(a.index, b.index)
    name = "stress" if stress else "net"
    pair = a[name] - b[name]
    unknown = pair.isna()
    known = float((a[f"known_{name}"] - b[f"known_{name}"]).sum())
    shared = [a_key == b_key and a_key is not None for a_key, b_key in
              zip(a.unknown_key, b.unknown_key, strict=True)]
    return pair, {"scheduled_sessions": len(pair), "complete_paired_sessions": int((~unknown).sum()),
                  "unresolved_sessions": int(unknown.sum()), "unresolved_date_ids": pair.index[unknown].tolist(),
                  "all_scheduled_mean_delta_bps": average(pair) if not unknown.any() else None,
                  "complete_paired_mean_delta_bps": average(pair.dropna()),
                  "full_schedule_known_delta_bps_subtotal": known,
                  "breakeven_mean_unresolved_delta_residual_bps": -known / int(unknown.sum()) if unknown.any() else None,
                  "identical_unknown_residual_candidates": sum(shared)}


def outcome_reach(calls, sh, lg):
    eligible = calls.eligible.to_numpy()
    low = np.maximum(sh.target_first_lo, lg.target_first_lo)[eligible]
    high = np.maximum(sh.target_first_hi, lg.target_first_hi)[eligible]
    if not ((high >= low) & low.isin([0., 1.]) & high.isin([0., 1.])).all():
        raise AssertionError("invalid first-target event bounds")
    group = calls.loc[eligible, ["date_id", "t"]].set_index("t")["date_id"]
    return pd.DataFrame({"date_id": group, "lo": low, "hi": high})


def score_brier(event, forecasts):
    f = forecasts.set_index("t", verify_integrity=True).loc[event.index]
    ordinary = f["ordinary"].to_numpy()
    augmented = f["augmented"].to_numpy()
    if not (np.isfinite(f[["ordinary", "augmented"]]).all().all()
            and f[["ordinary", "augmented"]].ge(0).all().all()
            and f[["ordinary", "augmented"]].le(1).all().all()):
        raise AssertionError("a required reach probability is absent or invalid")
    d0 = ordinary**2 - augmented**2
    d1 = (1-ordinary)**2 - (1-augmented)**2
    exact = event.lo.eq(event.hi)
    observed = np.where(event.lo == 0, d0, d1)
    adverse = np.where(exact, observed, np.minimum(d0, d1))
    favorable = np.where(exact, observed, np.maximum(d0, d1))
    return pd.DataFrame({"date_id": event.date_id, "adverse": adverse, "favorable": favorable,
                         "resolved": np.where(exact, observed, np.nan), "lo": event.lo, "hi": event.hi,
                         "ordinary_mean": ordinary, "augmented_mean": augmented,
                         "ordinary_brier": np.where(exact, (ordinary-event.lo)**2, np.nan),
                         "augmented_brier": np.where(exact, (augmented-event.lo)**2, np.nan)})


def signed_relative(inputs):
    return np.sign(inputs[0] - inputs[1])


def score_side(calls, sh, lg):
    eligible = calls.eligible.to_numpy()
    calls = calls.loc[eligible].set_index("t")
    payout = signed_relative((lg.net_bps, sh.net_bps))[eligible].to_numpy()
    a = signed_relative((calls.ordinary_long_bps, calls.ordinary_short_bps)).to_numpy()
    e = signed_relative((calls.plus_long_bps, calls.plus_short_bps)).to_numpy()
    chance = np.zeros(len(a))
    rows = pd.DataFrame({"date_id": calls.date_id})
    for name, left, right in (("ordinary_minus_chance", a, chance), ("augmented_minus_chance", e, chance),
                              ("augmented_minus_ordinary", e, a)):
        delta = np.array([.5 * y * (left-right) for y in (-1, 0, 1)])
        known = np.isfinite(payout)
        identified = .5 * payout * (left-right)
        rows[name+"_adverse"] = np.where(known, identified, delta.min(axis=0))
        rows[name+"_favorable"] = np.where(known, identified, delta.max(axis=0))
        rows[name+"_resolved"] = identified
    rows["known_relative"] = np.isfinite(payout)
    return rows


def calendar_bands(dates, series, draw_kind="integers"):
    """Repeat the declared common calendar multiplier family from first principles."""
    anchor = (date(2019, 12, 30)-date(1970, 1, 1)).days
    blocks = (np.asarray(dates, dtype=np.int64) - anchor) // 28
    total = blocks.max() + 1
    stats, denominators = {}, {}
    for name, raw in series.items():
        values = np.asarray(raw, dtype=float)
        ok = np.isfinite(values)
        values = values[ok]
        mu = average(values)
        occupied = len(set(blocks[ok]))
        info = dict(paired_sessions=len(values), occupied_blocks=occupied, mean_bps=mu,
                    standard_error_bps=None, lower_bps=None, upper_bps=None,
                    inference_status="fewer_than_two_occupied_blocks")
        stats[name] = info
        if len(values) and all(x == 0 for x in values):
            info.update(standard_error_bps=0., lower_bps=0., upper_bps=0., inference_status="constant_zero")
            continue
        if occupied < 2:
            continue
        totals = np.array([sum(values[blocks[ok] == b] - mu) for b in range(total)])
        s = sqrt(float(totals @ totals))
        if s == 0:
            info["inference_status"] = "zero_block_variation"
            continue
        denominators[name] = totals / s
        info.update(standard_error_bps=s / len(values) * sqrt(occupied/(occupied-1)),
                    inference_status="complete_schedule" if ok.all() else "conditional_paired")
    critical = None
    if denominators:
        rng = np.random.default_rng(291129)
        draws = (rng.integers(0, 2, size=(8192, total), dtype=np.int8).astype(float) * 2 - 1
                 if draw_kind == "integers" else rng.choice([-1., 1.], size=(8192, total)))
        maxima = np.max(np.column_stack([np.abs(draws @ v) for v in denominators.values()]), axis=1)
        critical = float(np.sort(maxima)[ceil(.95 * (len(maxima) - 1))])
        for name in denominators:
            info = stats[name]
            half = critical * info["standard_error_bps"]
            info.update(lower_bps=info["mean_bps"]-half, upper_bps=info["mean_bps"]+half)
    return critical, stats
