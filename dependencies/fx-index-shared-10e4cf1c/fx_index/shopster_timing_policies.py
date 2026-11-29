"""Matched Shopster orders, held states and chronological booking."""

from collections import Counter, defaultdict
from itertools import groupby

from .shopster import playbook
from .shopster_action_replay import cash, unsupported
from .shopster_action_states import Branch, action_view, held_features
from .shopster_drive_minutes import _price_response, _reading


ENTRY_ARMS = ("cash", "strict", "first_eligible", "price_response", "response_stretch",
              "response_decay", "response_both")
EXIT_ARMS = ("hold", "close_now", "wait_for_response")


def select_entries(parent, points, approaches):
    eligible = [row for row in parent.rows if row.eligible]
    price = next((row for row in eligible
                  if _price_response(row.signal, points[row.signal.decision.ordinal - 1])), None)
    strict = next((row for row in eligible if row.strict_route), None)
    rows = {"strict": strict, "first_eligible": eligible[0] if eligible else None, "price_response": price}
    geometry = {"stretch": None, "decay": None}
    if price is not None:
        signal = price.signal
        point = signal.decision
        shape = _reading(signal, points, approaches)
        if shape is not None:
            prior = points[point.ordinal - 1]
            geometry = {
                "stretch": shape.macd_excursion if shape.prior_extreme < 0 else 0.0,
                "decay": shape.retest_decay > 0 and signal.side * (point.macd - prior.macd) > 0,
            }
    return rows, geometry


def _order_view(parent, row, evidence, execution, intervention_at=None):
    path = evidence.trace.trade
    view = action_view(Branch(path.outcome, row, evidence.trace), parent.risk, True, execution=execution)
    view.update(flat_at=evidence.flat_at, flat_reason=evidence.flat_reason, intervention_at=intervention_at)
    if evidence.flat_at is not None and evidence.flat_at < row.decision:
        raise ValueError("Order flat proof precedes its own intent")
    return view


def _cancelled(outcome):
    return {"order_decision": None, "status": outcome.status, "reason": outcome.reason,
            "mature_at": outcome.matured, "opened": False, "net_r": outcome.net, "flat_at": outcome.matured,
            "flat_reason": "NO_ORDER_SUBMITTED"}


def scenario_entry(engine, parent, row, *, strict=False):
    """Screen common signal intents using only protection evidence available at the intent."""
    activate = parent.activation
    bar = activate.signal.decision.bar
    if row.signal.stop != activate.signal.stop:
        raise ValueError("Timing arm tried to move the original stop")
    if row.signal.side * (engine.protection_mark(bar, row.signal.side) - row.signal.stop) <= 0:
        return _cancelled(cash("SCENARIO_STOP_AT_ACTIVATION", activate.decision)), ()
    retirement = engine.protection(activate, activate.decision, row.decision)
    if retirement:
        reason = "PARENT_PROTECTION_UNOBSERVED" if retirement.net is None else "PARENT_PROTECTION_TOUCHED"
        result = unsupported(reason) if retirement.net is None else cash(reason, retirement.matured)
        return _cancelled(result), ()
    evidence = engine.order(row, collect=strict)
    trade = evidence.trace.trade
    view = _order_view(parent, row, evidence, engine.execution)
    view["progress"] = engine.price_progress(row, trade, parent.risk) if trade.entry is not None else None
    view["depth"] = row.signal.depth_at(row.signal.decision.bar.bid.close)
    view["pre_zero"] = row.signal.side * row.signal.decision.macd < 0
    side = row.signal.side
    swept = playbook._adverse(row.signal.retest, side) < playbook._adverse(row.signal.first, side)
    view["retest_type"] = "sweep" if swept else "ordinary"
    if not strict or not evidence.trace.states:
        return view, ()
    return view, tuple(held_panel(parent, row, evidence, engine))


def held_panel(parent, row, evidence, engine):
    signed_low = leg_price = None
    base = Branch(evidence.trace.trade.outcome, row, evidence.trace)
    side = row.signal.side
    for state, values in held_features(parent, base):
        point = state.point
        clock = point.bar.end
        signed_main = side * point.macd
        signed_close = side * point.bar.bid.close
        if signed_low is None or signed_main <= signed_low:
            signed_low, leg_price = signed_main, signed_close
        else:
            leg_price = max(leg_price, signed_close)
        trial = engine.order(row, intervention=(clock, "CLOSE"))
        if trial.trace.trade.entry != evidence.trace.trade.entry:
            raise ValueError("The exit comparison changed its entry")
        yield {
            "decision": clock, "signed_main": signed_main, "signed_close": signed_close,
            "recovery_low": signed_low, "response_leg_best": leg_price, "units": state.units,
            "reference_pending": state.reference_pending, "values": values,
            "close": _order_view(parent, row, trial, engine.execution, intervention_at=clock),
        }


def exit_choices(states, reference, cut):
    """Anchor one mismatch event. Allow price catch-up through a causal rollover."""
    if cut is None:
        return None
    recovery_cut, response_cut = cut
    trigger_index = next((i for i, state in enumerate(states)
                          if (state["values"]["held_macd_recovery"] is not None
                              and state["values"]["held_price_response"] is not None
                              and state["values"]["held_macd_recovery"] >= recovery_cut
                              and state["values"]["held_price_response"] <= response_cut
                              and state["signed_main"] > state["recovery_low"])), None)
    if trigger_index is None:
        return None
    trigger = states[trigger_index]
    low = trigger["recovery_low"]
    peak = trigger["signed_main"]
    best_price = trigger["response_leg_best"]
    for state in states[trigger_index + 1:]:
        main = state["signed_main"]
        peak = max(peak, main)
        catchup = state["signed_close"] > best_price
        rolled = main <= low + (peak - low) / 2
        if catchup:
            reason = "CATCHUP_AND_ROLLOVER" if rolled else "CATCHUP_FIRST"
            return trigger, trigger["close"], reference, reason, state["decision"]
        if rolled:
            return trigger, trigger["close"], state["close"], "ROLLOVER_FIRST", state["decision"]
    return trigger, trigger["close"], reference, "NO_LATER_EVENT_WITNESSED", None


def book(choices, *, legacy_occupancy=False):
    """Apply only flat evidence known by the next decision clock."""
    counts = Counter()
    flows = defaultdict(float)
    chosen = []
    for parent, risk, path in choices:
        counts["parents"] += 1
        if path is None:
            counts["no_intent"] += 1
        elif path["order_decision"] is None:
            counts["no_order/" + path["reason"]] += 1
        else:
            chosen.append((parent, risk, path))
    chosen.sort(key=lambda item: (item[2]["order_decision"], item[0]))
    free_at, occupied_unknown = None, False
    ledger = []
    for clock, at_clock in groupby(chosen, key=lambda item: item[2]["order_decision"]):
        group = tuple(at_clock)
        if len({parent for parent, _, _ in group}) != len(group):
            raise ValueError("Repeated parent at one booking clock")
        for parent, risk, path in group:
            counts["intents"] += 1
            if occupied_unknown:
                status = "BLOCKED_FLAT_UNOBSERVED"
            elif free_at is not None and free_at > clock:
                status = "BLOCKED_BUSY"
            elif len(group) > 1:
                status = "CONFLICT"
            else:
                status = path["status"]
                counts["submitted"] += 1
                counts["opened"] += int(path["opened"])
                free_at = path["mature_at"] if legacy_occupancy else path["flat_at"]
                occupied_unknown = free_at is None
                if free_at is not None and free_at < clock:
                    raise ValueError("Book resolved before order")
                if path["net_r"] is None:
                    counts["payoff_unresolved"] += 1
                    counts["flat_proved_payoff_unresolved"] += int(free_at is not None)
                else:
                    counts["payoff_resolved"] += 1
                    counts["net_r"] += path["net_r"]
                    stress = path["stress_net_r"]
                    counts["cost_overlay_net_r"] += stress if stress is not None else path["net_r"]
                    if path["opened"]:
                        if path["mature_at"] is None or not path["exits"]:
                            raise ValueError("Resolved fill requires the realized exits")
                        counts["closed"] += 1
                        gross = sum(leg["gross_usd"] for leg in path["exits"]) / risk
                        fees = (path["entry_fee_usd"] + sum(leg["fee_usd"] for leg in path["exits"])) / risk
                        counts["gross_r_at_fills"] += gross
                        counts["explicit_fees_r"] += fees
                        flows[path["entry_known_at"]] -= path["entry_fee_usd"] / risk
                        for leg in path["exits"]:
                            flows[leg["known_at"]] += (leg["gross_usd"] - leg["fee_usd"]) / risk
            counts["disposition/" + status] += 1
            ledger.append((parent, status, path))
    equity = peak = drawdown = 0.0
    for _, cash_flow in sorted(flows.items()):
        equity += cash_flow
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    if abs(equity - counts["net_r"]) > 1e-8:
        raise ValueError("Booked cash flow did not reconcile")
    return dict(counts, resolved_drawdown_r=drawdown), ledger
