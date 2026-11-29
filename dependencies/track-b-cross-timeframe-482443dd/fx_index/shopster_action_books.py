"""Book the first learned action chronologically on each sampled week."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby


@dataclass(frozen=True, slots=True)
class Choice:
    row: dict
    name: str
    path: dict

    @property
    def order_clock(self):
        return self.path["order_decision"]


def native_choice(rows):
    for _, row in rows:
        entry = row["actions"]["enter"]
        if row["native_strict_route"] and entry["feasible"] and entry["order_decision"]:
            return Choice(row, "strict", entry)
    return None


def entry_choice(rows, predictions):
    for index, row in rows:
        if row["state"] != "active":
            continue
        actions = row["actions"]
        # Cash is the common zero. Strictly positive scores are required to spend the attempt.
        options = [(0.0, "skip")]
        for name in ("wait", "enter"):
            if actions[name]["feasible"]:
                options.append((predictions[f"{name}_skip"][index], name))
        _, chosen = max(options, key=lambda pair: pair[0])
        return Choice(row, chosen, actions[chosen])
    return None


def held_choice(rows, predictions):
    for index, row in rows:
        actions = row["actions"]
        options = [(0.0, "hold")]
        for name in ("reduce", "close"):
            if actions[name]["feasible"]:
                options.append((predictions[f"{name}_hold"][index], name))
        _, name = max(options, key=lambda pair: pair[0])
        if name != "hold":
            return Choice(row, name, actions[name])
    return None


def _key(row):
    return row["pair"], row["frame"], row["scenario"], row["week"], row["parent"]


def parent_groups(rows, weeks):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        if row["week"] in weeks:
            grouped[_key(row)].append((index, row))
    for group in grouped.values():
        group.sort(key=lambda item: item[1]["decision"])
        if len({row["decision"] for _, row in group}) != len(group):
            raise ValueError("Conflicting duplicate action states")
    return grouped


def _cash_flow(path, risk, stressed):
    if path["net_r"] is None:
        return ()
    if stressed and path["stress_net_r"] is not None:
        return ((path["mature_at"], path["stress_net_r"]),)
    if not path["opened"]:
        return ()
    return (
        (path["entry_known_at"], -path["entry_fee_usd"] / risk),
        *((lot["known_at"], (lot["gross_usd"] - lot["fee_usd"]) / risk) for lot in path["exits"]),
    )


def book_week(choices, *, fx_stress=False):
    """A missing opening or a censored position blocks later intents in the week."""
    codes = Counter()
    flows = defaultdict(float)
    free_at, unresolved = None, False
    ordered = []
    for choice in choices:
        codes["parents"] += 1
        if choice is None:
            codes["no_intent"] += 1
            continue
        codes[f"policy_{choice.name}"] += 1
        if choice.order_clock is None:
            codes["unresolved_without_order" if choice.path["net_r"] is None else "cash_without_order"] += 1
            continue
        ordered.append(choice)
    ordered.sort(key=lambda item: (item.order_clock, item.row["parent"]))
    dispositions = []
    for clock, group in groupby(ordered, key=lambda item: item.order_clock):
        intents = tuple(group)
        if len({item.row["parent"] for item in intents}) != len(intents):
            raise ValueError("A parent issued multiple intents at one clock")
        for choice in intents:
            path = choice.path
            codes["intents"] += 1
            if unresolved or (free_at is not None and free_at > clock):
                status = "OCCUPIED"
            elif len(intents) > 1:
                status = "CONFLICT"
            else:
                codes["submitted"] += 1
                status = path["status"]
                free_at = path["mature_at"]
                unresolved = free_at is None
                value = path["net_r"]
                if path["opened"]:
                    codes["opened"] += 1
                if unresolved:
                    codes["unresolved_after_order"] += 1
                else:
                    if free_at < clock or value is None:
                        raise ValueError("Booked cash matured out of order")
                    codes["resolved"] += 1
                    final_value = path["stress_net_r"] if fx_stress and path["stress_net_r"] is not None else value
                    codes["resolved_net_r"] += final_value
                    for known, cash in _cash_flow(path, choice.row["risk_usd"], fx_stress):
                        flows[known] += cash
            codes[f"status/{status}"] += 1
            dispositions.append({
                "parent": choice.row["parent"], "choice": choice.name, "decision": choice.row["decision"],
                "order_decision": clock, "disposition": status, "path": path,
            })
    equity = peak = drawdown = 0.0
    for _, cash in sorted(flows.items()):
        equity += cash
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    if abs(equity - codes["resolved_net_r"]) > 1e-8:
        raise ValueError("Book cash does not reconcile to resolved paths")
    return dict(codes, resolved_realized_drawdown_r=drawdown), dispositions


def evaluate(flat_rows, held_rows, weeks, flat_models, held_models, runnable, write):
    """Keep entry and exit policies separate on their matching reference paths."""
    flat = parent_groups(flat_rows, weeks)
    held = parent_groups(held_rows, weeks)
    scopes = defaultdict(list)
    for key in flat:
        scopes[key[:-1]].append(key)
    result = {}
    for scope, keys in sorted(scopes.items()):
        pair, frame, scenario, week = scope
        native = {key: native_choice(flat[key]) for key in keys}
        variants = {"strict": list(native.values())}
        for name, predictions in flat_models.items():
            if (frame, name) in runnable["flat"]:
                variants[f"flat/{name}"] = [entry_choice(flat[key], predictions) for key in keys]
        for name, predictions in held_models.items():
            if (frame, name) in runnable["held"]:
                variants[f"held/{name}"] = [
                    held_choice(held.get(key, ()), predictions) or native[key] for key in keys
                ]
        for name, choices in variants.items():
            key = f"{pair}/{frame}/{scenario}/{week}/{name}"
            result[key], dispositions = book_week(choices)
            for row in dispositions:
                write({"pair": pair, "frame": frame, "scenario": scenario, "week": week, "policy": name, **row})
            if pair in ("EURUSD", "GBPUSD"):
                stress, _ = book_week(choices, fx_stress=True)
                result[f"{pair}/{frame}/fx_cost_overlay/{week}/{name}"] = stress
    return result
