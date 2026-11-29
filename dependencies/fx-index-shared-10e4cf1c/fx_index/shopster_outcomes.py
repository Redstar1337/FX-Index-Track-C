"""Replay the shared Shopster reference exit and write booked outcomes and labels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path

from . import cfd_quotes, paired_archive, shopster_cfd
from .futures_costs import CONTRACTS, SCENARIOS, FuturesExecution
from .sessions import entry_sessions
from .shopster import RULE_POLICIES, WatchEnd, WatchState, attempts, market, replay, watch_events
from .shopster_development import BEGIN, END, MINUTE, SIGNAL_FRAMES, SYMBOLS, _binding, _date, _digest, _write
from .shopster_positions import REFERENCE_POLICY, STARTING_UNITS, ReferenceReplay, TradePath
from .shopster_replay import Outcome, action_labels, booked_outcomes


def _identity(row: WatchState) -> tuple[str, datetime]:
    return row.episode, row.decision


def _session(row: WatchState) -> bool:
    return bool(entry_sessions(row.decision, row.decision + MINUTE))


def _mature(outcome: Outcome, end: datetime) -> float | None:
    return outcome.net if outcome.matured is not None and outcome.matured < end else None


def _with_r(value: float | None, risk: float | None) -> float | None:
    return value / risk if value is not None and risk is not None and risk > 0 else None


def _trade_record(row: WatchState, outcome: Outcome, path: TradePath | None, end: datetime) -> dict:
    signal = row.signal
    risk = path.risk_usd if path is not None else None
    net = _mature(outcome, end)
    record = {"episode": row.episode, "decision": row.decision, "side": signal.side, "stop": signal.stop,
              "a_bar": signal.first.bar.start, "b_bar": signal.bounce.bar.start, "c_bar": signal.retest.bar.start,
              "status": outcome.status, "reason": outcome.reason, "known_at": outcome.matured,
              "opened": outcome.opened, "risk_usd": risk, "net_usd": net, "net_r": _with_r(net, risk)}
    if path is not None and path.entry is not None:
        record.update(entry=asdict(path.entry), entry_fee_usd=path.entry_fee_usd,
                      exits=[asdict(lot) for lot in path.exits],
                      units_remaining=STARTING_UNITS - sum(lot.units for lot in path.exits),
                      gross_usd=path.gross_usd if net is not None else None,
                      fees_usd=path.fees_usd,
                      stress_net_usd=path.stress_net_usd if net is not None else None,
                      conservative_stop=any(lot.kind == "STOP_TOUCH_BOUND" for lot in path.exits))
    return record


def _accumulate(summary: dict, key: tuple, record: dict) -> None:
    count = summary[key]
    count["attempts"] += 1
    count[record["status"]] += 1
    count["opened"] += int(record["opened"])
    if any(lot["kind"] == "REDUCE" for lot in record.get("exits", ())):
        count["partial_exits"] += 1
    if record.get("conservative_stop"):
        count["conservative_stops"] += 1
    net = record["net_usd"]
    if record["status"] != "CLOSED" or net is None:
        return
    count["matured_closed"] += 1
    count["positive_closed"] += int(net > 0)
    count["sum_closed_net_usd"] += net
    if record["net_r"] is not None:
        count["closed_with_risk"] += 1
        count["sum_closed_net_r"] += record["net_r"]


def _training_labels(rows, events, path_for, engine, cutoff, alpha, gamma, count, frame):
    for name, policy in RULE_POLICIES:
        for row, conflict in attempts(rows, policy):
            path = path_for(row, cache=True)
            outcome = path.outcome
            net = _mature(outcome, cutoff)
            target = _with_r(net, path.risk_usd)
            count["alpha_rows"] += 1
            count["alpha_supported"] += int(target is not None and not conflict)
            _write(alpha, {"frame": frame, "policy": name, "episode": row.episode, "decision": row.decision,
                           "status": outcome.status, "reason": outcome.reason, "mature_at": outcome.matured,
                           "in_entry_session": _session(row), "conflict": conflict, "risk_usd": path.risk_usd,
                           "net_r": target if not conflict else None})
    by_key = {_identity(row): row for row in rows if row.eligible}
    for item in action_labels(events, lambda row: path_for(row).outcome, mature_before=cutoff):
        row = by_key[item.episode, item.decision]
        risk = engine.risk(row)
        target = _with_r(item.enter_minus_wait, risk)
        count["gamma_rows"] += 1
        count["gamma_supported"] += int(target is not None)
        _write(gamma, {"frame": frame, "episode": item.episode, "decision": item.decision,
                       "strict_trigger": row.strict_route is not None, "earlier_trigger": row.early_route is not None,
                       "in_entry_session": _session(row), "enter_status": item.enter.status,
                       "wait_status": item.wait.status, "mature_at": item.mature_at, "risk_usd": risk,
                       "enter_minus_wait_r": target})


def _settings(pair: str, stress: bool):
    contract = next((item for item in CONTRACTS.values() if item.proxy == pair), None)
    if contract is None:
        return {"base": None}
    names = ("base", "stress") if stress else ("base",)
    return {name: FuturesExecution(contract, SCENARIOS[name]) for name in names}


def run(pair: str, source: Path, out: Path, start: datetime, end: datetime,
        *, frames: tuple[int, ...] = SIGNAL_FRAMES, labels: bool = False, stress: bool = False,
        batch_size: int = 16384) -> dict:
    if (pair not in SYMBOLS or start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0)
            or not BEGIN <= start < end <= END):
        raise ValueError("choose a known symbol and explicit UTC window inside development custody")
    if not frames or len(set(frames)) != len(frames) or not set(frames) <= set(SIGNAL_FRAMES):
        raise ValueError("choose distinct supported decision frames")
    cfd = pair in cfd_quotes.PROXIES
    bind = cfd_quotes.binding if cfd else _binding
    bound = bind(pair, source)
    derive = shopster_cfd.derive if cfd else market.derive
    pip, tick = (cfd_quotes.POINT, cfd_quotes.TICK) if cfd else (.0001, .00001)
    settings = _settings(pair, stress)
    coverage = {}
    summaries = defaultdict(Counter)
    label_counts = defaultdict(Counter)
    blocks = 0
    out.mkdir()
    with ExitStack() as stack:
        def stream(name):
            return stack.enter_context(gzip.open(out / f"{name}.jsonl.gz", "xt", encoding="utf-8", compresslevel=3))

        trades = stream("positions")
        if labels:
            alpha, gamma = stream("alpha-labels"), stream("gamma-entry-labels")
        for blocks, minutes in enumerate(paired_archive.segments(pair, source, start, end, coverage,
                                                                  batch_size=batch_size), 1):
            for frame in frames:
                candles = derive(minutes, frame)
                rows, events = [], []
                available_episodes = set()
                for event in watch_events(candles, pip=pip, tick=tick, record_features=False):
                    if isinstance(event, WatchEnd):
                        if event.episode in available_episodes:
                            events.append(event)
                    elif event.eligible and event.signal.first.bar.start >= start and start <= event.decision < end:
                        rows.append(event)
                        events.append(event)
                        available_episodes.add(event.episode)
                if not rows:
                    continue
                restricted = [row for row in rows if _session(row)]
                for case, execution in settings.items():
                    engine = ReferenceReplay(minutes, candles, execution, tick=tick)
                    saved_paths = {}

                    def path_for(row, *, cache=False):
                        key = _identity(row)
                        if key in saved_paths:
                            return saved_paths[key]
                        path = engine.path(row)
                        if cache:
                            saved_paths[key] = path
                        return path

                    def evaluate(row):
                        return path_for(row, cache=True).outcome

                    for name, policy in RULE_POLICIES:
                        for hours, candidates in (("all", rows), ("london_new_york", restricted)):
                            for row, outcome in booked_outcomes(candidates, policy, evaluate):
                                path = saved_paths.get(_identity(row))
                                if path is not None and path.outcome is not outcome:
                                    path = None
                                record = _trade_record(row, outcome, path, end)
                                record.update(frame=frame, block=blocks, policy=name, case=case, hours=hours,
                                              block_first_minute=minutes.slots[0].start,
                                              route=row.strict_route if name == "strict" else row.early_route)
                                key = frame, case, name, hours, row.decision.year
                                _accumulate(summaries, key, record)
                                if stress and not cfd:
                                    stressed = record.get("stress_net_usd")
                                    stress_record = dict(record, net_usd=stressed, net_r=_with_r(stressed, record["risk_usd"]))
                                    _accumulate(summaries, (frame, "stress", name, hours, row.decision.year), stress_record)
                                _write(trades, record)
                    if labels and case == "base":
                        _training_labels(rows, events, path_for, engine, end, alpha, gamma, label_counts[frame], frame)
            if blocks % 100 == 0:
                print(f"{pair} blocks={blocks} through {minutes.slots[-1].start.isoformat()}", flush=True)
    if bind(pair, source) != bound:
        raise ValueError("source binding changed during reference replay")
    result = {**bound, "pair": pair, "frames": frames, "start": start, "end_exclusive": end,
              "position_units": STARTING_UNITS, "scope": "independent start-flat observed coverage blocks",
              "exit_policy": REFERENCE_POLICY, "blocks": blocks, "coverage": coverage,
              "execution": {name: value.assumptions() if value else "paired FX quotes and normalized USD notional"
                            for name, value in settings.items()},
              "fx_stress_valuation": bool(stress and not cfd), "label_counts": label_counts,
              "book_results": [dict(frame=f, case=c, policy=p, hours=h, year=y, counts=counts)
                               for (f, c, p, h, y), counts in sorted(summaries.items())],
              "files": {path.name: {"bytes": path.stat().st_size, "sha256": _digest(path)} for path in out.iterdir()}}
    with (out / "RUN.json").open("x", encoding="utf-8") as receipt:
        _write(receipt, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=SYMBOLS, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=_date, required=True)
    parser.add_argument("--end", type=_date, required=True)
    parser.add_argument("--frames", nargs="+", type=int, choices=SIGNAL_FRAMES, default=SIGNAL_FRAMES)
    parser.add_argument("--labels", action="store_true")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    result = run(args.pair, args.archive, args.out, args.start, args.end, frames=tuple(args.frames),
                 labels=args.labels, stress=args.stress)
    print(json.dumps({"pair": args.pair, "blocks": result["blocks"], "label_counts": result["label_counts"]}), flush=True)


if __name__ == "__main__":
    main()
