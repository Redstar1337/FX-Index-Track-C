"""Compare Shopster entry quality and timing on the same development episodes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import subprocess

from . import cfd_quotes, paired_archive, shopster_cfd
from .shopster import WatchEnd, WatchEvent, WatchState, market, playbook, replay, watch_events
from .shopster_development import BEGIN, END, MINUTE, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _binding, _date, _digest, _watch_record, _write
from .shopster_outcomes import _session, _settings, _with_r
from .shopster_positions import REFERENCE_POLICY, ReferenceReplay, TradePath
from .shopster_replay import Outcome, booked_outcomes


POLICY = "shopster_fixed_episode_entry_compare_v1"
ARMS = ("early", "early_wick", "strict", "strict_wick", "wait_one")


@dataclass(frozen=True, slots=True)
class Episode:
    early: WatchState
    strict: WatchState | None
    wait: WatchState | None
    ended: WatchEnd | None


def roster(events: Iterable[WatchEvent], frame: int, start: datetime, end: datetime):
    watches = defaultdict(list)
    ends = {}
    for event in events:
        if isinstance(event, WatchEnd):
            ends[event.episode] = event
        elif event.eligible and event.signal.first.bar.start >= start and start <= event.decision < end:
            watches[event.episode].append(event)
    for ident, rows in watches.items():
        early = next((row for row in rows if row.early_route is not None), None)
        if early is None:
            continue
        strict = next((row for row in rows if row.decision >= early.decision and row.strict_route is not None), None)
        next_clock = early.decision + timedelta(minutes=frame)
        wait = next((row for row in rows if row.decision == next_clock), None)
        yield Episode(early, strict, wait, ends.get(ident))


def wick_response(row: WatchState, previous):
    side = row.signal.side
    candle = row.signal.decision.bar.bid
    prior = previous.bid.high if side == 1 else -previous.bid.low
    edge = max(prior, playbook._favorable(row.signal.retest, side))
    return side * candle.close - edge


@dataclass(frozen=True, slots=True)
class Action:
    order: WatchState | None
    result: Outcome
    path: TradePath | None = None


def _flat(reason, known=None):
    result = Outcome("CASH" if known else "UNSUPPORTED", reason, known, 0.0 if known else None)
    return Action(None, result)


def _wait_protection(engine, original, later):
    """Check only minutes completed after the early decision and before the order."""
    side, stop = original.signal.side, original.signal.stop
    tape = engine.minutes
    left = tape.next_index(original.decision - MINUTE)
    right = tape.next_index(later.decision - MINUTE)
    for index in range(left, right):
        slot = tape.slots[index]
        bar = slot.bar
        if bar is None or bar.known_at > later.decision:
            return _flat("WAIT_QUOTE_UNOBSERVED")
        quote, possible, certain, _ = engine._liquidation(bar, side)
        if side * (quote - stop) <= 0 or side * (certain - stop) <= 0:
            return _flat("WAIT_PROTECTION_TOUCHED", bar.known_at)
        if side * (possible - stop) <= 0:
            return _flat("WAIT_PROTECTION_POSSIBLE")
    return None


def _attempt(engine, original, order, cutoff, *, adjust=None):
    if order.decision >= cutoff:
        return _flat("ENTRY_AFTER_YEAR")
    if order.decision != original.decision:
        stopped = _wait_protection(engine, original, order)
        if stopped is not None:
            return stopped
        order = replace(order, signal=replace(order.signal, stop=original.signal.stop))
    path = engine.path(order, adjust=adjust) if adjust is not None else engine.path(order)
    result = path.outcome
    if path.entry is not None and path.entry.known_at >= cutoff:
        return Action(order, Outcome("UNSUPPORTED", "OPENING_AT_YEAR_BOUNDARY", None, None))
    if result.matured is not None and result.matured >= cutoff:
        disposition = "CENSORED" if result.opened else "UNSUPPORTED"
        result = Outcome(disposition, "YEAR_BOUNDARY", None, None, result.opened)
    return Action(order, result, path)


def compare_episode(engine, episode: Episode, candles_by_end, cutoff):
    early = episode.early
    signal = early.signal
    previous = candles_by_end.get(signal.decision.bar.start)
    if previous is None:
        raise ValueError("an early price turn requires its preceding completed candle")
    wick_gap = wick_response(early, previous)
    risk = engine.risk(early)
    actions = {"early": _attempt(engine, early, early, cutoff)}
    by_clock = {early.decision: actions["early"]}

    for name, later in (("strict", episode.strict), ("wait_one", episode.wait)):
        if later is not None:
            if later.decision not in by_clock:
                by_clock[later.decision] = _attempt(engine, early, later, cutoff)
            actions[name] = by_clock[later.decision]
        elif name == "strict":
            closed = episode.ended is not None and episode.ended.observed and episode.ended.decision < cutoff
            actions[name] = (_flat(episode.ended.reason, episode.ended.decision) if closed
                             else _flat("STRICT_WAIT_UNOBSERVED"))
        else:
            next_clock = early.decision + timedelta(minutes=signal.frame)
            available = next_clock < cutoff and next_clock in candles_by_end
            actions[name] = (_flat("NEXT_BAR_INELIGIBLE", next_clock) if available else _flat("NEXT_BAR_UNOBSERVED"))

    declined = _flat("FIRST_TRIGGER_WICK", early.decision)
    actions["early_wick"] = actions["early"] if wick_gap > 0 else declined
    actions["strict_wick"] = actions["strict"] if wick_gap > 0 else declined
    candle = signal.decision.bar
    spread = candle.ask.close - candle.bid.close
    cost = (engine.execution.round_trip_usd / engine.execution.contract.point_value_usd if engine.execution
            else spread + 2 * replay.FEE_RATE * candle.bid.close)
    a = playbook._adverse(signal.first, signal.side)
    c = playbook._adverse(signal.retest, signal.side)
    atr = signal.decision.wilder14
    price_range = candle.bid.high - candle.bid.low
    strict = episode.strict if episode.strict and episode.strict.decision < cutoff else None
    row = {"episode": early.episode, "decision": early.decision, "frame": signal.frame, "side": signal.side,
           "early_route": early.early_route, "strict_decision": strict.decision if strict else None,
           "strict_route": strict.strict_route if strict else None,
           "wick_clearance": wick_gap > 0, "wick_gap": wick_gap, "sweep": c < a,
           "retest_depth": signal.depth, "decision_depth": signal.depth_at(candle.bid.close),
           "reaction_over_atr": (playbook._favorable(signal.bounce, signal.side) - a) / atr if atr else None,
           "sweep_over_atr": max(0.0, a - c) / atr if atr else None,
           "body_fraction": signal.side * (candle.bid.close - candle.bid.open) / price_range if price_range else None,
           "close_location": ((candle.bid.close - candle.bid.low) if signal.side == 1
                              else (candle.bid.high - candle.bid.close)) / price_range if price_range else None,
           "incoming_macd": signal.incoming_main, "retest_macd": signal.retest_main,
           "first_quote_spread": spread, "in_entry_session": _session(early),
           "original_stop": signal.stop, "common_risk_usd": risk,
           "stop_distance_over_cost": signal.side * (candle.bid.close - signal.stop) / cost if cost > 0 else None,
           "a_available": early.a_available, "b_available": early.b_available}
    return row, actions


def _view(action, result, risk, has_fx_stress):
    path = action.path if action.result is result else None
    economic = result.net
    closed = result.status == "CLOSED" and economic is not None
    stressed = (path.stress_net_usd if closed and path is not None else economic) if has_fx_stress else None
    return {"decision": action.order.decision if action.order else None, "status": result.status,
            "reason": result.reason, "mature_at": result.matured, "opened": result.opened,
            "entry_at": path.entry.start if path and path.entry else None,
            "entry": path.entry.price if path and path.entry else None,
            "gross_usd": path.gross_usd if closed else None, "fees_usd": path.fees_usd if closed else None,
            "net_usd": economic, "net_r": _with_r(economic, risk),
            "stress_net_usd": stressed, "stress_net_r": _with_r(stressed, risk)}


def booked(plans, name):
    actions = {row["episode"]: arms[name] for row, arms in plans}
    orders = sorted((action.order for action in actions.values() if action.order is not None), key=lambda row: row.decision)
    return {row.episode: result for row, result in booked_outcomes(orders, lambda row: True,
                                                                 lambda row: actions[row.episode].result)}


def _code_head():
    git = ["git", "-C", str(Path(__file__).resolve().parents[1])]
    modified = subprocess.check_output([*git, "status", "--porcelain=v1", "--untracked-files=normal", "--",
                                        "fx_index", "framework/fx-baselines"], text=True)
    if modified:
        raise ValueError("commit the entry comparison before running")
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def run(pair, archive, out, start, end, frames=SIGNAL_FRAMES, *, validation=False):
    if pair not in SYMBOLS or start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0):
        raise ValueError("select one supported market and UTC clocks")
    window_ok = (start, end) == (VALIDATION, END) if validation else BEGIN <= start < end <= VALIDATION
    if not window_ok:
        raise ValueError("select a development window or the exact declared 2022 validation window")
    if not frames or len(set(frames)) != len(frames) or not set(frames) <= set(SIGNAL_FRAMES):
        raise ValueError("select distinct supported decision frames")
    cfd = pair in cfd_quotes.PROXIES
    bind = cfd_quotes.binding if cfd else _binding
    provenance, code = bind(pair, archive), _code_head()
    derive = shopster_cfd.derive if cfd else market.derive
    pip, tick = (cfd_quotes.POINT, cfd_quotes.TICK) if cfd else (.0001, .00001)
    settings = _settings(pair, stress=True)
    out.mkdir()
    coverage, counts = {}, defaultdict(int)
    block = 0
    positions = out / "episodes.jsonl.gz"
    with gzip.open(positions, "xt", encoding="utf-8", compresslevel=3) as stream:
        for block, minutes in enumerate(paired_archive.segments(pair, archive, start, end, coverage), 1):
            for frame in frames:
                candles = derive(minutes, frame)
                events = watch_events(candles, pip=pip, tick=tick, record_features=validation)
                by_year = defaultdict(list)
                for episode in roster(events, frame, start, end):
                    by_year[episode.early.decision.year].append(episode)
                if not by_year:
                    continue
                candles_by_end = {slot.bar.end: slot.bar for slot in candles.slots if slot.bar is not None}
                anchor_engine = ReferenceReplay(minutes, candles, settings["base"], tick=tick)
                for case, execution in settings.items():
                    engine = copy(anchor_engine)
                    engine.execution = execution
                    for year, episodes in by_year.items():
                        cutoff = min(end, datetime(year + 1, 1, 1, tzinfo=end.tzinfo))
                        plans = [compare_episode(engine, episode, candles_by_end, cutoff) for episode in episodes]
                        books = {name: booked(plans, name) for name in ARMS}
                        for episode, (row, arms) in zip(episodes, plans, strict=True):
                            risk, ident = row["common_risk_usd"], row["episode"]
                            if validation and case == "base":
                                first = episode.early
                                row["first_watch"] = _watch_record(first)
                                bar = first.signal.decision.bar
                                if cfd and bar.ask.close == bar.bid.close:
                                    row["first_watch"]["features"]["spread_tr20"] = None
                            row.update(case=case, year=year, block=block,
                                       flat={name: _view(action, action.result, risk, not cfd) for name, action in arms.items()},
                                       book={name: _view(arms[name], books[name].get(ident, arms[name].result), risk, not cfd)
                                             for name in ARMS})
                            _write(stream, row)
                            counts[f"{frame}/{case}"] += 1
            if block % 100 == 0:
                print(f"{pair} blocks={block} through {minutes.slots[-1].start.isoformat()}", flush=True)

    if bind(pair, archive) != provenance or _code_head() != code:
        raise ValueError("the source or comparison code changed while running")
    receipt = {**provenance, "pair": pair, "policy": POLICY, "exit_policy": REFERENCE_POLICY,
               "head": code, "arms": ARMS, "frames": frames, "start": start, "end_exclusive": end,
               "blocks": block, "coverage": coverage, "counts": dict(counts), "ledger_sha256": _digest(positions),
               "window": "inspected_validation" if validation else "development",
               "execution": {case: cost.assumptions() if cost else "paired FX quotes and normalized USD notional"
                             for case, cost in settings.items()}, "fx_stress_valuation": not cfd}
    with (out / "RUN.json").open("x", encoding="utf-8") as stream:
        _write(stream, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=SYMBOLS)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=_date, default=BEGIN)
    parser.add_argument("--end", type=_date, default=VALIDATION)
    parser.add_argument("--validation", action="store_true", help="record decision features for the declared 2022 window")
    parser.add_argument("--frames", nargs="+", type=int, choices=SIGNAL_FRAMES, default=SIGNAL_FRAMES)
    options = parser.parse_args()
    result = run(options.pair, options.archive, options.out, options.start, options.end, tuple(options.frames),
                 validation=options.validation)
    print(json.dumps({"pair": result["pair"], "episode_counts": result["counts"]}), flush=True)


if __name__ == "__main__":
    main()
