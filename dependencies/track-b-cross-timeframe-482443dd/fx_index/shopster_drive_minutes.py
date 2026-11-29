"""Transfer the Shopster drive comparison to completed M1-derived signals."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict, replace
from datetime import timedelta
import gzip
from math import isclose
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import cfd_quotes, shopster_cfd
from .paired_archive import _tape
from .sessions import entry_sessions
from .shopster import WatchState, indicators, market, playbook, replay, watch_events
from .shopster_development import COLUMNS, MINUTE, SIGNAL_FRAMES, SYMBOLS, _binding, _digest, _ms, _schedule, _write
from .shopster_drive_pilot import _engine_commit, _sources
from .shopster_drive_timing import FEATURES, Shape, _efficiency, shape_scores
from .shopster_outcomes import _settings, _with_r
from .shopster_pilot_ticks import utc
from .shopster_positions import REFERENCE_POLICY, ReferenceReplay
from .shopster_retest_scores import COHORTS, ORDINARY, SWEEP, accepts, cut_for_budget
from .shopster_tick_pilot import _json


CALIBRATION = ("2016-05-09", "2017-02-13", "2018-05-14")
EVALUATION = ("2019-05-13", "2020-05-11", "2021-05-10")
POLICIES = ("price_only", "hard_macd", "price_shape", "full_shape")


def _minute_tapes(pair, archive, week, calendar, coverage):
    start = utc(week)
    end = start + timedelta(days=5)
    cfd = pair in cfd_quotes.PROXIES
    columns = cfd_quotes.COLUMNS if cfd else COLUMNS
    table = pq.read_table(archive, columns=list(columns), use_threads=False,
                          filters=[("minute_ms", ">=", _ms(start)), ("minute_ms", "<", _ms(end))])
    if not len(table) or any(column.null_count for column in table.columns):
        raise ValueError(f"No usable paired input for {pair} {week}")
    values = tuple(column.to_numpy() for column in table.columns)
    clocks = values[0]
    if np.any(np.diff(clocks) <= 0) or np.any(clocks % 60_000):
        raise ValueError("Expected ordered paired input at whole UTC minutes")
    valid = np.ones(len(clocks), dtype=bool) if cfd else np.isin(clocks, calendar) & ~values[-1]
    selected = np.flatnonzero(valid)
    coverage[week] = {"paired_minutes": len(clocks), "valid_minutes": len(selected),
                      "streamed_minutes": 0, "longest_segment_minutes": 0}
    for block in np.split(selected, np.flatnonzero(np.diff(clocks[selected]) != 60_000) + 1):
        if len(block) < 21:
            continue
        coverage[week]["streamed_minutes"] += len(block)
        coverage[week]["longest_segment_minutes"] = max(coverage[week]["longest_segment_minutes"], len(block))
        last = int(clocks[block[-1]]) + 60_000
        yield _tape(pair, [tuple(column[block] for column in values)], last if last < _ms(end) else None, cfd)


def _history(candles):
    history, points, approaches, pivots = deque(maxlen=7), {}, {}, {}
    for snap in indicators.snapshots(candles.slots, candles.minutes):
        point = snap.point
        if point is None:
            break
        if point.ordinal != len(points) + 1:
            raise ValueError("A minute transfer tape must hold one contiguous observation segment")
        points[point.ordinal] = point
        history.append(point)
        if len(history) < 7:
            continue
        group = tuple(history)
        directions = [side for side in (1, -1) if playbook._confirmed_turn(group, side)]
        if len(directions) == 1:
            side = directions[0]
            pivot = group[3]
            approaches[(pivot.ordinal, side)] = pivots.get(-side)
            pivots[side] = pivot
    return points, approaches


def _price_response(signal, previous):
    side, point = signal.side, signal.decision
    close, bar = side * point.bar.bid.close, point.bar.bid
    return (signal.depth >= .61 and playbook._in_entry_zone(signal.depth_at(bar.close))
            and point.ordinal > signal.retest.ordinal
            and close > max(side * bar.open, side * previous.bar.bid.close, side * signal.retest.bar.bid.close)
            and (playbook._adverse(signal.retest, side) >= playbook._adverse(signal.first, side)
                 or close > playbook._adverse(signal.first, side)))


def _reading(signal, points, approaches):
    side = signal.side
    a, b, c = (item.ordinal for item in (signal.first, signal.bounce, signal.retest))
    p = approaches.get((a, side))
    if p is None or a - p.ordinal > playbook.MAX_SETUP_BARS or signal.incoming_main is None:
        return None
    before = points.get(p.ordinal - 1)
    if before is None or not before.tr20:
        return None
    scale = before.tr20
    first = min(side * points[i].macd for i in range(p.ordinal, a + 1))
    if not isclose(first, signal.incoming_main, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Minute approach differs from the pinned watch")
    a_price = playbook._adverse(signal.first, side)
    b_price = playbook._favorable(signal.bounce, side)
    span = b_price - a_price
    comparable = [side * points[i].macd for i in range(b + 1, c + 1)
                  if playbook._retracement(b_price, span, playbook._adverse(points[i], side)) >= .61]
    second = min([side * signal.retest.macd, *comparable])
    drive = [points[i].bar.bid.close for i in range(p.ordinal, a + 1)]
    reaction = [points[i].bar.bid.close for i in range(a, b + 1)]
    return Shape(p.ordinal, (playbook._favorable(p, side) - a_price) / scale, _efficiency(drive, -side),
                 span / scale, _efficiency(reaction, side), (side * p.macd - first) / scale,
                 (second - first) / scale, first, second, len(comparable))


def _first_responses(candles, week, pip, tick):
    anchor_day = utc(week) + timedelta(days=1)
    points, approaches = _history(candles)
    selected = set()
    for row in watch_events(candles, pip=pip, tick=tick, record_features=False):
        if not isinstance(row, WatchState) or row.decision < anchor_day:
            continue
        signal = row.signal
        point, side = signal.decision, signal.side
        parent = signal.first.bar.start, side
        if (not point.tr20 or parent in selected
                or not entry_sessions(row.decision, row.decision + MINUTE)):
            continue
        prior = points[point.ordinal - 1]
        if not _price_response(signal, prior):
            continue
        selected.add(parent)
        e = signal.incoming_main
        rebound = max(side * points[i].macd for i in range(signal.first.ordinal + 1, signal.bounce.ordinal + 1))
        hard = e is not None and e < 0 and rebound > e and side * signal.retest.macd > e and side * point.macd > side * prior.macd
        kind = SWEEP if playbook._adverse(signal.retest, side) < playbook._adverse(signal.first, side) else ORDINARY
        shape = _reading(signal, points, approaches)
        yield replace(row, gate="ELIGIBLE"), kind, hard, shape


def _archive(data, pair):
    folder = "cfd-paired-m1-development-20261122" if pair in cfd_quotes.PROXIES else "shopster-paired-m1-development-20261122"
    return data / "derived/shopster" / folder / f"bars-{pair}.parquet"


def _sources_minutes():
    sources = _sources()
    for name in ("shopster_drive_minutes", "shopster_positions", "shopster_replay", "shopster_outcomes",
                 "paired_archive", "shopster_cfd", "shopster_development", "cfd_quotes", "futures_costs"):
        path = Path(__file__).with_name(name + ".py")
        sources[f"fx_index/{path.name}"] = _digest(path)
    sources["docs/SHOPSTER_MINUTE_TRANSFER.md"] = _digest(Path(__file__).parent.parent / "docs/SHOPSTER_MINUTE_TRANSFER.md")
    return sources


def _cases(data, weeks, coverage):
    calendar = _schedule(utc(weeks[-1]) + timedelta(days=5), np)
    for pair in SYMBOLS:
        cfd = pair in cfd_quotes.PROXIES
        derive = shopster_cfd.derive if cfd else market.derive
        pip, tick = (cfd_quotes.POINT, cfd_quotes.TICK) if cfd else (.0001, .00001)
        for week in weeks:
            start, end = _ms(utc(week)), _ms(utc(week) + timedelta(days=5))
            scope = calendar[calendar.searchsorted(start):calendar.searchsorted(end)]
            for minutes in _minute_tapes(pair, _archive(data, pair), week, scope, coverage.setdefault(pair, {})):
                for frame in SIGNAL_FRAMES:
                    candles = derive(minutes, frame)
                    rows = tuple(_first_responses(candles, week, pip, tick))
                    if rows:
                        yield pair, week, frame, tick, minutes, candles, rows


def _fit(data, coverage):
    results = []
    for *_, rows in _cases(data, CALIBRATION, coverage):
        results.extend((kind, hard, shape) for _, kind, hard, shape in rows)
    present = [shape for _, _, shape in results if shape is not None]
    reference = {field: sorted(getattr(shape, field) for shape in present) for field in FEATURES}
    if not present:
        raise ValueError("No supported calibration shapes")
    budget = Counter(kind for kind, hard, _ in results if hard)
    cuts = {}
    for cohort in COHORTS:
        shapes = [shape_scores(shape, reference) for kind, _, shape in results if kind == cohort and shape is not None]
        cuts[cohort] = {policy: {**cut_for_budget([row[i] for row in shapes], min(budget[cohort], len(shapes))),
                                "hard_intents": budget[cohort]}
                        for i, policy in enumerate(("price_shape", "full_shape"))}
    return {"calibration_opportunities": len(results), "supported_shapes": len(present), "reference": reference, "cutoffs": cuts}


def _outcome(engine, row):
    path = engine.path(row)
    outcome = path.outcome
    if path.entry is not None:
        if path.entry.start != row.decision + MINUTE or path.entry.known_at <= row.decision:
            raise ValueError("Invalid opening observation clock")
        if not playbook._in_entry_zone(row.signal.depth_at(path.entry.price)):
            raise ValueError("Replay filled outside the decision zone")
    return {"status": outcome.status, "reason": outcome.reason, "opened": outcome.opened,
            "exit_known_at": outcome.matured, "net_usd": outcome.net, "net_r": _with_r(outcome.net, path.risk_usd),
            "entry": asdict(path.entry) if path.entry is not None else None}


def _empty():
    return {"intent": 0, "filled": 0, "closed": 0, "positive": 0, "censored": 0, "net_r": 0.0, "removed_closed": 0,
            "removed_net_r": 0.0, "pre_zero_fills": 0}


def _count(stats, selected, result, pre_zero):
    closed = result["status"] == "CLOSED" and result["net_r"] is not None
    if selected:
        stats["intent"] += 1
        stats["filled"] += int(result["opened"])
        stats["pre_zero_fills"] += int(result["opened"] and pre_zero)
        stats["censored"] += int(result["opened"] and not closed)
        if closed:
            stats["closed"] += 1
            stats["positive"] += int(result["net_r"] > 0)
            stats["net_r"] += result["net_r"]
    elif closed:
        stats["removed_closed"] += 1
        stats["removed_net_r"] += result["net_r"]


def _evaluate(data, fit, destination, coverage):
    counters = {f"{pair}/{frame}/{scenario}": {policy: _empty() for policy in POLICIES}
                for pair in SYMBOLS for frame in SIGNAL_FRAMES for scenario in _settings(pair, stress=True)}
    policy_rows = 0
    with gzip.open(destination, "xt", encoding="utf-8", compresslevel=3) as stream:
        for pair, week, frame, tick, minutes, candles, rows in _cases(data, EVALUATION, coverage):
            for scenario, execution in _settings(pair, stress=True).items():
                engine = ReferenceReplay(minutes, candles, execution, tick=tick)
                stats = counters[f"{pair}/{frame}/{scenario}"]
                for row, kind, hard, shape in rows:
                    price, full = shape_scores(shape, fit["reference"])
                    cuts = fit["cutoffs"][kind]
                    rules = dict(zip(POLICIES, (True, hard, accepts(price, cuts["price_shape"]["cutoff"]),
                                                accepts(full, cuts["full_shape"]["cutoff"])), strict=True))
                    result = _outcome(engine, row)
                    signal = row.signal
                    pre_zero = signal.side * signal.decision.macd < 0
                    for policy, selected in rules.items():
                        _count(stats[policy], selected, result, pre_zero)
                    _write(stream, {"pair": pair, "frame": frame, "scenario": scenario, "week": week,
                                    "episode": row.episode, "decision": row.decision, "a_known_at": row.a_available,
                                    "b_known_at": row.b_available, "side": signal.side, "cohort": kind, "pre_zero": pre_zero,
                                    "depth_wick": signal.depth, "depth_decision": signal.depth_at(signal.decision.bar.bid.close),
                                    "risk_usd": engine.risk(row), "stop": signal.stop, "shape": asdict(shape) if shape else None,
                                    "price_shape": price, "full_shape": full, "selected": rules, "paired_result": result})
                    policy_rows += 1
    return counters, policy_rows


def run(data, out):
    out.mkdir(parents=True, exist_ok=False)
    head, sources = _engine_commit(), _sources_minutes()
    archives = {pair: (cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding)(pair, _archive(data, pair)) for pair in SYMBOLS}
    calibration_coverage = {}
    fit = _fit(data, calibration_coverage)
    fit_path = out / "calibration.json"
    _json(fit_path, {"engine_commit": head, "weeks": CALIBRATION, "coverage": calibration_coverage, **fit})
    print(f"Calibrated on {fit['calibration_opportunities']} first opportunities", flush=True)
    evidence, coverage = out / "episodes.jsonl.gz", {}
    results, rows = _evaluate(data, fit, evidence, coverage)
    for pair in SYMBOLS:
        bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
        if bind(pair, _archive(data, pair)) != archives[pair]:
            raise ValueError("Minute source changed during transfer")
    if _sources_minutes() != sources or _engine_commit() != head:
        raise ValueError("Engine source changed during transfer")
    _json(out / "RUN.json", {
        "engine_commit": head, "sources": sources, "archive_receipts": archives, "weeks": EVALUATION,
        "frames": SIGNAL_FRAMES, "coverage": coverage, "calibration_sha256": _digest(fit_path),
        "warmup": "completed signal TR20, confirmed pivots and prior TR20 at the approach for shape",
        "ledger_sha256": _digest(evidence), "ledger_rows": rows, "exit_policy": REFERENCE_POLICY,
        "costs": {pair: {key: value.assumptions() if value else {"fx_fee_rate": replay.FEE_RATE}
                         for key, value in _settings(pair, stress=True).items()} for pair in SYMBOLS},
        "counts": results,
    })
    print(f"Wrote {rows} matched episode and cost rows across all four markets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
