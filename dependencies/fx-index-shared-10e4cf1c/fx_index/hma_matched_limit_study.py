"""Matched passive-limit controls and one paired HMA exit diagnostic."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import dynamic_sleeves as native, sleeve_replay as replay
from .entry_clock import year_minute
from .hma_diagnostics import END, FIRST, FRAMES, SLEEVES
from .hma_order_control import (
    CLOCK_FIELDS, bps, entry_paths, exit_paths, markouts, match_controls, match_key, paired_weeks,
    transfer_geometry,
)
from .native_a0 import _source
from .shopster_development import SYMBOLS, _digest
from .shopster_tick_pilot import _json


FROZEN = Path("derived/fx-index-research-goal-20261124")
DEFAULT_BASELINE = Path("derived/dynamic-sleeves/fib61-mirrored-20261123")
MATCHED_FRAMES = (*FRAMES, "30m", "1h")


def _finite_summary(series):
    values = series[np.isfinite(series)]
    if not len(values):
        return {"count": 0, "mean_bps": None}
    return {"count": len(values), "mean_bps": float(values.mean())}


def _report(events, values, frames, marks=None):
    data = {"intents": len(events), "states": {
        status.name: int(np.count_nonzero(events["status"] == status)) for status in replay.Status}}
    closed = values[events["status"] == replay.Status.CLOSED]
    data["known_intent"] = _finite_summary(values)
    data["settled"] = _finite_summary(closed)
    data["filled"] = int(np.count_nonzero(events["entry_minute"] >= 0))
    if len(closed):
        winners, losers = closed > 0, closed < 0
        age = (events["exit_minute"] - events["entry_minute"])[events["status"] == replay.Status.CLOSED] / frames
        data["settled"].update({
            "win_rate": float(winners.mean()),
            "winner": _finite_summary(closed[winners]),
            "loser": _finite_summary(closed[losers]),
            "median_bars_winner": float(np.median(age[winners])) if winners.any() else None,
            "median_bars_loser": float(np.median(age[losers])) if losers.any() else None,
        })
    if marks is not None:
        data["fill_markouts"] = {name: _finite_summary(array) for name, array in marks.items()}
    return data


def _params(market):
    """Past-only scale, calibrated without referencing realized trade returns."""
    market.atr20 = replay.smooth(market.bars.true_range, 1 / 20, 1)
    return 10_000 * market.atr20 / market.bars.close


def _leave_on_band(market, trend, limits, guards):
    """Match the earlier price-scale threshold, then let native band width vary it."""
    bars = market.bars
    prior = np.r_[np.nan, trend[:-1]]
    delta = trend - prior
    width = np.abs(limits[0] - guards[0])
    scale = np.divide(1e-4 * np.abs(prior), width, out=np.full(len(prior), np.nan), where=width > 0)
    earlier = (bars.decision >= year_minute(2013)) & (bars.decision < FIRST) & bars.adjacent & np.isfinite(scale)
    reference = scale[earlier]
    if not len(reference):
        raise ValueError("No pre-score observations calibrate the native-band threshold")
    multiple = float(np.median(reference))
    valid = bars.adjacent & np.isfinite(delta) & (width > 0) & np.isfinite(width)
    leave = native._signed(valid & (-delta > multiple * width), valid & (delta > multiple * width), "both")
    return leave, multiple, len(reference)


def _event_table(events, prefix):
    table = {}
    for field in ("working_start", "working_expiry", "known_at", "entry_minute", "exit_decision", "exit_minute",
                  "side", "status", "entry_kind", "possible_touch", "limit", "guard", "entry", "exit"):
        values = events[field].copy()
        table[prefix + field] = pa.array(values, mask=(values < 0) if field in CLOCK_FIELDS else None,
                                         from_pandas=values.dtype.kind == "f")
    return table


def _export(directory, frame, name, axis, signal, net, alternative, alt_net, other, controls, control_net,
            primary_marks, control_marks):
    path = directory / f"{frame}-{name}.parquet"
    # Each signal retains its own independent primary and challenger paths. Join
    # matched controls on signal_row without copying every field onto nonmatches.
    primary = {
        "signal_row": np.arange(len(axis)),
        "decision": axis,
        "native_net_bps": pa.array(net, from_pandas=True),
        **_event_table(signal, "native_"),
        "band_exit_decision": pa.array(alternative["exit_decision"], mask=alternative["exit_decision"] < 0),
        "band_exit_minute": pa.array(alternative["exit_minute"], mask=alternative["exit_minute"] < 0),
        "band_known_at": pa.array(alternative["known_at"], mask=alternative["known_at"] < 0),
        "band_exit": pa.array(alternative["exit"], from_pandas=True),
        "band_status": alternative["status"].copy(),
        "band_net_bps": pa.array(alt_net, from_pandas=True),
        **{field: pa.array(value, from_pandas=True) for field, value in primary_marks.items()},
    }
    control_path = directory / f"{frame}-{name}-placebo.parquet"
    placebo = {
        "signal_row": other,
        "decision": controls["decision"].copy(),
        "net_bps": pa.array(control_net, from_pandas=True),
        **_event_table(controls, ""),
        **{field: pa.array(value, from_pandas=True) for field, value in control_marks.items()},
    }
    for target, columns in ((path, primary), (control_path, placebo)):
        with target.open("xb") as handle:
            pq.write_table(pa.table(columns), handle, compression="zstd", compression_level=1)
    return {path.name: _digest(path), control_path.name: _digest(control_path)}


def _evaluate(market, sleeve, trend, bins, expected, directory, name):
    bars = market.bars
    enter, leave, limits, guards = sleeve
    score = (bars.decision >= FIRST) & (bars.decision < END)
    signals = np.flatnonzero(score & (enter != 0))
    if len(signals) != expected:
        raise ValueError("Reconstructed HMA opportunities differ from the frozen count")
    sides = enter[signals]
    from_side = (sides == -1).astype(np.int8)
    limit = np.where(from_side, limits[1][signals], limits[0][signals])
    guard = np.where(from_side, guards[1][signals], guards[0][signals])
    entries = entry_paths(market, signals, sides, limit, guard, END)
    native_exits = exit_paths(market, signals, entries, leave, END)
    costs = market.execution["base"]
    net = bps(native_exits, native._pnl, costs)
    expected_net, expected_known = market.labels(signals, sleeve, "all")
    if (not np.allclose(net, expected_net, equal_nan=True, atol=1e-7, rtol=1e-9)
            or not np.array_equal(native_exits["known_at"], expected_known)):
        raise ValueError(f"{name} independent replay diverged from the original label kernel")
    del expected_net, expected_known
    # Non-signals have no native HMA entry on either side. The control is
    # eligible on information known at its own decision, even if it later
    # has no executable opening or uncovers a data gap.
    warmed = (bars.adjacent & np.isfinite(trend) & np.isfinite(market.floating)
              & np.isfinite(limits[0]) & (guards[0] > 0) & (limits[0] > 0))
    pool = np.flatnonzero(score & (enter == 0) & warmed & (bins >= 0))
    control_match = np.full(len(signals), -1, dtype=np.int64)
    for side in (1, -1):
        include = np.flatnonzero((sides == side) & (bins[signals] >= 0))
        from_pool = match_controls(bins[signals[include]], bars.decision[signals[include]], bins[pool], bars.decision[pool])
        found = from_pool >= 0
        control_match[include[found]] = pool[from_pool[found]]
    pairs = np.flatnonzero(control_match >= 0)
    placebo = control_match[pairs]
    if np.any(enter[placebo]) or np.any(bins[signals[pairs]] != bins[placebo]):
        raise ValueError("The matching strata changed")
    control_limit, control_guard = transfer_geometry(
        bars.close[signals[pairs]], market.atr20[signals[pairs]], limit[pairs], guard[pairs],
        bars.close[placebo], market.atr20[placebo],
    )
    positive_geometry = (control_limit > 0) & (control_guard > 0)
    pairs, placebo = pairs[positive_geometry], placebo[positive_geometry]
    controls = entry_paths(market, placebo, sides[pairs], control_limit[positive_geometry],
                           control_guard[positive_geometry], END)
    control_exits = exit_paths(market, placebo, controls, leave, END)
    control_net = bps(control_exits, native._pnl, costs)

    alternative_leave, multiple, prior_count = _leave_on_band(market, trend, limits, guards)
    alternative = exit_paths(market, signals, entries, alternative_leave, END)
    alt_net = bps(alternative, native._pnl, costs)
    marks = markouts(market, entries, END, native.FX_FEE)
    control_marks = markouts(market, controls, END, native.FX_FEE)
    frame = market.frame_name
    files = _export(directory, frame, name, bars.decision[signals], native_exits, net, alternative, alt_net,
                    pairs, control_exits, control_net, marks, control_marks)

    fills = entries["entry_minute"] >= 0
    both_fills = fills[pairs] & (controls["entry_minute"] >= 0)
    clock, matched_clock = bars.decision[signals], bars.decision[signals[pairs]]
    paired_entry = {
        "matched_orders": paired_weeks(matched_clock, net[pairs], control_net),
        "matched_both_filled": paired_weeks(matched_clock[both_fills], net[pairs][both_fills], control_net[both_fills]),
        "matched_both_filled_markouts": {
            key: paired_weeks(matched_clock[both_fills], values[pairs][both_fills], control_marks[key][both_fills])
            for key, values in marks.items()},
        "control_pool": len(pool),
        "unmatched_signals": len(signals) - len(pairs),
    }
    return {
        "sleeve": name, "frame": frame, "files": files,
        "signal": _report(native_exits, net, market.frame, marks),
        "matched_signal": _report(native_exits[pairs], net[pairs], market.frame),
        "matched_control": _report(control_exits, control_net, market.frame, control_marks),
        "paired_entry": paired_entry,
        "band_exit": {"band_multiple": multiple, "pre_score_calibration_bars": prior_count,
                      "paired_confirmed_fills": paired_weeks(clock[fills], alt_net[fills], net[fills]),
                      "moved_exit_earlier": int(np.count_nonzero((alternative["exit_minute"] >= 0)
                                             & (alternative["exit_minute"] < native_exits["exit_minute"]))),
                      **_report(alternative, alt_net, market.frame)},
    }


def _gap_sample(frozen, receipt, market):
    path = frozen / "availability-gaps.jsonl"
    if _digest(path) != receipt["files"][path.name]:
        raise ValueError("The frozen physical gap census changed")
    with path.open(encoding="utf-8") as handle:
        candidates = [json.loads(line) for line in handle]
    clock = market.minutes.clock
    rows = []
    for low, high in ((1, 2), (2, 61), (61, 721), (721, None)):
        eligible = [row for row in candidates if FIRST <= row["start_minute"] < END
                    and row["end_minute_exclusive"] < END
                    and row["start_minute"] - 1 >= clock[0]
                    and row["end_minute_exclusive"] <= clock[-1]
                    and row["end_minute_exclusive"] - row["start_minute"] >= low
                    and (high is None or row["end_minute_exclusive"] - row["start_minute"] < high)]
        # Simple fixed, time-spread audit independent of strategy outcomes.
        keep = np.linspace(0, len(eligible) - 1, min(4, len(eligible)), dtype=int)
        for index in keep:
            row = eligible[index]
            start, end = row["start_minute"], row["end_minute_exclusive"]
            slot = int(np.searchsorted(clock, start))
            if slot == 0 or slot == len(clock) or clock[slot - 1] != start - 1 or clock[slot] != end:
                raise ValueError("The gap does not reconcile to adjacent observed minutes")
            opening = {name: float(market.minutes.prices[name][slot]) for name in ("bid_open", "ask_open")}
            closing = {name: float(market.minutes.prices[name][slot - 1]) for name in ("bid_close", "ask_close")}
            rows.append({**row, "gap_minutes": end - start, "pre_gap_last_close": closing,
                         "post_gap_first_open": opening, "interior_observations": 0})
    return rows


def run(data, baseline, pair, directory, frames, names):
    if len(set(frames)) != len(frames) or len(set(names)) != len(names):
        raise ValueError("Duplicate study cells")
    frozen_root = data / FROZEN
    readback = json.loads((frozen_root / "NATIVE_FROZEN_READBACK.json").read_bytes())
    frozen = frozen_root / "native-frozen" / pair
    frozen_run = readback["by_market"][pair]["run_sha256"]
    if _digest(frozen / "RUN.json") != frozen_run:
        raise ValueError("The frozen run receipt changed")
    receipt = json.loads((frozen / "RUN.json").read_bytes())
    market, roster, provenance, baseline_sha, verify_sha = _source(data, baseline, pair)
    if (market.binding != receipt["source_binding"] or provenance != receipt["reference_binding"]
            or baseline_sha != receipt["control_receipt_sha256"]):
        raise ValueError("Independent replay uses a different source or roster")
    hma = [item for item in roster if item[0] == "HMA" and item[1] in names]
    if set(names) != {item[1] for item in hma}:
        raise ValueError("The requested HMA sleeve set is unavailable")
    scorecard = frozen_root / "NATIVE_FROZEN_BOOKS.csv"
    scorecard_sha = _digest(scorecard)
    scored = pd.read_csv(scorecard)
    scored = scored[(scored.market == pair) & (scored.family == "HMA") & (scored.cohort == "all_hours")
                    & (scored.occupancy == "conservative")].set_index(["frame", "sleeve"]).scored_roster
    directory.mkdir(parents=True, exist_ok=False)
    ledger = directory / "ledger"
    ledger.mkdir()
    if pair in ("ES", "NQ"):
        _json(directory / "GAP_SAMPLE.json", _gap_sample(frozen, receipt, market))
    code_head = native._git_head()
    code = {name: _digest(Path(__file__).with_name(name)) for name in (
        "hma_matched_limit_study.py", "hma_order_control.py", "native_a0.py", "native_clock_study.py",
        "native_clock_labels.py", "dynamic_sleeves.py", "sleeve_replay.py",
    )}
    results = []
    for frame in frames:
        market.for_frame(frame, "HMA", hma, build_features=False)
        volatility = _params(market)
        # Early or adjacent-zero observations cannot supply matched HMA context.
        finite = np.isfinite(volatility) & (volatility > 0)
        bins = np.full(len(volatility), -1, dtype=np.int64)
        bins[finite] = match_key(market.bars.decision[finite], market.bars.session[finite], volatility[finite])
        for _, sleeve, a, b in hma:
            arrays = market.sleeve(a, b)
            outcome = _evaluate(market, arrays, market.trends[a], bins, int(scored.loc[(frame, sleeve)]),
                                ledger, sleeve)
            results.append(outcome)
            print(pair, frame, sleeve, outcome["signal"]["intents"], outcome["signal"]["filled"],
                  outcome["paired_entry"]["matched_orders"]["pairs"], flush=True)
    if (native._git_head() != code_head or _digest(scorecard) != scorecard_sha
            or _digest(frozen / "RUN.json") != frozen_run or market.bind(pair, market.archive) != market.binding
            or any(_digest(Path(__file__).with_name(name)) != value for name, value in code.items())):
        raise ValueError("The input or code changed during the run")
    result = {
        "market": pair, "code_commit": code_head, "code_digests": code, "reference_binding": provenance,
        "input_archive": market.binding, "baseline_receipt_sha256": baseline_sha,
        "baseline_verification_sha256": verify_sha, "frozen_run_sha256": frozen_run,
        "scorecard_sha256": scorecard_sha, "scope": [2018, 2021], "costs": receipt["execution"],
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "frames": frames, "sleeves": names, "cells": results,
        "cases": {"entry": "native HMA versus distinct matched no-HMA clocks within sleeve and side",
                  "exit": "native bps rule versus one past-calibrated contemporaneous native-band reversal",
                  "windows": "all hours, independent overlap, normal costs, contiguous source blocks"},
    }
    _json(directory / "RUN.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=tuple(SYMBOLS), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", choices=MATCHED_FRAMES, nargs="+", default=FRAMES)
    parser.add_argument("--sleeves", choices=SLEEVES, nargs="+", default=SLEEVES)
    args = parser.parse_args()
    run(args.data, args.baseline or args.data / DEFAULT_BASELINE, args.pair, args.out, args.frames, args.sleeves)
