"""Adapt the frozen Fast Trend opportunities to the HMA and Shopster sweep."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from . import fast_trend_context as context, hma_feature_math as math, zlag_sma9_study as study
from .adx import ADX_BAND_MULTIPLIERS, TEMA_LENGTH
from .entry_clock import stable_keys
from .hma_native_feature_study import _rounds
from .pooling_fit import TAPE_COLUMNS, _validate_tape
from .pooling_registry import Batch, MARKETS, MENUS, OPTIONAL, YEARS, catalog_ids, register_plan, signature


STRATEGY = "fast_trend"
REFERENCES = ("ridge20", "hgb")


def _labels(rows):
    clock = rows.episode_minute.to_numpy(dtype=np.int64)
    entry, exit_at = (rows[name].to_numpy(dtype=np.int64) for name in ("entry_minute", "exit_minute"))
    expected = rows.target.to_numpy(dtype=float)
    net = rows.net_bps.to_numpy(dtype=float)
    maturity = rows.matures.to_numpy(dtype=np.int64)
    filled = entry >= 0
    nonfill = rows.state.isin(("no_order", "expired_unfilled")).to_numpy() & (maturity >= 0) & (expected == 0.)
    priced = np.isfinite(net)
    unit = rows.atr_bps.to_numpy(dtype=float)
    relative = rows.atr_cost_ratio.to_numpy(dtype=float)
    if not np.array_equal(priced, rows.state.eq("closed")) or not np.array_equal(maturity[priced], exit_at[priced] + 1):
        raise ValueError("The Fast Trend payoff no longer follows its frozen execution clock")
    if not np.array_equal(expected, np.where(nonfill, 0., net), equal_nan=True):
        raise ValueError("A booked Fast Trend payoff differs from its supervised label")
    tape = dict(zip(TAPE_COLUMNS, (
        stable_keys(clock), clock, clock.copy(), entry,
        np.where(filled, entry + 1, np.where(nonfill, maturity, -1)),
        np.where(priced, maturity, -1), rows.side.to_numpy(dtype=np.int8),
        np.where(filled, 1, np.where(nonfill, 0, -1)).astype(np.int8), net,
        unit, 1. / relative, rows.decision_session.to_numpy(dtype=np.uint8),
    ), strict=True))
    _validate_tape(tape, "Fast Trend source cell")
    return tape


@njit
def _t3(value, state):
    for stage in range(3):
        first = (1. / 3.) * value + (1. - 1. / 3.) * state[stage, 0]
        second = (1. / 3.) * first + (1. - 1. / 3.) * state[stage, 1]
        state[stage, 0], state[stage, 1] = first, second
        value = first + .63 * (first - second)
    return value


@njit
def _rads(close, adjacent):
    """The shared Shopster 21-close, 3/4 slowing and three-stage T3."""
    values = np.full((len(close), 2), np.nan)
    slowed = np.zeros(len(close))
    distance, span = np.zeros(3), np.zeros(3)
    k_state, d_state = np.zeros((3, 2)), np.zeros((3, 2))
    age = 0
    for i in range(len(close)):
        if not adjacent[i]:
            age = 0
            k_state.fill(0.)
            d_state.fill(0.)
        age += 1
        if age >= 21:
            window = close[i - 20:i + 1]
            low = window.min()
            j = (age - 21) % 3
            distance[j], span[j] = close[i] - low, window.max() - low
        if age >= 23:
            total = span.sum()
            slowed[i] = 100. * distance.sum() / total if total else 100.
        weighted = 0.
        if age >= 26:
            weighted = (slowed[i - 3] + 2. * slowed[i - 2] + 3. * slowed[i - 1] + 4. * slowed[i]) / 10.
        k, d = _t3(slowed[i], k_state), _t3(weighted, d_state)
        if age >= 23:
            values[i, 0] = k
        if age >= 26:
            values[i, 1] = d
    return values


def _extras(bars, frame):
    width = study.FRAME_MINUTES[frame]
    adjacent = np.r_[False, np.diff(bars.end) == width]
    previous = np.r_[bars.close[0], bars.close[:-1]]
    tr = np.maximum(bars.high, previous) - np.minimum(bars.low, previous)
    atr20 = study.replay._average(tr, np.ones(20))
    atr20 = np.where(atr20 > 0., atr20, np.nan)
    adx, tema = bars.series[2:4]
    deviation = pd.Series(adx).rolling(TEMA_LENGTH).std(ddof=0).to_numpy()
    position = (adx - tema) / np.where(deviation > 0., deviation, np.nan)
    rads = _rads(bars.close, adjacent)
    averages = {length: study.replay.smooth(bars.close, 2. / (length + 1), 1) for length in (89, 174, 729)}
    return adjacent, atr20, position, rads, averages, math.paths(bars.close, adjacent)


def _broad(rows, bars, extras, minutes):
    adjacent, atr20, position, rads, averages, path = extras
    clock = rows.episode_minute.to_numpy(dtype=np.int64)
    i = np.searchsorted(bars.end, clock)
    if not np.array_equal(bars.end[i], clock):
        raise ValueError("A Fast Trend feature lacks its completed signal bar")
    side = rows.side.to_numpy(dtype=np.int8)
    close, scale, actual_atr20 = bars.close[i], bars.atr[i], atr20[i]
    signed = side / scale
    k, d = rads[i].T
    last = np.maximum(0, i - 1)
    round_fields = _rounds(SimpleNamespace(minutes=minutes), close, actual_atr20, np.full(len(i), np.nan), side)
    return {
        **{f"shared_{name}": path[i, n] for n, name in enumerate(math.PATH_NAMES)},
        "shared_adx_tema_position": position[i],
        **{f"shared_adx_relative_band_{multiplier}": position[i] - multiplier for multiplier in ADX_BAND_MULTIPLIERS},
        "shared_rads_k": side * (k - 50.),
        "shared_rads_gap": side * (k - d),
        "shared_rads_change": np.where(adjacent[i], side * (k - rads[last, 0]), np.nan),
        **{f"shared_ema{length}_distance": np.where(i >= length - 1, (close - average[i]) * signed, np.nan)
           for length, average in averages.items()},
        **{f"shared_{key}": value for key, value in round_fields.items() if key.endswith("_atr20")},
    }


def _publish(root, source, rows, variant, market, frame, supplemental):
    directory = root / "panels" / STRATEGY / variant / market / frame
    directory.mkdir(parents=True, exist_ok=False)
    trade = _labels(rows)
    native = {key: rows[key].to_numpy(dtype=np.float32) for key in context.MENUS["cross_clock"]}
    features = {f"f__{key}": np.asarray(value, dtype=np.float32) for key, value in (native | supplemental).items()}
    quote_gap = rows.quote_gap.to_numpy(dtype=bool)
    table = pa.table({**trade, "quote_gap": quote_gap, **features})
    path = directory / "ROWS.parquet"
    pq.write_table(table, path, compression="zstd")
    menu = {"compact": [f"f__{key}" for key in context.MENUS["breadth"]], "broad": list(features)}
    support = {name: int(np.count_nonzero(trade["fill_label"] == value))
               for name, value in (("unfilled", 0), ("filled", 1), ("unknown_fill", -1))}
    support["priced"] = int(np.isfinite(trade["payoff"]).sum())
    study._json(directory / "PANEL.json", {
        "schema": 1, "strategy": STRATEGY, "variant": variant, "market": market, "frame": frame,
        "rows": len(rows), "menus": menu, "sha256": study._digest(path),
        "source": {**source, "decision_start": "2013-01-01", "holdout_start": "2022-01-01",
                   "payoff": "Normal-cost net bps with the original SMA9 exit", "unit": "Decision ATR14 in bps"},
    })
    return {"cohort": variant, "market": market, "frame": frame, "rows": len(rows), "support": support,
            "menus": {name: len(fields) for name, fields in menu.items()},
            "receipt_sha256": study._digest(directory / "PANEL.json")}


def build(root, panel, parent):
    seal = context._receipt(panel / "RUN.json")
    parent_run = context._receipt(parent / "RUN.json")
    parquet = panel / "PANEL.parquet"
    if study._digest(parquet) != seal["panel_sha256"] or study._digest(parent / "RUN.json") != seal["parent_study_sha256"]:
        raise ValueError("The previously verified Fast Trend inputs have changed")
    if not parent_run["normal_costs"] or not parent_run["require_hma161"] or parent_run["floating_series"] != "macd_line":
        raise ValueError("The sweep requires the verified normal-cost baseline")
    locations, reports = ["cohort", *context.TRADE_COLUMNS], []
    fields = list(dict.fromkeys([*locations, *context.MENUS["cross_clock"]]))
    cutoff = context.prior._minute("2022-01-01")
    for market, binding in parent_run["source_markets"].items():
        archive = Path(binding["archive"])
        source = study.cfd_quotes.binding if market in study.cfd_quotes.PROXIES else study._binding
        before = source(market, archive)
        if any(binding.get(k) != v for k, v in before.items()):
            raise ValueError("The Fast Trend quote archive changed")
        minutes = study.native.read_minutes(market, archive, study.VALIDATION)
        matches = pd.read_parquet(parquet, columns=fields, filters=[("market", "==", market)])
        for frame in context.FRAMES:
            bars = context._bars(minutes, frame, cutoff)
            additions = _extras(bars, frame)
            cell = matches[matches.frame.eq(frame)]
            for variant, rows in cell.groupby("cohort", sort=True):
                detail = {"source_market": before, "prior_panel_sha256": seal["panel_sha256"]}
                reports.append(_publish(root, detail, rows, variant, market, frame, _broad(rows, bars, additions, minutes)))
            print(market, frame, f"{len(cell):,} parent rows adapted", flush=True)
        if source(market, archive) != before:
            raise ValueError("The source changed during panel conversion")
    if sum(item["rows"] for item in reports) != seal["rows"] or study._digest(parquet) != seal["panel_sha256"]:
        raise ValueError("The converted panel differs from its frozen opportunities")
    study._json(root / "PANELS.json", {"git_head": study.native._git_head(), "source_sha256": seal["panel_sha256"],
                                      "rows": seal["rows"], "cells": reports})


def populations(cells, markets):
    for cell in cells:
        yield "standalone", (cell,)
    for clock in context.FRAMES:
        axis = tuple(f"{market}/{clock}" for market in markets if f"{market}/{clock}" in cells)
        if len(axis) > 1:
            yield "same_clock", axis
    for market in markets:
        axis = tuple(cell for cell in cells if cell.startswith(f"{market}/"))
        if len(axis) > 1:
            yield "market_all", axis
    if len(cells) > 1:
        yield "class_all", cells


def scheduled_catalogue(batch):
    return batch.stage == "catalogue" and batch.topology == "same_clock" and all(
        target.endswith("/5m") for target in batch.target_cells)


def batches(records):
    supported = {(cell["cohort"], cell["market"], cell["frame"]) for cell in records}
    for variant in context.COHORTS:
        for asset, markets in MARKETS.items():
            cells = tuple(f"{market}/{frame}" for market in markets for frame in context.FRAMES
                          if (variant, market, frame) in supported)
            for topology, members in populations(cells, markets):
                for year in YEARS:
                    for menu in MENUS:
                        yield Batch("reference", STRATEGY, variant, asset, topology, members, members, year, menu)
                        yield Batch("catalogue", STRATEGY, variant, asset, topology, members, members, year, menu)
                        if topology == "same_clock" and all(member.endswith("/5m") for member in members):
                            for target in members:
                                yield Batch("matched", STRATEGY, variant, asset, topology, members,
                                            (target,), year, menu, matched_target=target)
                        if topology == "standalone" and asset == "fx" and members[0].endswith("/5m"):
                            for cap in (3000, 6000, 12000):
                                yield Batch("curve", STRATEGY, variant, asset, topology, members, members, year, menu, cap=cap)


def _priority(batch):
    clock = batch.target_cells[0].rsplit("/", 1)[1]
    return ((0 if scheduled_catalogue(batch) else 100) + 20 * (clock != "5m")
            + 4 * ("standalone", "same_clock", "market_all", "class_all").index(batch.topology)
            + YEARS.index(batch.year))


def register(root, catalogue):
    panel = context._receipt(root / "PANELS.json")
    inventory, matrix = catalog_ids(catalogue)
    presets = tuple(name for name in inventory if name != OPTIONAL)
    if len(presets) != 117:
        raise ValueError("The compatible model catalogue differs from HMA and Shopster")
    for cell in panel["cells"]:
        directory = root / "panels" / STRATEGY / cell["cohort"] / cell["market"] / cell["frame"]
        receipt = directory / "PANEL.json"
        if study._digest(receipt) != cell["receipt_sha256"] or (
                study._digest(directory / "ROWS.parquet") != context._receipt(receipt)["sha256"]):
            raise ValueError("A published Fast Trend cell changed before registration")
    policy = {"schema": 1, "strategy": STRATEGY, "markets": MARKETS, "frames": context.FRAMES,
              "score_years": YEARS, "train_start_year": 2013, "calibration": "entire preceding calendar year",
              "model_catalogue_sha256": matrix, "catalogue": presets, "normal_costs": True,
              "assessed_through_exclusive": "2022-01-01", "panels_sha256": study._digest(root / "PANELS.json"),
              "reference_models": {STRATEGY: REFERENCES}, "menus": MENUS,
              "admission": "All reference populations, 117 presets on both 5m market pools across three variants and four years",
              "deferred": "Full off-anchor catalogue matrix registered for staged follow-up"}
    def admission(batch):
        if batch.stage != "catalogue":
            return [(name, "queued") for name in REFERENCES]
        status = "queued" if scheduled_catalogue(batch) else "staged_hold"
        return [(name, status) for name in presets]
    count = register_plan(root, batches(panel["cells"]), policy, _priority, admission)
    print(json.dumps({"new_batches": count, "catalogue_presets": len(presets), "policy_sha256": signature(policy)}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "register"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--catalogue", type=Path)
    args = parser.parse_args()
    if args.command == "build" and args.panel and args.parent:
        build(args.root, args.panel, args.parent)
    elif args.command == "register" and args.catalogue:
        register(args.root, args.catalogue)
    else:
        parser.error("Supply the immutable source receipts for the chosen command")


if __name__ == "__main__":
    main()
