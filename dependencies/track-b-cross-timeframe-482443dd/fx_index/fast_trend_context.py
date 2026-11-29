"""Build causal Fast Trend features and the separate price-expansion roster."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import zlag_sma9_diagnostics as prior, zlag_sma9_study as study


FRAMES = study.FRAMES
COHORTS = ("alignment_market", "alignment_sma9", "price_expansion")
KEY = ["cohort", "market", "frame", "episode_minute", "side"]
GEOMETRY = ("range6_atr", "bar_expansion_atr", "signed_body_fraction", "breakout_distance_atr", "atr_cost_ratio")
OSCILLATOR_FIELDS = ("zlag", "zlag_change", "macd_line", "macd_average", "floating_margin", "floating_change")
BREADTH = tuple(f"{direction}_{name}" for direction in ("lower", "higher")
                for name in ("available", "zlag_agreement", "floating_agreement", "joint_agreement"))
OTHER_CLOCKS = tuple(f"mtf_{frame}_{name}" for frame in FRAMES for name in OSCILLATOR_FIELDS)
PRICE = (*prior.PRICE, *GEOMETRY)
NATIVE = (*prior.FULL, *GEOMETRY, "native_macd_line", "native_macd_average")
MENUS = {
    "price": PRICE,
    "native": NATIVE,
    "breadth": (*NATIVE, *BREADTH),
    "cross_clock": (*NATIVE, *BREADTH, *OTHER_CLOCKS),
}
TRADE_COLUMNS = (
    "market", "frame", "episode_minute", "side", "year", "decision_session", "state", "order_decision",
    "entry_minute", "exit_minute", "held_signal_bars", "quote_gap", "gross_bps", "net_bps", "target", "matures",
)


@dataclass(frozen=True)
class Bars:
    end: np.ndarray
    opening: np.ndarray
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    atr: np.ndarray
    series: tuple[np.ndarray, ...]


def _bars(minutes, frame, end):
    width = study.FRAME_MINUTES[frame]
    decision, close, high, low = study._completed_bars(minutes, width, end)
    if not len(decision):
        raise ValueError(f"No completed {frame} bars")
    slot = np.searchsorted(minutes.clock, decision - width)
    opening = minutes.prices["bid_open"][slot]
    yesterday = np.r_[close[0], close[:-1]]
    tr = np.maximum(high, yesterday) - np.minimum(low, yesterday)
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    series = study._indicators(close, high, low, "macd_line", True)
    return Bars(decision, opening, close, high, low, np.where(atr > 0., atr, np.nan), series)


def _range_geometry(bars, width):
    high = pd.Series(bars.high).rolling(6).max().shift(1).to_numpy()
    low = pd.Series(bars.low).rolling(6).min().shift(1).to_numpy()
    adjacent = np.zeros(len(bars.end), dtype=bool)
    adjacent[6:] = bars.end[6:] - bars.end[:-6] == 6 * width
    scale = np.where(adjacent, np.r_[np.nan, bars.atr[:-1]], np.nan)
    span = bars.high - bars.low
    body = (bars.close - bars.opening) / np.where(span > 0, span, np.nan)
    distance_up = (bars.close - high) / scale
    distance_down = (low - bars.close) / scale
    compression, expansion = (high - low) / scale, span / scale
    return compression, expansion, body, distance_up, distance_down


def expansion_side(geometry):
    compression, expansion, body, above, below = geometry
    expansion_bar = (compression <= 2.5) & (expansion >= 1.25)
    long = expansion_bar & (body >= .60) & (above > 0.) & (above <= 1.)
    short = expansion_bar & (body <= -.60) & (below > 0.) & (below <= 1.)
    return np.where(long, 1, np.where(short, -1, 0)).astype(np.int8)


def latest_complete(query, source, width):
    """Map to the latest completed candle and mask absent or stale endpoints."""
    if not len(source):
        return np.zeros(len(query), dtype=np.int64), np.zeros(len(query), dtype=bool)
    pointer = np.searchsorted(source, query, side="right") - 1
    index = np.maximum(pointer, 0)
    use = (pointer >= 0) & (query - source[index] < width)
    return index, use


def _oscillators(bars, index, width):
    zlag, floating, _, _, _, _, macd, average, *_ = bars.series
    prior_index = np.maximum(index - 1, 0)
    adjacent = (index > 0) & (bars.end[index] - bars.end[prior_index] == width)
    return np.column_stack((
        zlag[index], np.where(adjacent, zlag[index] - zlag[prior_index], np.nan),
        macd[index], average[index], floating[index],
        np.where(adjacent, floating[index] - floating[prior_index], np.nan),
    )) / bars.atr[index, None]


def context(query, side, frame, grids):
    columns = {}
    accumulators = {direction: np.zeros((len(query), 4), dtype=np.int8) for direction in ("lower", "higher")}
    actual_width = study.FRAME_MINUTES[frame]
    for source_frame, grid in grids.items():
        width = study.FRAME_MINUTES[source_frame]
        selected, available = latest_complete(query, grid.end, width)
        if source_frame == frame:
            if not available.all() or not np.array_equal(grid.end[selected], query):
                raise ValueError("A native feature is off its completed decision clock")
            signed = _oscillators(grid, selected, width) * side[:, None]
            columns["native_macd_line"], columns["native_macd_average"] = signed[:, 2], signed[:, 3]
            columns[f"mtf_{source_frame}_close_minute"] = np.full(len(query), -1, dtype=np.int64)
            for name in OSCILLATOR_FIELDS:
                columns[f"mtf_{source_frame}_{name}"] = np.full(len(query), np.nan)
            continue
        levels = _oscillators(grid, selected, width) * side[:, None]
        levels[~available] = np.nan
        columns[f"mtf_{source_frame}_close_minute"] = np.where(available, grid.end[selected], -1)
        columns.update({f"mtf_{source_frame}_{name}": levels[:, j] for j, name in enumerate(OSCILLATOR_FIELDS)})
        support = np.isfinite(levels[:, 0]) & np.isfinite(levels[:, 4])
        zero, floating = levels[:, 0] > 0, levels[:, 4] > 0
        group = accumulators["lower" if width < actual_width else "higher"]
        group += np.column_stack((support, support & zero, support & floating, support & zero & floating))
    for direction, (available, zero, floating, joint) in ((name, rows.T) for name, rows in accumulators.items()):
        denominator = np.where(available > 0, available, np.nan)
        columns[f"{direction}_available"] = available
        for name, votes in (("zlag_agreement", zero), ("floating_agreement", floating), ("joint_agreement", joint)):
            columns[f"{direction}_{name}"] = votes / denominator
    return pd.DataFrame(columns)


def _impulses(market, frame, bars, geometry, minutes, quotes, costs, start, end):
    width = study.FRAME_MINUTES[frame]
    side = expansion_side(geometry)
    i = np.flatnonzero((side != 0) & (bars.end >= start))
    if not len(i):
        return pd.DataFrame()
    signs = side[i]
    sma = bars.series[4]
    distances = bars.close - sma
    adverse = tuple(study._next_adverse(distances, sign) for sign in (1, -1))
    reasons = np.where(side != 0, study.ALIGNED, 0).astype(np.int8)
    orders = study._replay(bars.end, distances, sma, side, i, reasons, width, minutes.clock,
                           minutes.session, minutes.boundaries, quotes, study.TICK_POINTS if costs else .00001,
                           end, False, adverse)
    gross, _, net = study.native._pnl(orders, costs)
    gross = 10_000 * gross / (orders["entry"] * costs.contract.point_value_usd) if costs else 10_000 * gross
    closed = np.isfinite(net)
    book = pd.DataFrame({
        "market": market, "frame": frame, "episode_minute": bars.end[i],
        "side": signs, "trigger": "price_expansion", "year": pd.to_datetime(bars.end[i], unit="m", utc=True).year,
        "state": np.asarray(study.STATES)[orders["state"]], "order_decision": bars.end[i],
        "entry_minute": orders["entry_minute"], "exit_minute": orders["exit_minute"],
        "held_signal_bars": orders["held_signal_bars"], "quote_gap": orders["quote_gap"],
        "gross_bps": gross, "net_bps": net, "target": net, "matures": np.where(closed, orders["exit_minute"] + 1, -1),
        "adx14": bars.series[2][i],
    })
    if not np.array_equal(signs, orders["side"]) or not (
            signs[closed] * distances[orders["exit_bar"][closed]] < 0).all():
        raise ValueError("Price-expansion outcomes violated the frozen SMA9 exit")
    entered = book[book.entry_minute.ge(0)]
    assert entered.entry_minute.eq(entered.order_decision + 1).all()
    assert np.array_equal(bars.end[orders["exit_bar"][closed]] + 1, orders["exit_minute"][closed])
    fields, book["decision_session"] = prior._features(book, minutes, bars.end, bars.close, bars.high, bars.low,
                                                      bars.series, width, quotes.spread)
    fields.loc[bars.series[5][i] != signs, "alignment_age"] = 0.
    return pd.concat([book.drop(columns="trigger"), fields], axis=1, verify_integrity=True)


def _augment(rows, cohort, frame, bars, grids, geometry, costs):
    decision = rows.episode_minute.to_numpy(dtype=np.int64)
    side = rows.side.to_numpy(dtype=np.int8)
    index = np.searchsorted(bars.end, decision)
    if not np.array_equal(bars.end[index], decision):
        raise ValueError("An opportunity lacks its completed signal candle")
    compression, expansion, body, up, down = geometry
    if costs:
        estimate = 10_000 * costs.round_trip_usd / (bars.close[index] * costs.contract.point_value_usd)
    else:
        estimate = rows.spread_bps.to_numpy() + 20_000 * study.native.FX_FEE
    extra = context(decision, side, frame, grids)
    extra["range6_atr"], extra["bar_expansion_atr"] = compression[index], expansion[index]
    extra["signed_body_fraction"] = side * body[index]
    extra["breakout_distance_atr"] = np.where(side == 1, up[index], down[index])
    extra["atr_cost_ratio"] = rows.atr_bps.to_numpy() / np.where(estimate > 0., estimate, np.nan)
    frame_features = [field for field in MENUS["cross_clock"] if field not in TRADE_COLUMNS]
    merged = pd.concat([rows.reset_index(drop=True), extra], axis=1, verify_integrity=True)
    stamps = [f"mtf_{source}_close_minute" for source in FRAMES]
    return pd.concat([merged[list(TRADE_COLUMNS)].assign(cohort=cohort),
                      merged[frame_features].astype(np.float32), merged[stamps]], axis=1,
                     verify_integrity=True)[["cohort", *TRADE_COLUMNS, *frame_features, *stamps]]


def _receipt(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_original(path, market):
    names = list(dict.fromkeys(["entry_style", *TRADE_COLUMNS, *prior.FULL]))
    return pd.read_parquet(path, columns=names, filters=[("market", "==", market)])


def build(parent_dir, previous, out):
    parent_path = parent_dir / "RUN.json"
    parent, source = _receipt(parent_path), _receipt(previous / "RUN.json")
    if (not parent["require_hma161"] or parent["floating_series"] != "macd_line" or not parent["normal_costs"]
            or tuple(parent["frames"]) != FRAMES or source["parent_run_sha256"] != study._digest(parent_path)
            or parent["runner_sha256"] != study._digest(Path(study.__file__))):
        raise ValueError("Fast Trend context requires the original four-market SMA9 baseline")
    data = previous / "TRADE_PATHS_AND_INPUTS.parquet"
    digest = study._digest(data)
    if digest != source["outputs_sha256"][data.name]:
        raise ValueError("The original supervised tape has changed")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "PANEL.parquet"
    begin, end = (prior._minute(day) for day in ("2013-01-01", "2022-01-01"))
    total, writer, cells = 0, None, []
    try:
        for market, receipt in parent["source_markets"].items():
            archive = Path(receipt["archive"])
            bind = study.cfd_quotes.binding if market in study.cfd_quotes.PROXIES else study._binding
            bound = bind(market, archive)
            if any(receipt.get(name) != value for name, value in bound.items()):
                raise ValueError("Fast Trend context sources differ from the original")
            minute = study.native.read_minutes(market, archive, study.VALIDATION)
            contract = next((c for c in study.CONTRACTS.values() if c.proxy == market), None)
            costs = study.FuturesExecution(contract, study.SCENARIOS["base"]) if contract else None
            quotes = study.native.price_sides(minute, costs)
            previous_rows = _read_original(data, market)
            grids = {frame: _bars(minute, frame, end) for frame in FRAMES}
            for frame, bars in grids.items():
                geometry = _range_geometry(bars, study.FRAME_MINUTES[frame])
                original = previous_rows[previous_rows.frame.eq(frame)]
                cohorts = (
                    original[original.entry_style.eq("immediate")],
                    original[original.entry_style.eq("sma9")],
                    _impulses(market, frame, bars, geometry, minute, quotes, costs, begin, end),
                )
                for family, rows in zip(COHORTS, cohorts, strict=True):
                    if rows.empty:
                        continue
                    frame_rows = _augment(rows, family, frame, bars, grids, geometry, costs)
                    if frame_rows.duplicated(KEY).any() or frame_rows.episode_minute.ge(end).any():
                        raise ValueError("An opportunity duplicated its identity or crossed the cutoff")
                    frame_rows["row_id"] = np.arange(total, total + len(frame_rows), dtype=np.int64)
                    table = pa.Table.from_pandas(frame_rows, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                    writer.write_table(table)
                    total += len(table)
                    cells.append({"cohort": family, "market": market, "frame": frame, "rows": len(table),
                                  "forward_rows": int(rows.year.ge(2018).sum()), "unknown": int(rows.target.isna().sum())})
                print(market, frame, f"{len(cohorts[2]):,} price-expansion decisions across all years", flush=True)
            if bind(market, archive) != bound:
                raise ValueError("A market archive changed during feature construction")
    finally:
        if writer is not None:
            writer.close()
    if study._digest(data) != digest:
        raise ValueError("The original supervised tape changed during readback")
    study._json(out / "RUN.json", {
        "git_head": study.native._git_head(), "runner_sha256": study._digest(Path(__file__)),
        "parent_study_sha256": study._digest(parent_path), "original_panel_sha256": digest,
        "panel_sha256": study._digest(path), "rows": total, "cells": cells,
        "frames": FRAMES, "menus": MENUS, "cutoff_exclusive": study.VALIDATION.isoformat(),
        "feature_clock": "Latest complete bar, at or before decision, younger than its own nominal interval",
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.parent, args.previous, args.out)


if __name__ == "__main__":
    main()
