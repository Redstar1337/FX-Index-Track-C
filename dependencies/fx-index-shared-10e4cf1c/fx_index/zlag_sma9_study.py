"""Replay ZeroLag MACD and floating MACD alignment with a 9-SMA exit."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from . import cfd_quotes, dynamic_sleeves as native, sleeve_replay as replay
from .bars import FRAME_MINUTES
from .futures_costs import CONTRACTS, SCENARIOS, TICK_POINTS, FuturesExecution
from .hma_feature_math import _adx_ema, wilder_adx
from .shopster_development import SYMBOLS, VALIDATION, _binding
from .shopster_drive_minutes import _archive


FRAMES = ("1m", "3m", "5m", "10m", "15m", "30m", "1h", "2h", "4h")
FLOATING_SERIES = {
    "macd_line": "Close-based EMA61 minus EMA89, measured against the SMA89 of that MACD line",
    "hma_histogram": "61/89/37 MACD histogram measured against the SMA89 of that histogram",
}
FIRST = datetime(2018, 1, 1, tzinfo=timezone.utc)
HMA_LENGTH = 161
EXECUTION_DELAY_MINUTES = 1
ALIGNED, RECLAIM = 1, 2
NO_ORDER, NO_TOUCH, ENTRY_UNKNOWN, TOUCH_UNKNOWN, EXIT_UNKNOWN, WINDOW_END, CLOSED, ENTRY_AT_END = range(8)
STATES = ("no_order", "expired_unfilled", "entry_quote_missing", "possible_limit_touch",
          "exit_quote_missing", "window_end_open", "closed", "window_end_pending_entry")
EVENT = np.dtype([
    ("side", "i1"), ("state", "i1"), ("order_bar", "i8"), ("entry_minute", "i8"),
    ("exit_bar", "i8"), ("exit_minute", "i8"), ("held_signal_bars", "i4"),
    ("entry", "f8"), ("exit", "f8"), ("limit", "f8"),
    ("entry_spread", "f8"), ("exit_spread", "f8"), ("quote_gap", "?"),
])


def _dema(values, length):
    alpha = 2. / (length + 1)
    first = replay.smooth(values, alpha, 1)
    return first + (first - replay.smooth(first, alpha, 1))


def _indicators(close, high, low, floating_series, require_hma161=False):
    # The EMA and ADX seeds follow the project's source formulas. The bar
    # sequence here carries indicator state between observed completed candles.
    zlag = _dema(close, 12) - _dema(close, 24)
    fast, slow = replay.ema(close, 61), replay.ema(close, 89)
    if floating_series == "hma_histogram":
        macd, floating = replay.floating_macd(fast, slow)
    else:
        macd = fast - slow
        floating = replay._average(macd, np.ones(89))
    adx = wilder_adx(high, low, close, np.ones(len(close), dtype=np.bool_))
    ema1 = _adx_ema(adx)
    ema2 = _adx_ema(ema1)
    tema = 3 * ema1 - 3 * ema2 + _adx_ema(ema2)
    sma = replay._average(close, np.ones(9))
    use = (adx > tema) & np.isfinite(sma)
    delta = macd - floating
    signed = np.where(use & (zlag > 0) & (delta > 0), 1,
                      np.where(use & (zlag < 0) & (delta < 0), -1, 0)).astype(np.int8)
    hma = replay.hma(close, HMA_LENGTH) if require_hma161 else np.full(len(close), np.nan)
    hma_change = np.diff(hma, prepend=np.nan)
    if require_hma161:
        signed[~(signed * hma_change > 0.)] = 0
    return zlag, delta, adx, tema, sma, signed, macd, floating, hma, hma_change


def _completed_bars(minutes, width, end):
    clock, price = minutes.clock, minutes.prices
    start = np.flatnonzero(clock % width == 0)
    start = start[start + width <= len(clock)]
    last = start + width - 1
    complete = (clock[last] == clock[start] + width - 1) & (clock[last] + 1 < end)
    start, last = start[complete], last[complete]
    high = np.lib.stride_tricks.sliding_window_view(price["bid_high"], width)[start].max(axis=1)
    low = np.lib.stride_tricks.sliding_window_view(price["bid_low"], width)[start].min(axis=1)
    return clock[last] + 1, price["bid_close"][last], high, low


@njit
def _starts(signed, distance):
    events = np.zeros(len(signed), dtype=np.int8)
    previous = 0
    left_sma = False
    for i in range(len(signed)):
        side = signed[i]
        if side != previous:
            left_sma = False
            if side != 0:
                events[i] = ALIGNED
        if side != 0:
            offset = side * distance[i]
            if offset < 0.:
                left_sma = True
            elif offset > 0. and left_sma:
                events[i] = RECLAIM
                left_sma = False
        previous = side
    return events


def _next_adverse(distance, side):
    indices = np.arange(len(distance), dtype=np.int64)
    adverse = np.where(side * distance < 0., indices, len(distance))
    return np.minimum.accumulate(adverse[::-1])[::-1]


@njit
def _replay(decision, distance, sma, regime, starts, reasons, width, clock, sessions,
            block_ends, quotes, tick, end, passive, next_adverse):
    # One independent opportunity per fresh alignment or SMA reclaim. A resting
    # order gets at most one fill per opportunity, with a new limit each close.
    rows = np.zeros(len(starts), dtype=EVENT)
    rows["entry"][:] = np.nan
    rows["exit"][:] = np.nan
    rows["limit"][:] = np.nan
    rows["entry_spread"][:] = np.nan
    rows["exit_spread"][:] = np.nan
    rows["order_bar"][:] = -1
    rows["entry_minute"][:] = -1
    rows["exit_bar"][:] = -1
    rows["exit_minute"][:] = -1
    rows["held_signal_bars"][:] = -1
    for k in range(len(starts)):
        initial = starts[k]
        side = regime[initial]
        side_index = 0 if side == 1 else 1
        event = rows[k]
        event["side"] = side
        event["state"] = NO_ORDER
        fill = -1
        j = initial
        while j < len(decision) and regime[j] == side:
            if j > initial and reasons[j] != 0:
                break
            if passive and side * distance[j] <= 0.:
                j += 1
                continue
            scheduled = decision[j] + EXECUTION_DELAY_MINUTES
            slot = np.searchsorted(clock, scheduled)
            event["order_bar"] = j
            if passive:
                # Round toward the passive side of an executable tick.
                price = side * np.floor(side * sma[j] / tick + 1e-9) * tick
                event["limit"] = price
            if scheduled >= end:
                event["state"] = ENTRY_AT_END
                break
            if slot >= len(clock) or clock[slot] != scheduled:
                event["state"] = ENTRY_UNKNOWN
                break
            if passive:
                stop = block_ends[np.searchsorted(block_ends, slot, side="right")]
                working = min(width, end - scheduled)
                fill, actual, _, status, _, _ = replay._limit_order(
                    clock, quotes.opening[side_index], quotes.possible_touch[side_index],
                    quotes.assured_touch[side_index], sessions, 0, slot, stop,
                    working, price, -side * np.inf, side,
                )
                if status == replay.Status.LIMIT_POSSIBLE_ONLY:
                    event["state"] = TOUCH_UNKNOWN
                    break
                if status == replay.Status.LIMIT_CENSORED:
                    event["state"] = ENTRY_UNKNOWN
                    break
                if fill < 0:
                    event["state"] = NO_TOUCH
                    j += 1
                    continue
            else:
                fill, actual = slot, quotes.market[side_index][slot]
            event["entry"] = actual
            event["entry_minute"] = clock[fill]
            event["entry_spread"] = quotes.spread[fill]
            break
        if fill < 0:
            continue
        next_close = np.searchsorted(decision, clock[fill], side="right")
        event["state"] = WINDOW_END
        if next_close >= len(decision):
            continue
        opposite = next_adverse[side_index][next_close]
        if opposite == len(decision):
            continue
        event["exit_bar"] = opposite
        event["held_signal_bars"] = opposite - next_close + 1
        opening = decision[opposite] + EXECUTION_DELAY_MINUTES
        if opening >= end:
            continue
        slot = np.searchsorted(clock, opening)
        if slot >= len(clock) or clock[slot] != opening:
            event["state"] = EXIT_UNKNOWN
            continue
        event["exit_minute"] = opening
        event["exit"] = quotes.market[1 - side_index][slot]
        event["exit_spread"] = quotes.spread[slot]
        event["quote_gap"] = clock[slot] - clock[fill] != slot - fill
        event["state"] = CLOSED
    return rows


def _time_at(index, decision):
    return np.where(index >= 0, decision[np.maximum(index, 0)], -1)


def _statistics(group):
    status = group.state
    filled = group.entry_minute >= 0
    closed = group[status == "closed"]
    contiguous = closed[~closed.quote_gap]
    positive = closed[closed.net_bps > 0.]
    negative = closed[closed.net_bps < 0.]
    return {
        "opportunities": len(group), "orders": int((group.order_decision >= 0).sum()),
        "fills": int(filled.sum()), "closed": len(closed),
        "no_order": int((status == "no_order").sum()), "unfilled": int((status == "expired_unfilled").sum()),
        "unknown_entry": int(status.isin(("entry_quote_missing", "possible_limit_touch", "window_end_pending_entry")).sum()),
        "unknown_exit": int((filled & (status != "closed")).sum()),
        "net_bps": float(closed.net_bps.sum()), "gross_bps": float(closed.gross_bps.sum()),
        "mean_closed_bps": float(closed.net_bps.mean()) if len(closed) else None,
        "mean_per_opportunity_known_bps": float(closed.net_bps.sum() / len(group)) if len(group) else None,
        "win_rate": len(positive) / len(closed) if len(closed) else None,
        "mean_win_bps": float(positive.net_bps.mean()) if len(positive) else None,
        "mean_loss_bps": float(negative.net_bps.mean()) if len(negative) else None,
        "median_win_bars": float(positive.held_signal_bars.median()) if len(positive) else None,
        "median_loss_bars": float(negative.held_signal_bars.median()) if len(negative) else None,
        "continuous_closed": len(contiguous),
        "continuous_mean_bps": float(contiguous.net_bps.mean()) if len(contiguous) else None,
    }


def _add_records(output, data, axes):
    axis = axes[0] if len(axes) == 1 else axes
    for key, group in data.groupby(axis, observed=True, sort=True):
        coordinates = key if isinstance(key, tuple) else (key,)
        output.append({**dict(zip(axes, coordinates, strict=True)), **_statistics(group)})


def _logs(market, frame, decision, close, forecasts, minutes, quotes, costs, tick, begin, end):
    zlag, floating_delta, adx, tema, sma, regime, macd, floating_base, hma, hma_change = forecasts
    distance = close - sma
    reasons = _starts(regime, distance)
    starts = np.flatnonzero((reasons != 0) & (decision >= begin))
    adverse = (_next_adverse(distance, 1), _next_adverse(distance, -1))
    results = []
    for style in ("immediate", "sma9"):
        rows = _replay(decision, distance, sma, regime, starts, reasons, FRAME_MINUTES[frame], minutes.clock,
                       minutes.session, minutes.boundaries, quotes, tick, end, style == "sma9", adverse)
        gross, _, bps = native._pnl(rows, costs)
        if costs:
            gross = 10_000 * gross / (rows["entry"] * costs.contract.point_value_usd)
        else:
            gross *= 10_000
        order = _time_at(rows["order_bar"], decision)
        entry_sessions = native._session_flags(np.where(order < 0, decision[starts], order),
                                               FIRST, VALIDATION)
        years = pd.to_datetime(decision[starts], unit="m", utc=True).year
        results.append(pd.DataFrame({
            "market": market, "frame": frame, "entry_style": style,
            "episode_minute": decision[starts], "side": rows["side"],
            "trigger": np.where(reasons[starts] == ALIGNED, "alignment", "sma_reclaim"),
            "year": years, "session": entry_sessions,
            "episode_bid_close": close[starts], "episode_sma9": sma[starts],
            "zlag_main": zlag[starts], "floating_macd": floating_delta[starts],
            "closed_macd_value": macd[starts], "floating_base89": floating_base[starts],
            "adx14": adx[starts], "adx_tema789": tema[starts],
            "hma161": hma[starts], "hma161_change": hma_change[starts],
            "order_decision": order, "working_start": np.where(order >= 0, order + EXECUTION_DELAY_MINUTES, -1),
            "order_hma161_change": np.where(rows["order_bar"] >= 0, hma_change[np.maximum(rows["order_bar"], 0)], np.nan),
            "limit": rows["limit"],
            "entry_minute": rows["entry_minute"], "entry_price": rows["entry"],
            "exit_decision": _time_at(rows["exit_bar"], decision), "exit_minute": rows["exit_minute"],
            "exit_price": rows["exit"], "held_signal_bars": rows["held_signal_bars"],
            "exit_signal_bid_close": np.where(rows["exit_bar"] >= 0, close[np.maximum(rows["exit_bar"], 0)], np.nan),
            "exit_signal_sma9": np.where(rows["exit_bar"] >= 0, sma[np.maximum(rows["exit_bar"], 0)], np.nan),
            "quote_gap": rows["quote_gap"], "state": np.asarray(STATES)[rows["state"]],
            "gross_bps": gross, "net_bps": bps,
        }))
    return pd.concat(results, ignore_index=True)


def _json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, default=lambda val: val.item())
        stream.write("\n")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(data, out, markets=SYMBOLS, frames=FRAMES, floating_series="macd_line", *, require_hma161=False):
    if (not markets or not frames or len(set(markets)) != len(markets) or len(set(frames)) != len(frames)
            or not set(markets) <= set(SYMBOLS) or not set(frames) <= set(FRAMES)):
        raise ValueError("Select distinct markets and timeframes")
    if floating_series not in FLOATING_SERIES:
        raise ValueError("Select the MACD line or the native HMA histogram")
    begin, end = (native._epoch_minute(stamp) for stamp in (FIRST, VALIDATION))
    out.mkdir(parents=True, exist_ok=False)
    scores, yearly, sessions, triggers = [], [], [], []
    comparison, sources, coverage = [], {}, []
    path = out / "TRADES.parquet"
    writer = None
    try:
        for market in markets:
            archive = _archive(data, market)
            bound = cfd_quotes.binding if market in cfd_quotes.PROXIES else _binding
            source = bound(market, archive)
            minutes = native.read_minutes(market, archive, VALIDATION)
            contract = next((value for value in CONTRACTS.values() if value.proxy == market), None)
            costs = FuturesExecution(contract, SCENARIOS["base"]) if contract else None
            quotes = native.price_sides(minutes, costs)
            sources[market] = {"archive": str(archive), **source, "minutes": len(minutes.clock),
                               "first_minute": int(minutes.clock[0]), "last_minute": int(minutes.clock[-1]),
                               "costs": costs.assumptions() if costs else {"fx_fee_per_side": native.FX_FEE}}
            for frame in frames:
                decision, close, high, low = _completed_bars(minutes, FRAME_MINUTES[frame], end)
                series = _indicators(close, high, low, floating_series, require_hma161)
                measured = (decision >= begin) & np.isfinite(series[3])
                coverage.append({"market": market, "frame": frame, "observed_signal_bars": int((decision >= begin).sum()),
                                 "bars_with_warmed_adx_tema": int(measured.sum())})
                rows = _logs(market, frame, decision, close, series, minutes, quotes, costs,
                             TICK_POINTS if costs else .00001, begin, end)
                immediate = rows[rows.entry_style == "immediate"].reset_index(drop=True)
                resting = rows[rows.entry_style == "sma9"].reset_index(drop=True)
                if not immediate.episode_minute.equals(resting.episode_minute):
                    raise ValueError("Entry variants do not have the same opportunity roster")
                paired = immediate.net_bps.notna() & resting.net_bps.notna()
                extra_open = paired & (resting.entry_minute >= immediate.entry_minute) & (
                    resting.entry_minute < immediate.exit_minute)
                comparison.append({"market": market, "frame": frame, "priced_pairs": int(paired.sum()),
                                   "sma9_minus_immediate_mean_bps": float(
                                       (resting.net_bps[paired] - immediate.net_bps[paired]).mean()) if paired.any() else None,
                                   "sma9_fills_with_immediate_leg_open": int(extra_open.sum())})
                for axes, destination in ((["market", "frame", "entry_style"], scores),
                                          (["market", "frame", "entry_style", "side"], scores),
                                          (["market", "frame", "entry_style", "side", "year"], yearly),
                                          (["market", "frame", "entry_style", "side", "session"], sessions),
                                          (["market", "frame", "entry_style", "side", "trigger"], triggers)):
                    _add_records(destination, rows, axes)
                table = pa.Table.from_pandas(rows, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                writer.write_table(table)
                print(market, frame, f"{len(immediate):,} joint opportunities",
                      f"{int(immediate.net_bps.notna().sum()):,} immediate",
                      f"{int(resting.net_bps.notna().sum()):,} SMA9 closed", flush=True)
            if bound(market, archive) != source:
                raise ValueError(f"{market} archive changed during replay")
    finally:
        if writer is not None:
            writer.close()
    _json(out / "SUMMARY.json", {"market_frame": scores, "year": yearly, "session": sessions,
                                 "entry_trigger": triggers, "paired_entry_comparison": comparison})
    result = {"schema": 1, "git_commit": native._git_head(), "runner_sha256": _digest(Path(__file__)),
              "source_markets": sources, "frames": list(frames), "normal_costs": True,
              "floating_series": floating_series, "require_hma161": require_hma161,
              "first_signal_input_by_market": {
                  market: datetime.fromtimestamp(source["first_minute"] * 60, timezone.utc).isoformat()
                  for market, source in sources.items()
              },
              "first_decision": FIRST.isoformat(),
              "decision_end_exclusive": VALIDATION.isoformat(), "signal_coverage": coverage,
              "rules": {
                  "zlag": "First-value-seeded DEMA12 minus DEMA24 on Bid closes",
                  "floating_macd": FLOATING_SERIES[floating_series],
                  "adx": "Wilder ADX14 above its SMA-seeded TEMA789 in either direction",
                  "hma161": ("The completed Bid-close HMA161 must rise for longs and fall for shorts"
                             if require_hma161 else None),
                  "indicator_clock": "Fully observed UTC signal candles. State carries across observed candles between gaps.",
                  "entry": "One independent opportunity on new signed MACD alignment with ADX or on SMA9 reclaim while aligned.",
                  "immediate": "Market at the scheduled minute opening one minute after the observed decision close.",
                  "sma9": "Resting side-rounded limit at completed-bar SMA9 following a favorable-side close, refreshed each closed candle while aligned. One fill per opportunity.",
                  "exit": "First subsequent complete Bid close strictly on the adverse side of SMA9. Market at the scheduled opening one minute later.",
                  "gaps": "Entry touch or exact scheduled opening without a witness stays unknown. An observed later SMA close can prove its own exit. Report paths spanning earlier quote gaps separately.",
                  "cash": "Normal-cost net basis points per trade. Each opportunity can overlap others.",
              },
              "outputs": {"TRADES.parquet": _digest(path), "SUMMARY.json": _digest(out / "SUMMARY.json")}}
    _json(out / "RUN.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--markets", nargs="+", choices=SYMBOLS, default=SYMBOLS)
    parser.add_argument("--frames", nargs="+", choices=FRAMES, default=FRAMES)
    parser.add_argument("--floating-series", choices=FLOATING_SERIES, default="macd_line")
    parser.add_argument("--require-hma161", action="store_true",
                        help="Require rising HMA161 for longs and falling HMA161 for shorts on the signal timeframe.")
    args = parser.parse_args()
    run(args.data, args.out, args.markets, args.frames, args.floating_series, require_hma161=args.require_hma161)


if __name__ == "__main__":
    main()
