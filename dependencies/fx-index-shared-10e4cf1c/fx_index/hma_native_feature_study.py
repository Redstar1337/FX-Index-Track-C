"""Compare causal feature groups on the original independent native HMA orders."""

from argparse import ArgumentParser
from datetime import datetime, time, timedelta
from math import isqrt
from pathlib import Path
from zoneinfo import ZoneInfo
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import dynamic_sleeves as native, sleeve_replay as replay
from .entry_clock import CLOCK_COLUMNS, YEARS, decision_years, stable_keys, year_minute
from .hma_feature_math import PATH_NAMES, adx_columns, barrier_bars, paths, visible_zone_counts
from .hma_matched_limit_study import DEFAULT_BASELINE, MATCHED_FRAMES
from .hma_order_control import bps, entry_paths, exit_paths, markouts, week_number
from .native_a0 import _source
from .native_clock_study import COMMON, FEATURES
from .shopster_development import BEGIN, SIGNAL_FRAMES, SYMBOLS, VALIDATION, _digest
from .shopster_pooling_study import threshold
from .sleeve_replay import Status


END = year_minute(2022)
START = year_minute(2013)
TRAIN_CAP = 12_000
MIN_TRAINING = 400
MIN_FEATURE_SUPPORT = 32
CONTEXT = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h")
ENTRY_FRAMES = {native.FRAME_MINUTES[name]: name for name in MATCHED_FRAMES}
DEFAULT_LEDGERS = Path("derived/hma-matched-control-20261124")
NATIVE_NAMES = (*FEATURES["HMA"], *COMMON, *CLOCK_COLUMNS)
NONFILLS = (Status.OPEN_BELOW_GUARD, Status.OPEN_ABOVE_GUARD, Status.LIMIT_EXPIRED)
PM_ORIGINAL = ("d2_native_hma", "opening_gap_energy_20", "variance_ratio_63_5", "path_location_20_20")
PM_EXPANSION = ("effective_bars_20", "hma_zone_count_20", "conditional_band_time_20")


def _ohl(market):
    clock = market.minutes.clock
    values = market.minutes.prices
    width = market.frame
    first = np.searchsorted(clock, market.bars.decision - width)
    if not np.array_equal(clock[first + width - 1] + 1, market.bars.decision):
        raise ValueError("The feature H/L/O do not match the native candle clock")
    high = np.lib.stride_tricks.sliding_window_view(values["bid_high"], width)[first].max(axis=1)
    low = np.lib.stride_tricks.sliding_window_view(values["bid_low"], width)[first].min(axis=1)
    return values["bid_open"][first], high, low


def _lookup(clock, requested):
    index = np.searchsorted(clock, requested)
    safe = np.minimum(index, len(clock) - 1)
    return safe, (index < len(clock)) & (clock[safe] == requested)


def _daily_inputs(market):
    """Bind the existing FX NY weekday grid to observed exact session endpoints."""
    if market.minutes.pair in ("ES", "NQ"):
        return None
    zone = ZoneInfo("America/New_York")
    sunday = BEGIN.date() - timedelta(days=2)
    days = [sunday + timedelta(days=i) for i in range((VALIDATION.date() - sunday).days + 1)]
    opens = np.array([int(datetime.combine(day, time(17), zone).timestamp()) // 60
                      for day in days if day.weekday() in (6, 0, 1, 2, 3)], dtype=np.int64)
    ends = opens + 1440
    clock, values = market.minutes.clock, market.minutes.prices
    first, valid_open = _lookup(clock, opens)
    last, valid_close = _lookup(clock, ends - 1)
    op = np.where(valid_open, values["bid_open"][first], np.nan)
    cl = np.where(valid_close, values["bid_close"][last], np.nan)
    intra = np.log(cl / op) ** 2
    gap = np.log(op / np.r_[np.nan, cl[:-1]]) ** 2
    sum_gap = np.r_[np.full(19, np.nan), np.convolve(gap, np.ones(20), "valid")]
    sum_components = np.r_[np.full(19, np.nan), np.convolve(gap + intra, np.ones(20), "valid")]
    gap_energy = np.divide(sum_gap, sum_components, out=np.full(len(ends), np.nan), where=sum_components > 0)
    complete = np.flatnonzero(valid_open & valid_close & (last - first == 1439))
    width = np.full(len(ends), np.nan)
    for i in complete:
        ix = slice(first[i], last[i] + 1)
        width[i] = values["bid_high"][ix].max() - values["bid_low"][ix].min()
    adr = np.r_[np.full(13, np.nan), np.convolve(width, np.ones(14) / 14., "valid")]
    return ends, gap_energy, adr


def _daily_asof(clock, daily):
    if daily is None:
        return np.full(len(clock), np.nan), np.full(len(clock), np.nan)
    ends, gap, adr = daily
    slot = np.searchsorted(ends, clock, side="right") - 1
    valid = slot >= 0
    return np.where(valid, gap[slot], np.nan), np.where(valid, adr[slot], np.nan)


def _rounds(market, close, atr, adr, side):
    fx = market.minutes.pair in ("EURUSD", "GBPUSD")
    tick, steps = (.00001, (100, 250, 500, 1000, 5000)) if fx else (.001, (5000, 10000, 25000, 50000, 100000))
    scaled = close / tick
    units = np.rint(scaled).astype(np.int64)
    exact = np.isclose(scaled, units, atol=1e-6, rtol=0.)
    result = {}
    for step in steps:
        remainder = units % step
        below = np.where(exact & (units > remainder), remainder * tick, np.nan)
        above = np.where(exact, ((-units) % step) * tick, np.nan)
        for role, distance in (("adverse", np.where(side == 1, below, above)),
                               ("favorable", np.where(side == 1, above, below))):
            for scale, denom in (("atr20", atr), ("adr14", adr)):
                result[f"round_{step}_{role}_{scale}"] = _scaled(distance, denom)
    return result


def _scaled(value, unit):
    return np.divide(value, unit, out=np.full_like(unit, np.nan), where=np.isfinite(unit) & (unit > 0.))


def _lag(values, horizon, age):
    out = np.full(len(values), np.nan)
    if len(values) > horizon:
        out[horizon:] = np.where(age[horizon:] >= horizon, values[:-horizon], np.nan)
    return out


def _age(bars):
    i = np.arange(len(bars.close))
    return i - np.maximum.accumulate(np.where(bars.adjacent, 0, i))


def _context_inputs(market):
    bank = {}
    for frame in CONTEXT:
        bars = native.signal_bars(market.minutes, frame, VALIDATION)
        if bars is None:
            raise ValueError(f"Missing completed donor clock {frame}")
        age = _age(bars)
        atr = replay.smooth(bars.true_range, 1. / 20, 1)
        recent, earlier = _lag(bars.close, 4, age), _lag(bars.close, 8, age)
        moves = tuple(_scaled(x, atr).astype(np.float32) for x in (bars.close - recent, recent - earlier))
        bank[frame] = (bars.decision, bars.close, age, atr, moves)
    return bank


def _context(inputs, hma_length, frame):
    bank = {}
    for donor, (clock, close, age, atr, moves) in inputs.items():
        if donor == frame:
            continue
        trend = replay.hma(close, hma_length)
        five, four = _lag(trend, 4, age), _lag(trend, 3, age)
        slope = (2 * (trend - five) + _lag(trend, 1, age) - four) / 10.
        bank[donor] = (clock, native.FRAME_MINUTES[donor], (_scaled(slope, atr).astype(np.float32), *moves))
    return bank


def _context_at(clock, side, frame, bank):
    output = {}
    for cadence, (known, width, data) in bank.items():
        if cadence == frame:
            continue
        slot = np.searchsorted(known, clock, side="right") - 1
        supported = (slot >= 0) & (clock - known[slot] < width)
        for name, arr in zip(("hma_slope", "recent_move", "previous_move"), data, strict=True):
            output[f"{name}_{cadence}"] = np.where(supported, side * arr[slot], np.nan)
    return output


def _price_inputs(market):
    bars = market.bars
    opening, high, low = _ohl(market)
    return (opening, high, low, paths(bars.close, bars.adjacent),
            adx_columns(high, low, bars.close, bars.adjacent), _age(bars))


def _bind_native_slope(values, indices, age, trend, atr):
    if np.any(indices < 4) or np.any(age[indices] < 1):
        raise ValueError("An HMA signal lacks its immediate completed predecessor")
    supported = (age[indices] >= 4) & np.isfinite(trend[indices - 4]) & (atr > 0)
    return np.where(supported, values, np.nan)


def _features(market, indices, a, b, entry, limits, guards, daily, contexts, price_inputs):
    bars = market.bars
    clock, close = bars.decision[indices], bars.close[indices]
    side, atr = entry[indices], market.atr[indices]
    choose = lambda levels: np.where(side == 1, levels[0][indices], levels[1][indices])
    limit, guard = choose(limits), choose(guards)
    opening, high, low, price_paths, adx, age = price_inputs
    path = dict(zip(PATH_NAMES, price_paths[indices].T, strict=True))
    sigma = path["volatility_20"]
    lower, upper = limits[0][indices], limits[1][indices]
    unit = sigma * np.sqrt(20.)
    d2 = _scaled(np.log(close / market.trends[a][indices]), unit) - unit / 2
    day_gap, adr = _daily_asof(clock, daily)
    hits = [visible_zone_counts(bars.close, lo, hi, bars.adjacent)[indices]
            for lo, hi in ((guards[0], limits[0]), (limits[1], guards[1]))]

    base = dict(zip(NATIVE_NAMES, market.features(indices, a, b, entry, limits).T, strict=True))
    base["hma_slope_5_atr20"] = _bind_native_slope(
        base["hma_slope_5_atr20"], indices, age, market.trends[a], atr)
    base.update(volatility_20=sigma, signed_guard_distance=_scaled(side * (close - guard), atr),
                lower_band_fraction=(close - lower) / close, upper_band_fraction=(upper - close) / close)
    candle_range = high[indices] - low[indices]
    price = {
        "signed_candle_body": _scaled(side * (close - opening[indices]), atr),
        "candle_range_atr20": _scaled(candle_range, atr),
        "directional_candle_location": _scaled(np.where(side == 1, close - low[indices], high[indices] - close), candle_range),
        "log_volatility_10_63": path["log_volatility_10_63"],
        "path_efficiency_20": path["path_efficiency_20"],
    }
    for length in (2, 5, 10, 20, 63):
        lagged = _lag(bars.close, length, age)[indices]
        price[f"signed_price_move_{length}"] = _scaled(side * (close - lagged), atr)
    trend_strength = {k: v[indices] for k, v in adx.items()}
    stochastic = {**{k: path[k] for k in ("variance_ratio_63_5", "path_location_20_20", "effective_bars_20")},
                  "d2_native_hma": d2, "opening_gap_energy_20": day_gap,
                  "hma_zone_count_20": np.where(side == 1, hits[0], hits[1]),
                  "conditional_band_time_20": barrier_bars(lower, close, upper, sigma) / 20.}
    fields = {
        "control": base, "price": price, "context": _context_at(clock, side, market.frame_name, contexts),
        "adx": trend_strength, "round": _rounds(market, close, atr, adr, side),
        "stochastic_163_166": {k: stochastic[k] for k in PM_ORIGINAL},
        "stochastic_additions": {k: stochastic[k] for k in PM_EXPANSION},
    }
    return fields, side, limit, guard


def _verify_frozen(path, digest, resolved, values, mark5):
    if _digest(path) != digest:
        raise ValueError(f"The frozen order ledger digest differs for {path.name}")
    columns = {"decision": resolved["decision"], "native_net_bps": values, "net_5_bars": mark5}
    columns.update({f"native_{name}": resolved[name] for name in (
        "side", "limit", "guard", "status", "entry_kind", "possible_touch", "working_start",
        "working_expiry", "entry_minute", "entry", "exit_decision", "exit_minute", "exit", "known_at",
    )})
    saved = pq.read_table(path, columns=list(columns), use_threads=False)
    for name, current in columns.items():
        known = saved[name]
        if current.dtype.kind in "iu" and known.null_count:
            known = known.fill_null(-1)
        if not np.array_equal(current, known.to_numpy(), equal_nan=True):
            raise ValueError(f"Rebuilt {name} differs from the frozen order ledger {path.name}")
    if _digest(path) != digest:
        raise ValueError(f"The frozen order ledger changed during reconciliation: {path.name}")


def _outcomes(market, indices, sleeve, side, limit, guard, frozen_path, frozen_digest, score):
    entered = entry_paths(market, indices, side, limit, guard, END)
    resolved = exit_paths(market, indices, entered, sleeve[1], END)
    values = bps(resolved, native._pnl, market.execution["base"])
    original, maturity = market.labels(indices, sleeve, "all")
    if not np.allclose(values, original, atol=1e-7, rtol=1e-9, equal_nan=True) or not np.array_equal(maturity, resolved["known_at"]):
        raise ValueError("The entry or exit path differs from the native payoff kernel")
    positives = entered["entry_minute"] >= 0
    nofills = np.isin(entered["status"], NONFILLS)
    marks = markouts(market, entered, END, native.FX_FEE, ages=(1, 5))
    _verify_frozen(frozen_path, frozen_digest, resolved[score], values[score], marks["net_5_bars"][score])
    targets = {"native": values, "native_at": maturity, "filled": positives, "known_nonfill": nofills}
    for age in (1, 5):
        observed = marks[f"net_{age}_bars"]
        name = f"net_{age}_bar"
        targets[name] = np.where(nofills, 0., observed)
        targets[name + "_at"] = np.where(nofills, entered["known_at"],
                                        np.where(np.isfinite(observed), entered["entry_minute"] + age * market.frame + 1, -1))
    return targets


def _prepare(fields, calibration, score, fit):
    """Fit masks and value transforms on the same supported training rows."""
    columns = {}
    masks = {}
    active = np.r_[fit, calibration, score]
    for menu in fields.values():
        for name, data in menu.items():
            present = np.isfinite(data[active])
            if np.count_nonzero(present[:len(fit)]) < MIN_FEATURE_SUPPORT:
                continue
            source = data[fit]
            available = source[np.isfinite(source)]
            median = float(np.median(available))
            low, high = np.quantile(available, (.005, .995))
            columns[name] = np.where(present, np.clip(data[active], low, high), median).astype(np.float32)
            if not present[:len(fit)].all():
                masks[name] = present.astype(np.float32)
    return columns, masks


def _fit_columns(columns, masks, base, added):
    availability = [name for name in (*base, *added) if name in masks]
    matrix = np.column_stack([columns[name] for name in base] + [masks[name] for name in availability]
                             + [columns[name] for name in added])
    return matrix, availability


def _mean(values, where):
    return float(values[where].mean()) if where.any() else None


def _measure(clock, selected, reference, target, filled):
    known = np.isfinite(target)
    use = known & selected
    difference = selected != reference
    judge = known | ~difference
    contribution = np.where(known, target * (selected.astype(np.int8) - reference), 0.)
    weeks = week_number(clock) - week_number(clock[0])
    sizes = np.bincount(weeks[judge])
    sums = np.bincount(weeks[judge], weights=contribution[judge])
    groups, total = int(np.count_nonzero(sizes)), int(sizes.sum())
    mean = float(sums.sum() / total) if total else None
    interval = None
    if groups > 1:
        residual = sums - mean * sizes
        radius = 1.96 * np.sqrt((residual @ residual) * groups / (groups - 1)) / total
        interval = [float(mean - radius), float(mean + radius)]
    return {"rows": len(clock), "selected": int(selected.sum()), "priced": int(use.sum()),
            "unknown_selected": int((~known & selected).sum()),
            "unknown_swaps": int((difference & ~known).sum()),
            "mean_priced_bps": _mean(target, use),
            "priced_fills": int((use & filled).sum()),
            "mean_priced_fill_bps": _mean(target, use & filled),
            "paired_bps_per_known_opportunity": mean, "week_interval": interval}


def _compare(clock, fields, targets):
    score_years = decision_years(clock)
    keys = stable_keys(clock)
    primary, maturity = targets["net_5_bar"], targets["net_5_bar_at"]
    filled = targets["filled"]
    choices = {k: list(v) for k, v in fields.items() if k != "control"}
    choices["broad"] = [name for k, v in fields.items() if k != "control" for name in v]
    output, applied, skipped = [], {}, []
    score_mask = np.isin(score_years, YEARS)
    for year in YEARS:
        start = year_minute(year - 1)
        fit = np.flatnonzero((clock < start) & (maturity >= 0) & (maturity < start) & np.isfinite(primary))
        if len(fit) < MIN_TRAINING:
            skipped.append({"year": year, "reason": "insufficient_mature_training_rows", "rows": len(fit)})
            continue
        if len(fit) > TRAIN_CAP:
            fit = fit[np.argpartition(keys[fit], TRAIN_CAP - 1)[:TRAIN_CAP]]
            fit.sort()
        calibration, score = (np.flatnonzero(score_years == date) for date in (year - 1, year))
        if len(calibration) < 2 or len(score) < 2:
            skipped.append({"year": year, "reason": "insufficient_calibration_or_score_rows",
                            "calibration_rows": len(calibration), "score_rows": len(score)})
            continue
        columns, masks = _prepare(fields, calibration, score, fit)
        base = [name for name in fields["control"] if name in columns]
        available = {"control": [], **{k: [f for f in names if f in columns] for k, names in choices.items()}}
        models = (
            ("ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=20.))),
            ("hgb", lambda: HistGradientBoostingRegressor(max_iter=50, max_depth=3, min_samples_leaf=100, random_state=79)),
        )
        control = {}
        n_cal = len(fit) + len(calibration)
        score_clock, score_fills = clock[score], filled[score]
        scored_train_fills = int(filled[fit].sum())
        score_targets = {name: targets[name][score] for name in ("net_1_bar", "net_5_bar", "native")}
        for menu, added in available.items():
            if menu != "control" and not added:
                skipped.append({"year": year, "menu": menu, "reason": "no_added_column_has_training_support"})
                continue
            x, availability = _fit_columns(columns, masks, base, added)
            for family, model in models:
                fitted = model()
                fitted.fit(x[:len(fit)], primary[fit])
                calibration_scores = fitted.predict(x[len(fit):n_cal])
                score_values = fitted.predict(x[n_cal:])
                admitted, cutoff = threshold(calibration_scores, keys[calibration], score_values, keys[score])
                equal = np.zeros(len(score), dtype=bool)
                equal[np.lexsort((keys[score], -score_values))[:len(score) // 2]] = True
                flags = (admitted, equal)
                if menu == "control":
                    control[family] = flags
                row = {"year": year, "learner": family, "menu": menu, "fitted_rows": len(fit),
                       "fitted_fills": scored_train_fills, "fit_cutoff_minute": start,
                       "calibration_rows": len(calibration),
                       "control_features": base, "features_added": added, "availability_flags": availability,
                       "model_input_count": x.shape[1], "calibration": cutoff,
                       "causal": {}, "equal_count": {}}
                for j, label in enumerate(("causal", "equal_count")):
                    key = f"{family}_{menu}_{label}"
                    if key not in applied:
                        applied[key] = np.zeros(len(clock), dtype=np.int8)
                    applied[key][score] = 1 + flags[j]
                    for name, target in score_targets.items():
                        row[label][name] = _measure(score_clock, flags[j], control[family][j], target, score_fills)
                output.append(row)
            del x
    return output, {name: value[score_mask] for name, value in applied.items()}, skipped


def _run_cell(market, geometry, daily, contexts, price_inputs, expected, ledger_dir, directory, receipt):
    _, sleeve_name, a, b = geometry
    sleeve = market.sleeve(a, b)
    enter, _, limits, guards = sleeve
    bars = market.bars
    indices = np.flatnonzero((bars.decision >= START) & (bars.decision < END) & (enter != 0))
    clock = bars.decision[indices]
    score = clock >= year_minute(YEARS[0])
    if score.sum() != expected["signal"]["intents"]:
        raise ValueError("Rebuilt forward intents do not match the frozen HMA roster")
    fields, side, limit, guard = _features(market, indices, a, b, enter, limits, guards, daily, contexts, price_inputs)
    ledger_name = f"{market.frame_name}-{sleeve_name}.parquet"
    ledger_digest = expected["files"][ledger_name]
    targets = _outcomes(market, indices, sleeve, side, limit, guard, ledger_dir / ledger_name, ledger_digest, score)
    if targets["filled"][score].sum() != expected["signal"]["filled"]:
        raise ValueError("Native opening evidence differs from the previous matched study")
    coverage = {k: int(np.count_nonzero(np.isfinite(v[score]))) for group in fields.values() for k, v in group.items()}
    if len(coverage) != 82:
        raise ValueError("An expected HMA feature column is missing or duplicated")
    policies, applied, skipped = _compare(clock, fields, targets)
    gates = {}
    scored_fills, net = targets["filled"][score], targets["net_5_bar"][score]
    priced_fills = scored_fills & np.isfinite(net)
    for name in ("adx_above_ema789", "adx_above_tema789"):
        reading = fields["adx"][name][score]
        gates[name] = {}
        for key, value in (("above", 1), ("at_or_below", 0)):
            same = reading == value
            gates[name][key] = {"rows": int(same.sum()), "priced_fills": int((same & priced_fills).sum()),
                                "mean_net_bps_5bar_priced_fill": _mean(net, same & priced_fills)}
    directory.mkdir(parents=True)
    table = pa.table({"decision_minute": clock[score], "side": side[score], "limit": limit[score], "guard": guard[score],
                      **{k: v[score] for k, v in targets.items()}, **applied})
    trace = directory / "CAUSAL.parquet"
    with trace.open("xb") as file:
        pq.write_table(table, file, compression="zstd", compression_level=1)
    report = {**receipt, "frame": market.frame, "sleeve": sleeve_name, "lengths": [a, b],
              "prior_ledger_sha256": ledger_digest, "reconciled_order_rows": int(score.sum()),
              "rows": int(score.sum()), "native_fills": int(scored_fills.sum()),
              "known_nonfills": int(targets["known_nonfill"][score].sum()),
              "priced_5_bar": int(np.isfinite(net).sum()), "feature_coverage": coverage,
              "native_slope_unavailable": int(score.sum()) - coverage["hma_slope_5_atr20"],
              "native_hma_window_includes_pre_gap_bars": int((price_inputs[-1][indices[score]] < a + isqrt(a) - 2).sum()),
              "policy_folds": policies, "skipped_policy_folds": skipped, "adx_gate_diagnostics": gates,
              "forecast_sha256": _digest(trace)}
    with (directory / "RUN.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, allow_nan=False, indent=2)
        file.write("\n")
    print(market.pair, market.frame_name, sleeve_name, report["rows"], len(policies), "fold policies", flush=True)


def _run(data, pair, frames, sleeve_names, out, batch, order_ledgers=None):
    code = native._git_head()
    market, roster, provenance, control_hash, roster_hash = _source(data, data / DEFAULT_BASELINE, pair)
    geometries = sorted((row for row in roster if row[1] in sleeve_names), key=lambda row: row[2])
    expected_path = (order_ledgers or data / DEFAULT_LEDGERS) / pair / "RUN.json"
    expected_hash = _digest(expected_path)
    prior = json.loads(expected_path.read_bytes())
    if (prior["input_archive"] != market.binding or prior["baseline_receipt_sha256"] != control_hash
            or prior["reference_binding"] != provenance or prior["scope"] != [YEARS[0], YEARS[-1]]):
        raise ValueError("The HMA intent tape differs from the prior sealed markout study")
    expected = {(cell["frame"], cell["sleeve"]): cell for cell in prior["cells"]}
    frame_names = [ENTRY_FRAMES[frame] for frame in frames]
    missing = sorted({(frame, name) for frame in frame_names for name in sleeve_names} - expected.keys())
    if missing:
        raise ValueError(f"The supplied HMA order ledgers lack requested cells: {missing}")
    daily, context_inputs = _daily_inputs(market), _context_inputs(market)
    receipt = {"head": code, "market": pair, "market_sources": market.binding,
               "native_reference": provenance, "native_control_sha256": control_hash,
               "roster_verification_sha256": roster_hash, "prior_match_run_sha256": expected_hash,
               "training_window": [2013, 2021], "score_years": YEARS}
    out.mkdir(parents=True, exist_ok=False)
    for frame in frame_names:
        market.for_frame(frame, "HMA", roster)
        price_inputs = _price_inputs(market)
        last_length = None
        for geometry in geometries:
            _, sleeve_name, length, _ = geometry
            if length != last_length:
                market.trends.clear()
                contexts = _context(context_inputs, length, market.frame_name)
                last_length = length
            directory = (out / sleeve_name if batch else out) / market.frame_name
            _run_cell(market, geometry, daily, contexts, price_inputs, expected[market.frame_name, sleeve_name],
                      expected_path.parent / "ledger", directory, receipt)
        del price_inputs, contexts
    if native._git_head() != code or market.bind(pair, market.archive) != market.binding or _digest(expected_path) != expected_hash:
        raise ValueError("Run source bytes changed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--market", choices=SYMBOLS, required=True)
    parser.add_argument("--frames", nargs="+", type=int, choices=tuple(ENTRY_FRAMES), default=SIGNAL_FRAMES,
                        help="Entry clocks in minutes, including 60 for 1h.")
    parser.add_argument("--order-ledgers", type=Path, help="Root of the sealed per-market matched order ledgers.")
    names = tuple(f"H{i:03d}" for i in range(1, 19))
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--sleeve", choices=names, default="H001")
    selector.add_argument("--sleeves", nargs="+", choices=names)
    selector.add_argument("--all-presets", action="store_true")
    args = parser.parse_args()
    sleeves = names if args.all_presets else tuple(args.sleeves or (args.sleeve,))
    if len(set(args.frames)) != len(args.frames) or len(set(sleeves)) != len(sleeves):
        parser.error("Choose distinct entry clocks and HMA sleeves")
    with threadpool_limits(1):
        _run(args.data, args.market, args.frames, sleeves, args.out, batch=args.all_presets or bool(args.sleeves),
             order_ledgers=args.order_ledgers)


if __name__ == "__main__":
    main()
