"""Audit and learn admission to the frozen MACD/HMA161 and SMA9 replay."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import pandas as pd
from numba import njit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import zlag_sma9_study as study


MINUTES_PER_DAY = 1440
FOLD_YEARS = (2018, 2019, 2020, 2021)
HORIZONS = (1, 3, 5)
SEED = 16189
FIT_CAP_PER_CELL = 5000
ENTRY_STYLES = ("immediate", "sma9")
KEY = ["market", "frame", "entry_style", "side", "episode_minute"]
PRICE = (
    "side", "log_frame", *[f"market_{name}" for name in study.SYMBOLS],
    "utc_hour_sin", "utc_hour_cos", "london", "new_york",
    "atr_bps", "range_atr", "return_3_atr", "return_9_atr", "sma9_distance_atr",
    "spread_bps", "range20_position",
)
FULL = (*PRICE, "sma_reclaim", "alignment_age", "zlag_atr", "zlag_change_atr", "floating_atr",
        "floating_change_atr", "adx14", "adx_over_tema", "adx_change", "hma_change_atr", "hma_distance_atr")


def _minute(date):
    return int(pd.Timestamp(date, tz="UTC").timestamp()) // 60


def _difference(values, lag):
    result = np.full(len(values), np.nan)
    result[lag:] = values[lag:] - values[:-lag]
    return result


def _position_support(clock, entry, target):
    start = np.searchsorted(clock, entry)
    stop = np.searchsorted(clock, target)
    supported = (entry >= 0) & (target >= entry) & (stop < len(clock))
    supported &= clock[np.minimum(start, len(clock) - 1)] == entry
    supported &= clock[np.minimum(stop, len(clock) - 1)] == target
    supported &= stop - start == target - entry
    return supported, start, stop


def _maturity(rows, decisions, regime, reasons, width, cutoff):
    changes = np.flatnonzero((regime != np.r_[0, regime[:-1]]) | (reasons != 0))
    boundary = np.searchsorted(changes, np.searchsorted(decisions, rows.episode_minute), side="right")
    stop = np.r_[decisions[changes], cutoff][boundary]
    # Leave a full source-minute observation after the last booked open or expiry.
    no_cash_at = np.maximum(stop + 1, rows.order_decision.to_numpy() + width + 1)
    no_cash = rows.state.isin(("no_order", "expired_unfilled")).to_numpy() & (no_cash_at < cutoff)
    priced = rows.state.eq("closed").to_numpy()
    mature = np.where(priced, rows.exit_minute.to_numpy() + 1, np.where(no_cash, no_cash_at, -1))
    payoff = np.where(no_cash, 0., rows.net_bps.to_numpy())
    return mature, payoff


def _features(rows, minutes, decision, close, high, low, indicators, width, spread):
    zlag, floating, adx, tema, sma, regime, _, _, hma, hma_change = indicators
    previous = np.r_[close[0], close[:-1]]
    true_range = np.maximum(high, previous) - np.minimum(low, previous)
    atr = pd.Series(true_range).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    atr = np.where(atr > 0, atr, np.nan)
    age = np.arange(len(regime)) - np.maximum.accumulate(
        np.where(regime != np.r_[0, regime[:-1]], np.arange(len(regime)), 0))
    i = np.searchsorted(decision, rows.episode_minute)
    last = np.searchsorted(minutes.clock, decision[i] - 1)
    prior_high = pd.Series(high).rolling(20).max().shift(1).to_numpy()
    prior_low = pd.Series(low).rolling(20).min().shift(1).to_numpy()
    span = np.where(prior_high > prior_low, prior_high - prior_low, np.nan)
    side = rows.side.to_numpy()
    angle = 2 * np.pi * (decision[i] % MINUTES_PER_DAY) / MINUTES_PER_DAY
    unique_i, restore = np.unique(i, return_inverse=True)
    # Session windows use market-local DST and the episode clock, before an order exists.
    session = study.native._session_flags(decision[unique_i], study.native.BEGIN, study.VALIDATION)[restore]
    signed_atr = side / atr[i]
    result = pd.DataFrame({
        "log_frame": np.log(width),
        **{f"market_{market}": rows.market.eq(market).to_numpy() for market in study.SYMBOLS},
        "utc_hour_sin": np.sin(angle), "utc_hour_cos": np.cos(angle),
        "london": (session & 1) != 0, "new_york": (session & 2) != 0,
        "atr_bps": atr[i] / close[i] * 10_000,
        "range_atr": (high[i] - low[i]) / atr[i],
        "return_3_atr": _difference(close, 3)[i] * signed_atr,
        "return_9_atr": _difference(close, 9)[i] * signed_atr,
        "sma9_distance_atr": (close[i] - sma[i]) * signed_atr,
        "spread_bps": spread[last] / close[i] * 10_000,
        "range20_position": side * ((close[i] - prior_low[i]) / span[i] - 0.5) + 0.5,
        "sma_reclaim": rows.trigger.eq("sma_reclaim").to_numpy(),
        "alignment_age": np.log1p(age[i]),
        "zlag_atr": zlag[i] * signed_atr,
        "zlag_change_atr": _difference(zlag, 1)[i] * signed_atr,
        "floating_atr": floating[i] * signed_atr,
        "floating_change_atr": _difference(floating, 1)[i] * signed_atr,
        "adx_over_tema": adx[i] - tema[i],
        "adx_change": _difference(adx, 1)[i],
        "hma_change_atr": hma_change[i] * signed_atr,
        "hma_distance_atr": (close[i] - hma[i]) * signed_atr,
    })
    return result.astype(np.float32), session


@njit
def _opening_excursions(first, last, side, buy, sell):
    best, worst = np.empty(len(side)), np.empty(len(side))
    for i in range(len(side)):
        marks = sell if side[i] == 1 else buy
        low, high = marks[first[i] + 1], marks[first[i] + 1]
        for j in range(first[i] + 2, last[i] + 1):
            low, high = min(low, marks[j]), max(high, marks[j])
        best[i] = high if side[i] == 1 else low
        worst[i] = low if side[i] == 1 else high
    return best, worst


def _trade_paths(rows, minutes, width, quotes, costs):
    clock, entry = minutes.clock, rows.entry_minute.to_numpy()
    side, price = rows.side.to_numpy(), rows.entry_price.to_numpy()
    buy, sell = quotes.market
    midpoint = (minutes.prices["bid_open"] + minutes.prices["ask_open"]) / 2
    immediate = rows.entry_style.eq("immediate").to_numpy()
    output = {}
    for horizon in HORIZONS:
        target = entry // width * width + horizon * width + 1
        have, start, end = _position_support(clock, entry, target)
        output[f"mark_{horizon}_net_bps"] = value = np.full(len(rows), np.nan)
        leave = np.where(side[have] == 1, sell[end[have]], buy[end[have]])
        events = {"entry": price[have], "exit": leave, "side": side[have]}
        value[have] = study.native._pnl(events, costs)[2]
        output[f"mark_{horizon}_mid_bps"] = value = np.full(len(rows), np.nan)
        known = have & immediate
        origin, destination = midpoint[start[known]], midpoint[end[known]]
        value[known] = side[known] * (destination / origin - 1) * 10_000
    exit_clock = rows.exit_minute.to_numpy()
    have, start, stop = _position_support(clock, entry, exit_clock)
    have &= stop > start
    for name in ("mfe_net_bps", "mae_net_bps", "exit_mid_bps"):
        output[name] = np.full(len(rows), np.nan)
    best, worst = _opening_excursions(start[have], stop[have], side[have], buy, sell)
    for name, leave in (("mfe_net_bps", best), ("mae_net_bps", worst)):
        events = {"entry": price[have], "exit": leave, "side": side[have]}
        output[name][have] = study.native._pnl(events, costs)[2]
    known = have & immediate
    output["exit_mid_bps"][known] = side[known] * (midpoint[stop[known]] / midpoint[start[known]] - 1) * 10_000
    return pd.DataFrame(output)


def build_panel(parent, reference):
    """Rebuild earlier inputs with identical signal/fill code and prove scored-period parity."""
    start, end = (_minute(date) for date in ("2013-01-01", "2022-01-01"))
    for market, source in parent["source_markets"].items():
        archive = Path(source["archive"])
        bind = study.cfd_quotes.binding if market in study.cfd_quotes.PROXIES else study._binding
        binding = bind(market, archive)
        if any(source.get(name) != value for name, value in binding.items()):
            raise ValueError(f"{market} paired inputs differ from the original replay")
        minutes = study.native.read_minutes(market, archive, study.VALIDATION)
        contract = next((value for value in study.CONTRACTS.values() if value.proxy == market), None)
        costs = study.FuturesExecution(contract, study.SCENARIOS["base"]) if contract else None
        quotes = study.native.price_sides(minutes, costs)
        for frame in parent["frames"]:
            width = study.FRAME_MINUTES[frame]
            decision, close, high, low = study._completed_bars(minutes, width, end)
            series = study._indicators(close, high, low, parent["floating_series"], True)
            rows = study._logs(market, frame, decision, close, series, minutes, quotes, costs,
                               study.TICK_POINTS if costs else .00001, start, end)
            assert_reference(rows, reference, market, frame)
            reasons = study._starts(series[5], close - series[4])
            rows["matures"], rows["target"] = _maturity(rows, decision, series[5], reasons, width, end)
            fields, rows["decision_session"] = _features(rows, minutes, decision, close, high, low, series, width, quotes.spread)
            future = _trade_paths(rows, minutes, width, quotes, costs)
            print(market, frame, f"{len(rows):,} entry-policy rows; benchmark parity checked", flush=True)
            yield pd.concat([rows, fields, future], axis=1, verify_integrity=True)
        if bind(market, archive) != binding:
            raise ValueError(f"{market} paired source changed during the analysis")


def assert_reference(rows, reference, market, frame):
    cohort = reference[reference.market.eq(market) & reference.frame.eq(frame)]
    test_rows = rows.loc[rows.year.ge(2018), cohort.columns]
    pd.testing.assert_frame_equal(test_rows.reset_index(drop=True), cohort.reset_index(drop=True), check_exact=True)


def _mean(values):
    value = values.mean()
    return float(value) if np.isfinite(value) else None


def diagnose(block):
    original = study._statistics(block)
    continuous = block[block.exit_mid_bps.notna()]
    path = block[block.mfe_net_bps.notna()]
    losing = path[path.net_bps.lt(0)]
    original.update(
        mean_mid_bps=_mean(continuous.exit_mid_bps),
        mean_net_same_mid_paths_bps=_mean(continuous.net_bps),
        continuous_immediate=len(continuous),
        mean_mfe_bps=_mean(path.mfe_net_bps), mean_mae_bps=_mean(path.mae_net_bps),
        losing_trades_with_continuous_quote_paths=len(losing),
        losing_trades_with_positive_opening_mark=int(losing.mfe_net_bps.gt(0).sum()),
    )
    for horizon in HORIZONS:
        column = f"mark_{horizon}_net_bps"
        marked = block[block[column].notna()]
        paired = marked[marked.net_bps.notna()]
        target = paired.entry_minute // paired.frame.map(study.FRAME_MINUTES)
        target = (target + horizon) * paired.frame.map(study.FRAME_MINUTES) + 1
        original[f"bars_{horizon}"] = {
            "marked": len(marked), "marked_original_unpriced": int(marked.net_bps.isna().sum()),
            "net_bps": _mean(marked[column]), "mid_bps": _mean(marked[f"mark_{horizon}_mid_bps"]),
            "paired": len(paired), "paired_original_bps": _mean(paired.net_bps),
            "paired_fixed_horizon_bps": _mean(paired[column]),
            "paired_earlier_exit_bps": _mean(paired[column].where(target < paired.exit_minute, paired.net_bps)),
            "paired_already_closed_at_horizon": int(paired.exit_minute.le(target).sum()),
        }
    return original


def _partitions(block):
    axes = (
        ("entry_style",), ("market", "entry_style"), ("market", "frame", "entry_style"),
        ("market", "frame", "entry_style", "side"), ("market", "entry_style", "trigger"),
        ("market", "entry_style", "decision_session"), ("market", "entry_style", "year"),
    )
    for fields in axes:
        for values, cohort in block.groupby(list(fields), sort=True, dropna=False):
            yield {**dict(zip(fields, values, strict=True)), **diagnose(cohort)}


def _models():
    from lightgbm import LGBMRegressor

    for name, fields in (("ridge_price", PRICE), ("ridge_full", FULL)):
        yield name, fields, make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler(), Ridge(alpha=20))
    yield "hist_boost", FULL, HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=3,
        early_stopping=False, random_state=SEED,
    )
    yield "lightgbm", FULL, LGBMRegressor(
        n_estimators=140, learning_rate=0.04, num_leaves=15, min_child_samples=80,
        reg_lambda=3, verbosity=-1, n_jobs=4, random_state=SEED,
    )


def _fit_rows(panel, fit_before, seed):
    legal = panel[panel.episode_minute.lt(fit_before) & panel.matures.between(0, fit_before - 1)
                  & panel.target.notna()]
    rng = np.random.default_rng(seed)
    sampled = [rng.choice(group.index, min(FIT_CAP_PER_CELL, len(group)), replace=False)
               for _, group in legal.groupby(["market", "frame"], sort=True)]
    if not sampled:
        raise ValueError("There are no mature training outcomes")
    return legal.loc[np.sort(np.concatenate(sampled))]


def calibrated_selection(calibration, forecast):
    """Freeze each market/clock cutoff using earlier scores, without calibration outcomes."""
    groups = ["market", "frame"]
    quantile = calibration.groupby(groups).score.quantile(0.75)
    supported = calibration.groupby(groups).size().ge(30)
    quantile = quantile[supported]
    values = quantile.reindex(pd.MultiIndex.from_frame(forecast[groups])).to_numpy()
    values = np.where(np.isfinite(values), values, calibration.score.quantile(0.75))
    return forecast.score.to_numpy() >= values, values


def matched_placebo(block):
    keys = ["market", "frame", "side", "decision_session", "week"]
    ordered = block.sort_values("placebo_key", kind="stable")
    groups = ordered.groupby(keys, sort=False)
    return groups.cumcount().lt(groups.selected.transform("sum")).reindex(block.index)


def _evaluate(group):
    chosen = group[group.selected]
    comparison = group[group.placebo]
    selected, placebo, candidates = map(study._statistics, (chosen, comparison, group))
    delta = np.where(group.selected.eq(group.placebo), 0., np.where(group.selected, group.target, -group.target))
    unknown = int(np.isnan(delta).sum())
    value = float(np.nansum(delta)) / len(group)
    weekly = pd.DataFrame({"week": group.week, "delta": np.nan_to_num(delta)}).groupby("week").delta.agg(["sum", "size"])
    resid = weekly["sum"] - value * weekly["size"]
    weeks = len(weekly)
    spread = 1.96 * np.sqrt((resid**2).sum() * weeks / (weeks - 1)) / len(group) if weeks > 1 else None
    return {
        "eligible": len(group), "picked": len(chosen), "pick_rate": len(chosen) / len(group),
        "unpriced_picked": int(chosen.target.isna().sum()),
        "unpriced_placebo": int(comparison.target.isna().sum()),
        "selected_priced": selected["closed"], "selected_win_rate": selected["win_rate"],
        "selected_continuous_priced": selected["continuous_closed"],
        "net_bps_selected_continuous": selected["continuous_mean_bps"],
        "net_bps_selected_priced": selected["mean_closed_bps"], "net_bps_placebo_priced": placebo["mean_closed_bps"],
        "net_bps_all_priced": candidates["mean_closed_bps"],
        "selected_known_net_bps_per_parent": float(chosen.target.sum() / len(group)),
        "placebo_known_net_bps_per_parent": float(comparison.target.sum() / len(group)),
        "delta_known_bps_per_parent": value, "unknown_pairwise_contributions": unknown,
        "unknown_mean_bps_to_erase_delta": value * len(group) / unknown if unknown else None,
        "known_delta_week_cluster_95": [value - spread, value + spread] if spread is not None else None,
    }


def fit(panel):
    outputs, trials = [], []
    keep = [*KEY, "decision_session", "trigger", "year", "state", "order_decision", "entry_minute", "exit_minute",
            "matures", "target", "quote_gap", "held_signal_bars", "gross_bps", "net_bps"]
    for year in FOLD_YEARS:
        fit_before, score_start = (_minute(date) for date in (f"{year - 1}-07-01", f"{year}-01-01"))
        for style in ENTRY_STYLES:
            cohort = panel[panel.entry_style.eq(style)]
            held = cohort[cohort.episode_minute.ge(fit_before) & cohort.episode_minute.lt(score_start)]
            forward = cohort[cohort.year.eq(year)]
            train = _fit_rows(cohort, fit_before, SEED + year)
            clip = train.target.quantile([0.01, 0.99]).to_numpy()
            y = train.target.clip(*clip)
            calibration = held[["market", "frame"]].copy()
            outcome = forward[keep].copy()
            outcome["week"] = (outcome.episode_minute + 3 * MINUTES_PER_DAY) // (7 * MINUTES_PER_DAY)
            outcome["placebo_key"] = pd.util.hash_pandas_object(outcome[KEY], index=False)
            for name, fields, model in [("near_sma9", (), None), *_models()]:
                if model is None:
                    calibration["score"] = -held.sma9_distance_atr.abs()
                    outcome["score"] = -forward.sma9_distance_atr.abs()
                else:
                    columns = list(fields)
                    with threadpool_limits(limits=4):
                        model.fit(train[columns].to_numpy(), y)
                        future = pd.concat([held[columns], forward[columns]], ignore_index=True)
                        prediction = model.predict(future.to_numpy())
                    calibration["score"], outcome["score"] = prediction[:len(held)], prediction[len(held):]
                outcome["selected"], outcome["cutoff"] = calibrated_selection(calibration, outcome)
                outcome["placebo"] = matched_placebo(outcome)
                outcome["model"] = name
                outputs.append(outcome.copy())
                trials.append({"year": year, "entry_style": style, "model": name, "train_matured": len(train) if model else 0,
                               "train_latest_known_minute": int(train.matures.max()) if model else None,
                               "calibration_from": fit_before, "calibration_decisions": len(held),
                               "score_from": score_start, "scored": len(forward), "features": fields})
                print(year, style, name, f"{int(outcome.selected.sum()):,}/{len(outcome):,} selected", flush=True)
    result = pd.concat(outputs, ignore_index=True)
    metrics = []
    for fields in (("entry_style", "model"), ("entry_style", "model", "year"),
                   ("entry_style", "model", "market"), ("entry_style", "model", "market", "frame"),
                   ("entry_style", "model", "market", "frame", "side")):
        for values, group in result.groupby(list(fields), sort=True):
            metrics.append({**dict(zip(fields, values, strict=True)), **_evaluate(group)})
    return result, metrics, trials


def run(parent_dir, out):
    parent_path = parent_dir / "RUN.json"
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    parent_tape = parent_dir / "TRADES.parquet"
    if (not parent["require_hma161"] or not parent["normal_costs"]
            or parent["floating_series"] != "macd_line" or study._digest(parent_tape) != parent["outputs"]["TRADES.parquet"]):
        raise ValueError("This study requires the sealed normal-cost HMA161 baseline")
    reference = pd.read_parquet(parent_tape)
    out.mkdir(parents=True, exist_ok=False)
    panel = pd.concat(build_panel(parent, reference), ignore_index=True)
    if panel.duplicated(KEY).any() or len(panel[panel.year.ge(2018)]) != len(reference):
        raise ValueError("Rebuilt opportunity roster differs from the parent")
    panel.to_parquet(out / "TRADE_PATHS_AND_INPUTS.parquet", index=False, compression="zstd")
    observed = panel[panel.year.ge(2018)]
    study._json(out / "DIAGNOSTICS.json", list(_partitions(observed)))
    selections, metrics, trials = fit(panel)
    selections.to_parquet(out / "DECISIONS.parquet", index=False, compression="zstd")
    study._json(out / "ML.json", {"metrics": metrics, "trials": trials})
    files = ("TRADE_PATHS_AND_INPUTS.parquet", "DIAGNOSTICS.json", "DECISIONS.parquet", "ML.json")
    study._json(out / "RUN.json", {
        "git_head": study.native._git_head(), "runner_sha256": study._digest(Path(__file__)),
        "parent_run_sha256": study._digest(parent_path), "parent_tape_sha256": study._digest(parent_tape),
        "parent_priced_parity_rows": len(reference), "training_cap_per_market_clock": FIT_CAP_PER_CELL,
        "fold_years": FOLD_YEARS, "cutoff_exclusive": study.VALIDATION.isoformat(),
        "outputs_sha256": {name: study._digest(out / name) for name in files},
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.parent, args.out)


if __name__ == "__main__":
    main()
