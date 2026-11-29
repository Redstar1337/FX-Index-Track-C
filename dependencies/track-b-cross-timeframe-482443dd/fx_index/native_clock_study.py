"""Walk-forward session and clock study for the native HMA or CROSS roster."""

import argparse
import csv
from math import isclose
from pathlib import Path
import json

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from . import cfd_quotes, dynamic_sleeves as native, sleeve_replay as replay
from .bars import FRAME_MINUTES
from .entry_clock import CLOCK_COLUMNS, YEARS, clock_fields, decision_years, stable_keys, year_minute
from .futures_costs import CONTRACTS, SCENARIOS, FuturesExecution
from .native_clock_labels import independent
from .shopster_clock_features import sealed_json
from .shopster_development import BEGIN, MINUTE_MS, SIGNAL_FRAMES, VALIDATION, _binding, _digest
from .shopster_drive_minutes import _archive
from .shopster_pooling_data import centered_training, training_weights
from .shopster_pooling_study import threshold
from .shopster_tick_pilot import _json


GROUPS = {"fx": ("EURUSD", "GBPUSD"), "indices": ("ES", "NQ")}
HOURS = ("london_new_york", "all")
ARMS = ("fixed", "no_clock", "clock")
TRAIN_CAP = 1_024
FEATURES = {
    "HMA": ("hma_slope_5_atr20", "close_hma_atr20", "close_limit_atr20", "macd_vs_floating_atr20"),
    "CROSS": ("ema_gap_atr20", "close_slow_atr20", "ema_gap_change_atr20", "slow_ema_change_atr20"),
}
COMMON = ("side", "close_change_atr20", "atr20_bps", "length_a", "length_b", "london", "new_york")


class Market:
    def __init__(self, pair, archive, reference, receipt, *, normal_cost_only=False):
        self.pair = pair
        self.archive = archive
        self.bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
        self.binding = self.bind(pair, archive)
        if any(receipt[key] != value for key, value in {**reference, **self.binding}.items()):
            raise ValueError("The native archive or roster differs from the baseline receipt")
        if (receipt["direction"] != "both" or receipt["pair"] != pair
                or receipt["windows"]["development"] != [BEGIN.isoformat(), VALIDATION.isoformat()]):
            raise ValueError("The native control has a different development scope")
        self.minutes = native.read_minutes(pair, archive, VALIDATION)
        contract = next((item for item in CONTRACTS.values() if item.proxy == pair), None)
        cases = ("base",) if normal_cost_only else ("base", "stress")
        self.execution = {case: FuturesExecution(contract, SCENARIOS[case]) if contract else None for case in cases}
        self.quotes = {case: native.price_sides(self.minutes, costs)
                       for case, costs in self.execution.items() if case == "base" or contract}

    def for_frame(self, frame, family, roster, *, build_features=True):
        name = f"{frame}m" if isinstance(frame, int) else frame
        self.frame = FRAME_MINUTES[name] or 1440
        self.family = family
        if getattr(self, "frame_name", None) != name:
            self.bars = native.signal_bars(self.minutes, name, VALIDATION)
            self.frame_name = name
        if self.bars is None:
            return
        if build_features:
            self.atr = replay.smooth(self.bars.true_range, 1. / 20, 1)
            self.clock = clock_fields(self.bars.decision).astype(np.float32)
        self.trends = {}
        self.active_fib = None
        if family == "HMA":
            self.hist, self.floating = replay.floating_macd(*(replay.ema(self.bars.close, length) for length in (61, 89)))
            self.ema = {}
        else:
            lengths = {length for _, _, a, b in roster for length in (a, b)}
            self.ema = {length: replay.ema(self.bars.close, length) for length in sorted(lengths)}

    def sleeve(self, a, b):
        bars = self.bars
        if self.family == "HMA":
            if a not in self.trends:
                self.trends[a] = replay.hma(bars.close, a)
            trend = self.trends[a]
            if self.active_fib != b:
                tema, atr = replay.fib_basis(bars.close, bars.true_range, b)
                self.limits, self.guards = tuple(zip(*(replay.fib_bands(tema, atr, side) for side in (1, -1)), strict=True))
                self.active_fib = b
            signals = [replay.hma_signals(trend, self.hist, self.floating, limit, guard, bars.adjacent, side)
                       for side, limit, guard in zip((1, -1), self.limits, self.guards, strict=True)]
            limits, guards = self.limits, self.guards
        else:
            limits = guards = (np.zeros(0), np.zeros(0))
            signals = [replay.cross_signals(self.ema[a], self.ema[b], bars.close, bars.adjacent, side)
                       for side in (1, -1)]
        enter, leave = (native._signed(pos, neg, "both") for pos, neg in zip(*signals, strict=True))
        return enter, leave, limits, guards

    def features(self, indices, a, b, enter, limits):
        i = indices
        bars = self.bars
        side = enter[i]
        close, atr = bars.close[i], self.atr[i]
        if self.family == "HMA":
            trend = self.trends[a]
            # Ordinary least-squares slope of five HMA values with x = 0..4.
            slope = (2 * (trend[i] - trend[i - 4]) + trend[i - 1] - trend[i - 3]) / 10
            geometry = (slope, close - trend[i], close - np.where(side == 1, limits[0][i], limits[1][i]),
                        self.hist[i] - self.floating[i])
        else:
            fast, slow = self.ema[a], self.ema[b]
            gap = fast[i] - slow[i]
            geometry = (gap, close - slow[i], gap - (fast[i - 1] - slow[i - 1]), slow[i] - slow[i - 1])
        scaled = [np.divide(side * value, atr, out=np.zeros(len(i)), where=atr > 0)
                  for value in (*geometry, close - bars.close[i - 1])]
        result = np.column_stack((*scaled[:-1], side, scaled[-1], 10_000 * atr / close,
                                  np.full(len(i), a), np.full(len(i), b), (bars.session[i] & 1) != 0,
                                  (bars.session[i] & 2) != 0, self.clock[i])).astype(np.float32)
        if np.isinf(result).any():
            raise ValueError("Nonfinite native feature")
        # HMA can first signal before five HMA values are initialized.
        return np.nan_to_num(result, copy=False)

    def labels(self, indices, sleeve, hours):
        enter, leave, limits, guards = sleeve
        bars, minutes = self.bars, self.minutes
        costs = self.execution["base"]
        return independent(indices, minutes.clock, minutes.session, bars.first_trade, bars.decision,
                           bars.last_available, bars.session, self.quotes["base"], enter, leave, limits,
                           guards, self.frame, year_minute(2022), hours != "all", self.family == "HMA",
                           native.FX_FEE, costs.contract.point_value_usd if costs else 0.,
                           costs.fee_usd_per_side if costs else 0.)

    def book(self, case, enter, sleeve, hours):
        _, leave, limits, guards = sleeve
        bars, minutes = self.bars, self.minutes
        return replay.book(minutes.clock, minutes.session, bars.first_trade, bars.decision, bars.last_available,
                           bars.session, self.quotes.get(case, self.quotes["base"]), enter, leave, limits, guards,
                           self.frame, year_minute(2013), year_minute(2022), hours != "all", self.family == "HMA")


def _candidates(market, enter, hours):
    eligible = enter != 0
    if hours != "all":
        eligible &= market.bars.session != 0
    return np.flatnonzero(eligible)


def _train_sample(decisions, candidates):
    clock = decisions[candidates]
    bounds = np.searchsorted(clock, [year_minute(year) for year in range(2013, 2021)])
    result = []
    for left, right in zip(bounds[:-1], bounds[1:], strict=True):
        use = candidates[left:right]
        if len(use) > TRAIN_CAP:
            keys = stable_keys(clock[left:right])
            use = use[np.argpartition(keys, TRAIN_CAP - 1)[:TRAIN_CAP]]
        result.append(np.sort(use))
    return np.concatenate(result)


def _model(x, y, weights):
    norm = weights / weights.sum()
    mean = norm @ x
    scale = np.sqrt(norm @ ((x - mean) ** 2))
    scale[scale == 0] = 1
    model = Ridge(alpha=20., solver="cholesky")
    model.fit((x - mean) / scale, y, sample_weight=weights)
    slopes = model.coef_ / scale
    return slopes, float(model.intercept_ - mean @ slopes)


def fits(markets, roster):
    result = {}
    for hours in HOURS:
        chunks = []
        for index, market in enumerate(markets):
            for _, _, a, b in roster:
                sleeve = market.sleeve(a, b)
                enter, _, limits, _ = sleeve
                use = _train_sample(market.bars.decision, _candidates(market, enter, hours))
                values, known = market.labels(use, sleeve, hours)
                resolved = np.isfinite(values)
                use = use[resolved]
                chunks.append((market.features(use, a, b, enter, limits), market.bars.decision[use],
                               values[resolved], known[resolved], np.full(len(use), index, dtype=np.int32)))
        x, decision, values, known, market = (np.concatenate(parts) for parts in zip(*chunks, strict=True))
        years = decision_years(decision)
        for year in YEARS:
            cutoff = year_minute(year - 1)
            take = np.flatnonzero((years < year - 1) & (known < cutoff))
            if not len(take) or (known[take] <= decision[take]).any() or set(market[take]) != set(range(len(markets))):
                raise ValueError("Incomplete or invalid independent label support")
            weights = training_weights(take, market, decision * MINUTE_MS, known * MINUTE_MS)
            target = centered_training(values, take, market, years, weights)
            for arm in ARMS[1:]:
                width = x.shape[1] if arm == "clock" else x.shape[1] - len(CLOCK_COLUMNS)
                parameters = _model(x[take, :width].astype(float), target, weights)
                result[hours, year, arm] = (parameters, {
                    "fit_rows": len(take), "fit_rows_by_market": {m.pair: int((market[take] == i).sum())
                                                                    for i, m in enumerate(markets)},
                    "latest_known": int(known[take].max()), "fit_cutoff": cutoff,
                    "effective_rows": float(weights.sum() ** 2 / (weights @ weights)),
                    "features": width, "ridge_alpha": 20.,
                    "coefficients": parameters[0].tolist(), "intercept": parameters[1],
                })
    return result


def _masks(market, a, b, sleeve, hours, fitted):
    enter, _, limits, _ = sleeve
    candidate = _candidates(market, enter, hours)
    decision = market.bars.decision[candidate]
    views, diagnostics = {"fixed": enter}, {}
    for arm in ARMS[1:]:
        masked = enter.copy()
        for year in YEARS:
            lower, middle, upper = np.searchsorted(decision, [year_minute(n) for n in (year - 1, year, year + 1)])
            subset = candidate[lower:upper]
            weights, intercept = fitted[hours, year, arm][0]
            x = market.features(subset, a, b, enter, limits)
            scores = x[:, :len(weights)] @ weights + intercept
            prior = middle - lower
            keys = stable_keys(decision[lower:upper])
            flags, detail = threshold(scores[:prior], keys[:prior], scores[prior:], keys[prior:])
            masked[subset[prior:][~flags]] = 0
            diagnostics[arm, year] = {**detail, "candidates": len(flags), "selected": int(flags.sum())}
        views[arm] = masked
    return views, diagnostics


def _metrics(events, execution, revalue):
    counts = np.bincount(events["status"], minlength=len(replay.Status))
    _, net, bps = native._pnl(events, execution, revalue)
    known = np.isfinite(bps)
    if int(known.sum()) != counts[replay.Status.CLOSED]:
        raise ValueError("Native book missed its closed-path cash identity")
    return {
        "attempts": len(events), "opened": int((events["entry_minute"] >= 0).sum()),
        **{state.name.lower(): int(counts[state]) for state in replay.Status},
        "sum_net_bps": float(bps[known].sum()),
        "modeled_usd": float(net[known].sum()) if execution else None,
        "positive": int((bps[known] > 0).sum()),
        "long_closed": int((known & (events["side"] == 1)).sum()),
        "long_net_bps": float(bps[known & (events["side"] == 1)].sum()),
        "short_closed": int((known & (events["side"] == -1)).sum()),
        "short_net_bps": float(bps[known & (events["side"] == -1)].sum()),
    }


def _book_results(market, case, events, control):
    execution = market.execution[case]
    revalue = case == "stress" and execution is None
    if control is not None:
        measured = _metrics(events, execution, revalue)
        if any(measured[key] != int(control[key]) for key in ("attempts", "opened", *(s.name.lower() for s in replay.Status))):
            raise ValueError(f"The native fixed control changed: {market.pair}/{control['sleeve']}/{case}")
        result = measured["modeled_usd"] if execution else measured["sum_net_bps"] / 10_000
        if not isclose(result, float(control["sum_net_usd"]), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("The native fixed cash control changed")
    evaluation = events[events["decision"] >= year_minute(YEARS[0])]
    years = decision_years(evaluation["decision"])
    slots = np.searchsorted(market.bars.decision, evaluation["decision"])
    inside = market.bars.session[slots] != 0
    return {"overall": _metrics(evaluation, execution, revalue),
            "years": {year: _metrics(evaluation[years == year], execution, revalue) for year in YEARS},
            "outside_on_decision": _metrics(evaluation[~inside], execution, revalue)}


def run(data, baseline, family, group, frames, out):
    _, full_roster, reference = native.source_reference()
    roster = [sleeve for sleeve in full_roster if sleeve[0] == family]
    manifest = json.loads((baseline / "VERIFICATION.json").read_bytes())
    expected = {row["run"]: row["sha256"] for row in manifest["runs"]}
    hashes, markets, controls = {}, [], {}
    for pair in GROUPS[group]:
        folder = baseline / pair
        key = f"{pair}/RUN.json"
        receipt = sealed_json(folder / "RUN.json", expected[key])
        comparison = folder / "comparison.csv"
        hashes[pair] = {"run_sha256": expected[key], "comparison_sha256": _digest(comparison)}
        if hashes[pair]["comparison_sha256"] != receipt["files"]["comparison.csv"]:
            raise ValueError("The native comparison changed")
        with comparison.open(encoding="utf-8", newline="") as stream:
            controls[pair] = {(row["frame"], row["sleeve"], row["case"], row["hours"]): row
                              for row in csv.DictReader(stream) if row["phase"] == "development"}
        markets.append(Market(pair, _archive(data, pair), reference, receipt))

    out.mkdir(parents=True, exist_ok=False)
    for frame in frames:
        for market in markets:
            market.for_frame(frame, family, roster)
        with threadpool_limits(limits=1):
            fitted = fits(markets, roster)
            print(f"{family}/{group} {frame}m: fitted {len(fitted)} prior-only models", flush=True)
            records = []
            for market in markets:
                for _, name, a, b in roster:
                    sleeve = market.sleeve(a, b)
                    for hours in HOURS:
                        views, diagnostics = _masks(market, a, b, sleeve, hours, fitted)
                        for arm, mask in views.items():
                            base = market.book("base", mask, sleeve, hours)
                            stress = market.book("stress", mask, sleeve, hours) if market.execution["stress"] else base
                            for case, events in (("base", base), ("stress", stress)):
                                control = controls[market.pair][f"{frame}m", name, case, hours] if arm == "fixed" else None
                                records.append({"pair": market.pair, "sleeve": name, "hours": hours, "arm": arm,
                                                "case": case, **_book_results(market, case, events, control),
                                                "cutoffs": {year: diagnostics[arm, year] for year in YEARS}
                                                if arm != "fixed" else {}})
        _json(out / f"{frame}m.json", {
            "family": family, "asset_class": group, "frame": frame, "window": [2013, 2021], "score_years": YEARS,
            "roster": roster, "input_baselines": hashes, "source_reference": reference,
            "training_sample_cap_per_sleeve_market_cohort_year": TRAIN_CAP,
            "features": (*FEATURES[family], *COMMON, *CLOCK_COLUMNS), "sklearn": sklearn.__version__,
            "fit": {f"{hours}/{year}/{arm}": diagnostics for (hours, year, arm), (_, diagnostics) in fitted.items()},
            "records": records,
        })
        print(f"{family}/{group} {frame}m: {len(records)} books checked", flush=True)
    if any(market.bind(market.pair, market.archive) != market.binding for market in markets):
        raise ValueError("A native input archive changed during the run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "baseline", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--family", choices=FEATURES, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--frames", type=int, choices=SIGNAL_FRAMES, nargs="+", default=SIGNAL_FRAMES)
    args = parser.parse_args()
    run(args.data, args.baseline, args.family, args.group, args.frames, args.out)


if __name__ == "__main__":
    main()
