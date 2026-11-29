"""Replay fixed Shopster price responses in four matched development cohorts."""

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import copy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gzip
from pathlib import Path

from . import cfd_quotes
from .sessions import entry_sessions
from .shopster import playbook, replay
from .shopster_action_states import roster
from .shopster_development import MINUTE, SIGNAL_FRAMES, SYMBOLS, _binding, _clock, _digest, _ms, _write
from .shopster_drive_minutes import _archive, _price_response
from .shopster_market_tapes import CloseWitnesses, load_market_quotes, observed_minutes, signal_candles, stop_indices
from .shopster_nq_development import _order_path, scope, source_files as nq_sources
from .shopster_outcomes import _settings
from .shopster_tick_pilot import _json
from .shopster_timing_policies import book
from .shopster_timing_replay import TimingReplay


COHORTS = ("all_hours", "london", "new_york", "london_or_new_york")
SCENARIOS = ("base", "stress")
ENGINE = "shopster_four_market_price_response_v1"


def source_files():
    names = ("shopster_market_development.py", "shopster_market_tapes.py", "shopster_nq_close_witness.py")
    return {**nq_sources(), **{f"fx_index/{name}": _digest(Path(__file__).with_name(name)) for name in names}}


def _cohorts(clock):
    windows = entry_sessions(clock, clock + MINUTE)
    return ("all_hours", *(cohort for cohort, allowed in (
        ("london", "London" in windows), ("new_york", "New York" in windows), ("london_or_new_york", bool(windows)),
    ) if allowed))


def first_responses(parent, points):
    """Select an independent first response per session on the same parent."""
    selected = {}
    for row in parent.rows:
        if row.gate not in ("ELIGIBLE", "OUTSIDE_ENTRY_SESSION"):
            continue
        if not _price_response(row.signal, points[row.signal.decision.ordinal - 1]):
            continue
        order = row if row.eligible else replace(row, gate="ELIGIBLE")
        for cohort in _cohorts(order.decision):
            selected.setdefault(cohort, order)
        if len(selected) == len(COHORTS):
            break
    return selected


def _engines(minutes, candles, settings, tick):
    base = TimingReplay(minutes, candles, settings["base"], tick=tick)
    if "stress" not in settings:
        return {"base": base}
    stress = copy(base)
    stress.execution = settings["stress"]
    return {"base": base, "stress": stress}


def _points(engine):
    points = {}
    for point, prior in engine.hold_states.values():
        points[prior.ordinal] = prior
        points[point.ordinal] = point
    return points


def _pivots(signal):
    side = signal.side
    return {
        "A": {"time": signal.first.bar.start, "price": side * playbook._adverse(signal.first, side)},
        "B": {"time": signal.bounce.bar.start, "price": side * playbook._favorable(signal.bounce, side)},
        "C": {"time": signal.retest.bar.start, "price": side * playbook._adverse(signal.retest, side)},
    }


def _candidate(parent, segment, cohorts, order, engines, indices):
    signal = order.signal
    point = signal.decision
    raw = {
        "parent": parent.key, "side": signal.side, "segment_ms": segment, "decision": order.decision,
        "initial_stop": signal.stop, "risk_usd": parent.risk, "cohorts": cohorts,
        "decision_bid": point.bar.bid.close, "decision_macd": point.macd, "decision_signal": point.signal,
        "decision_depth": signal.depth_at(point.bar.bid.close),
        "sweep": playbook._adverse(signal.retest, signal.side) < playbook._adverse(signal.first, signal.side),
        "pivots": _pivots(signal),
    }
    raw["paths"] = {case: _order_path(engine, parent, order, indices[case]) for case, engine in engines.items()}
    return raw


class FrameStudy:
    def __init__(self, folder, parent_stream):
        self.folder, self.parent_stream = folder, parent_stream
        self.candidates = []
        self.witnesses = CloseWitnesses()
        self.counts = Counter()
        self.bars_by_year = Counter()

    def add(self, segment, minutes, candles, settings, indices, start):
        self.bars_by_year.update(slot.bar.end.year for slot in candles.slots if slot.bar is not None)
        self.counts["nonempty_signal_spans"] += 1
        frame = candles.minutes
        pip, tick = (cfd_quotes.POINT, cfd_quotes.TICK) if candles.pair in cfd_quotes.PROXIES else (.0001, .00001)
        engines = _engines(minutes, candles, settings, tick)
        base = engines["base"]
        self.witnesses.observe(minutes, frame, segment, base.hold_states)
        points = _points(base)
        for parent in roster(base, candles, pip, tick, points, score_from=start):
            self.counts["parents"] += 1
            selected = first_responses(parent, points)
            self.counts["price_response_parents"] += bool(selected)
            active = parent.activation
            _write(self.parent_stream, {
                "parent": parent.key, "side": active.signal.side, "segment_ms": segment,
                "activation": active.decision, "a_known_at": active.a_available, "b_known_at": active.b_available,
                "initial_stop": active.signal.stop, "risk_usd": parent.risk,
                "responses": {cohort: order.decision for cohort, order in selected.items()},
            })
            by_clock = {}
            for cohort, order in selected.items():
                entry = by_clock.setdefault(order.decision, (order, []))
                entry[1].append(cohort)
            for order, cohorts in by_clock.values():
                self.candidates.append(_candidate(parent, segment, cohorts, order, engines, indices))

    def write_signals(self, minute_clock):
        path = self.folder / "signals.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as sink:
            for row in self.candidates:
                opening = _ms(row["decision"] + MINUTE)
                offset = int(minute_clock.searchsorted(opening))
                row["paired_opening_observed"] = offset < len(minute_clock) and int(minute_clock[offset]) == opening
                for case, outcome in row["paths"].items():
                    if self.witnesses.extend(row["side"], row["decision"], outcome):
                        self.counts[f"earlier_close_proofs/{case}"] += 1
                _write(sink, row)
        self.counts["distinct_response_decisions"] = len(self.candidates)
        return path

    def write_books(self):
        path = self.folder / "booked.jsonl.gz"
        scores, counts = {}, {}
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as sink:
            for cohort in COHORTS:
                candidates = {row["parent"]: row for row in self.candidates if cohort in row["cohorts"]}
                scores[cohort] = {}
                counts[cohort] = {
                    "price_response": len(candidates),
                    "paired_opening_observed": sum(row["paired_opening_observed"] for row in candidates.values()),
                    "scenario_candidate_status": {},
                }
                for case in SCENARIOS:
                    choices = [(key, row["risk_usd"], row["paths"].get(case, row["paths"]["base"]))
                               for key, row in candidates.items()]
                    counts[cohort]["scenario_candidate_status"][case] = dict(
                        Counter(outcome["status"] for _, _, outcome in choices))
                    scores[cohort][case], booked = book(choices)
                    resting = [(key, risk, dict(outcome, flat_at=outcome["resting_stop_flat_at"])
                                if "resting_stop_flat_at" in outcome else outcome) for key, risk, outcome in choices]
                    scores[cohort][case]["resting_stop_only"] = book(resting)[0]
                    for key, status, outcome in booked:
                        parent = candidates[key]
                        _write(sink, {
                            "scenario": case, "cohort": cohort, "parent": key, "status": status,
                            "segment_ms": parent["segment_ms"], "decision": parent["decision"],
                            "risk_usd": parent["risk_usd"], "path": outcome,
                        })
        self.counts["signal_bars"] = sum(self.bars_by_year.values())
        return path, {**self.counts, "by_cohort": counts, "signal_bars_by_year": dict(self.bars_by_year)}, scores


def _cost_assumptions(settings):
    if settings["base"] is not None:
        return {case: {"execution": asdict(execution), "contracts": 2} for case, execution in settings.items()}
    return {
        "base": {"usd_notional": replay.INTENDED_USD, "fee_rate_per_side": replay.FEE_RATE, "slices": 2},
        "stress": {"usd_notional": replay.INTENDED_USD, "fee_rate_per_side": 2 * replay.FEE_RATE, "slices": 2,
                   "overlay": "Extra half-spread per executed side on the same paired fills"},
    }


def run(data, pair, out, *, frames=SIGNAL_FRAMES, smoke=False):
    if pair not in SYMBOLS or not frames or any(frame not in SIGNAL_FRAMES for frame in frames) or len(set(frames)) != len(frames):
        raise ValueError("Choose one admitted market and unique supported signal frames")
    start, end = scope(smoke)
    archive = _archive(data, pair)
    bind = cfd_quotes.binding if pair in cfd_quotes.PROXIES else _binding
    binding, sources = bind(pair, archive), source_files()
    quotes, coverage = load_market_quotes(pair, archive, start, end)
    clock = quotes["minute_ms"]
    annual_edges = [clock.searchsorted(_ms(datetime(year, 1, 1, tzinfo=timezone.utc)))
                    for year in range(start.year, end.year + 2)]
    coverage["observed_minutes_by_year"] = {str(year): int(right - left)
                                            for year, left, right in zip(range(start.year, end.year + 1),
                                                                         annual_edges, annual_edges[1:])
                                            if right > left}
    settings = _settings(pair, stress=True)
    indices = stop_indices(pair, quotes, settings)
    out.mkdir(parents=True, exist_ok=False)
    studies = {}
    with ExitStack() as stack:
        for frame in frames:
            folder = out / f"{frame}m"
            folder.mkdir()
            writer = stack.enter_context(gzip.open(folder / "parents.jsonl.gz", "wt", encoding="utf-8", compresslevel=3))
            studies[frame] = FrameStudy(folder, writer)
        announced = None
        for segment, minutes in observed_minutes(pair, quotes, end):
            quarter = (_clock(segment).year, (_clock(segment).month - 1) // 3 + 1)
            if quarter != announced:
                print(f"{pair} {quarter[0]} Q{quarter[1]}, "
                      f"{sum(s.counts['parents'] for s in studies.values()):,} setups so far", flush=True)
                announced = quarter
            for frame, study in studies.items():
                candles = signal_candles(minutes, frame)
                if candles is not None and candles.slots:
                    study.add(segment, minutes, candles, settings, indices, start)
    for frame, study in studies.items():
        signals = study.write_signals(clock)
        booked, counts, books = study.write_books()
        if bind(pair, archive) != binding or source_files() != sources:
            raise ValueError("Reference source changed during replay")
        files = (study.folder / "parents.jsonl.gz", signals, booked)
        evidence = {
            "engine": ENGINE, "pair": pair, "frame": frame, "smoke": smoke,
            "start_inclusive": start.isoformat(), "availability_cutoff_exclusive": end.isoformat(),
            "source_binding": binding, "source_files": sources, "coverage": coverage,
            "cost_assumptions": _cost_assumptions(settings), "counts": counts, "books": books,
            "scope": "Separate continuous one-position books with original fixed stops and native contextual exits",
            "flat_proof": "Later certain stop or two consecutive complete-close decisions with exact observed openings",
            "file_sha256": {path.name: _digest(path) for path in files},
        }
        _json(study.folder / "DEVELOPMENT.json", evidence)
        print(f"{pair} {frame}m, {counts.get('parents', 0):,} setups and {counts['distinct_response_decisions']:,} decisions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--pair", required=True, choices=SYMBOLS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, nargs="+", choices=SIGNAL_FRAMES, default=SIGNAL_FRAMES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.data, args.pair, args.out, frames=args.frames, smoke=args.smoke)


if __name__ == "__main__":
    main()
