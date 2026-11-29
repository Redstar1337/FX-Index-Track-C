"""Extract Shopster event-timing evidence on a predetermined development calendar."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import cfd_quotes, shopster_cfd
from .shopster import market
from .shopster_action_states import roster
from .shopster_action_study import source_files
from .shopster_anchor_parity import archive_receipts
from .shopster_development import SIGNAL_FRAMES, SYMBOLS, _digest, _ms, _schedule, _write
from .shopster_drive_minutes import CALIBRATION, EVALUATION, _archive, _history, _minute_tapes
from .shopster_outcomes import _settings
from .shopster_pilot_ticks import utc
from .shopster_tick_pilot import _json
from .shopster_timing_policies import scenario_entry, select_entries
from .shopster_timing_replay import PROGRESS_LEVELS, TimingReplay


CALENDAR_SALT = "shopster-event-timing-monthly-v1"
ENGINE = "shopster_event_timing_v1"


def sampled_weeks():
    """One complete weekday block wholly inside each month, selected by a fixed hash."""
    starts = []
    for year in range(2013, 2022):
        for month in range(1, 13):
            first = date(year, month, 1)
            monday = first + timedelta(days=(7 - first.weekday()) % 7)
            weeks = []
            while (monday + timedelta(days=4)).month == month:
                weeks.append(monday.isoformat())
                monday += timedelta(days=7)
            starts.append(min(weeks, key=lambda week: sha256(f"{CALENDAR_SALT}/{week}".encode()).digest()))
    return tuple(starts)


def _sources():
    paths = ("shopster_timing_replay.py", "shopster_timing_policies.py", "shopster_timing_sample.py")
    return {**source_files(), **{f"fx_index/{path}": _digest(Path(__file__).with_name(path)) for path in paths}}


def _tapes(pair, source, week, schedule, coverage):
    start = utc(week)
    left, right = _ms(start), _ms(start + timedelta(days=5))
    clock = schedule[schedule.searchsorted(left):schedule.searchsorted(right)]
    try:
        yield from _minute_tapes(pair, source, week, clock, coverage)
    except ValueError:
        # Preserve a scored block with no rows; malformed prices in a nonempty block still fail.
        check = pq.read_table(source, columns=["minute_ms"], use_threads=False,
                              filters=[("minute_ms", ">=", left), ("minute_ms", "<", right)])
        if len(check):
            raise
        coverage[week] = {"paired_minutes": 0, "valid_minutes": 0, "streamed_minutes": 0,
                          "longest_segment_minutes": 0}


def _parent_record(parent, engines, points, approaches, pair, frame, week):
    selected, shape = select_entries(parent, points, approaches)
    clocks = {name: row.decision.isoformat() if row else None for name, row in selected.items()}
    orders = {row.decision.isoformat(): row for row in selected.values() if row is not None}
    arms, states = {}, {}
    for scenario, engine in engines.items():
        labels = {}
        for clock, row in orders.items():
            path, observed = scenario_entry(engine, parent, row, strict=clock == clocks["strict"])
            labels[clock] = path
            if observed:
                states[scenario] = observed
        arms[scenario] = labels
    first = parent.activation.signal
    return {
        "pair": pair, "frame": frame, "week": week, "parent": parent.key, "episode": parent.activation.episode,
        "side": first.side, "activation": parent.activation.decision,
        "initial_stop": first.stop, "risk_usd": parent.risk, "p0_bid": first.decision.bar.bid.close,
        "a_known_at": parent.activation.a_available, "b_known_at": parent.activation.b_available,
        "first_gate": parent.rows[0].gate, "flat_states": len(parent.rows), "parent_end": parent.retired.reason,
        "clocks": clocks, "shape": shape, "orders": arms, "held": states,
    }


def _extract_market(pair, data, out, weeks):
    calendar = _schedule(utc(weeks[-1]) + timedelta(days=5), np)
    source = _archive(data, pair)
    cfd = pair in cfd_quotes.PROXIES
    derive = shopster_cfd.derive if cfd else market.derive
    pip, tick = (cfd_quotes.POINT, cfd_quotes.TICK) if cfd else (.0001, .00001)
    coverage, counts = {}, Counter()
    path = out / f"{pair}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as stream:
        for index, week in enumerate(weeks, 1):
            first_decision = utc(week) + timedelta(days=1)
            for minutes in _tapes(pair, source, week, calendar, coverage):
                for frame in SIGNAL_FRAMES:
                    candles = derive(minutes, frame)
                    points, approaches = _history(candles)
                    engines = {name: TimingReplay(minutes, candles, execution, tick=tick)
                               for name, execution in _settings(pair, stress=True).items()}
                    for parent in roster(engines["base"], candles, pip, tick, points, score_from=first_decision):
                        row = _parent_record(parent, engines, points, approaches, pair, frame, week)
                        _write(stream, row)
                        counts["parents"] += 1
                        counts["held_parents"] += int(bool(row["held"].get("base")))
                        counts["base_held_states"] += len(row["held"].get("base", ()))
            if index == len(weeks) or index % 12 == 0:
                print(f"{pair}: {index}/{len(weeks)} weeks, {counts['parents']:,} parents, "
                      f"{counts['held_parents']:,} witnessed held parents", flush=True)
    return {"file": path.name, "sha256": _digest(path), "counts": counts, "coverage": coverage}


def extract(data, out, *, pilot=False, workers=4):
    weeks = (*CALIBRATION, *EVALUATION) if pilot else sampled_weeks()
    sources, archives = _sources(), archive_receipts(data)
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pair: pool.submit(_extract_market, pair, data, out, weeks) for pair in SYMBOLS}
        results = {pair: future.result() for pair, future in futures.items()}
    if _sources() != sources or archive_receipts(data) != archives:
        raise ValueError("Shopster evidence sources changed during extraction")
    result = {
        "engine": ENGINE, "pilot": pilot, "weeks": weeks,
        "month_selector": None if pilot else CALENDAR_SALT,
        "fit_period": "2013-2017 initially, expands annually before 2019-2021 scores" if not pilot else "2016-2018 pilot",
        "anchor_frames": SIGNAL_FRAMES, "barriers_net_r": PROGRESS_LEVELS, "sources": sources,
        "archive_receipts": archives, "markets": results,
        "warmup": "Monday in each selected week. Decisions Tuesday through Friday, censored at unavailable evidence.",
        "execution": "existing base and stress quote cases, exact T+1 minute opening",
    }
    _json(out / "SAMPLE.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = cli.parse_args()
    extract(args.data, args.out, pilot=args.pilot, workers=args.workers)


if __name__ == "__main__":
    main()
