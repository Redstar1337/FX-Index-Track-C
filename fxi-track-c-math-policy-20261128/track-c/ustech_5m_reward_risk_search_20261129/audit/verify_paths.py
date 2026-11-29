"""Check bracket records against independent original-cache replay."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from math import isclose, isnan, nan
import os
from pathlib import Path

from audit_core import (
    BASE_PAD, OriginalDayCache, SignedMinute, executable_minute, first_target_range,
    fixtures, next_open_bracket,
)


HERE = Path(__file__).resolve().parent
PACKET = HERE.parent
GRID = tuple(product((.05, .10, .15, .20, .25, .30, .40), (.05, .10, .20, None), (30, 60)))
TARGET, STOP, EXPIRY = 1, 2, 4
STATUS = {"unavailable": 0, "cancelled": 1, "entry_unknown": 2, "exit_unknown": 3, "priced": 4}
REASONS = (
    "ineligible", "unavailable_adr", "incomplete_decision_bar", "outside_entry_clock",
    "prefill_latency_guaranteed", "prefill_latency_possible", "prefill_open",
    "missing_prefill_latency", "missing_entry_open", "missing_latency_and_entry_open",
    "missing_monitored_minute", "missing_next_open", "opening_barrier", "next_open", "expiry_open",
)
INT_COLUMNS = (
    "status", "reason", "entry_t", "expiry_t", "release_t", "event_t", "trigger_mask", "event_mask",
    "event_gap_t", "settlement_gap_t",
)
REAL_COLUMNS = (
    "entry_price", "exit_price", "target_price", "stop_price", "risk_points", "reward_risk",
    "gross_bps", "sided_bps", "net_bps", "stress_bps", "stop_gap_bps", "target_gap_bps",
    "target_first_lo", "target_first_hi",
)
CLOCK_COLUMNS = ("entry_t", "expiry_t", "release_t", "event_t", "event_gap_t", "settlement_gap_t")


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_once(filename, obj):
    with (HERE / filename).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def opening_lookup(cache, session, start, cash_end):
    utc_start, readings = cache.day(session)
    data = {-1: {}, 1: {}}
    for timestamp in range(start, cash_end):
        b, a = readings[timestamp - utc_start]
        if b is not None and a is not None:
            for side in (-1, 1):
                minute = executable_minute(b, a, side)
                if minute is not None:
                    data[side][timestamp] = minute
    return data


def first_event_set(data, start, deadline, floor, ceiling):
    possible = set()
    gap = -1
    for t in range(start, deadline + 1):
        bar = data.get(t)
        if bar is None:
            possible.update((TARGET, STOP, EXPIRY))
            gap = t
            break
        if bar.opening >= ceiling:
            possible.add(TARGET)
            break
        if bar.opening <= floor:
            possible.add(STOP)
            break
        if t == deadline:
            possible.add(EXPIRY)
            break
        if bar.high_possible >= ceiling:
            possible.add(TARGET)
        if bar.low_possible <= floor:
            possible.add(STOP)
        if bar.high_guaranteed >= ceiling or bar.low_guaranteed <= floor:
            break
    return sum(possible), gap


def path_reference(data, t, session_start, session_end, eligible, adr, side, configuration):
    """Return integer and cash-flow evidence for one chosen action candidate."""
    output = dict.fromkeys(REAL_COLUMNS, nan)
    output.update(dict.fromkeys(INT_COLUMNS, -1))
    output.update(status=0, reason=0, trigger_mask=0, event_mask=0)
    if not eligible:
        return output
    if not adr > 0:
        return dict(output, reason=1)
    target_fraction, stop_fraction, horizon = GRID[configuration]
    entry_t = t + 1
    flat = session_end - 1
    deadline = min(t + horizon, flat)
    if t - session_start < 5 or entry_t >= flat:
        return dict(output, reason=3)
    prior = [data.get(previous) for previous in range(t - 5, t)]
    if any(x is None for x in prior):
        return dict(output, reason=2)
    output.update(entry_t=entry_t, expiry_t=deadline, release_t=flat)
    opening = data.get(entry_t)
    latency = data.get(t)
    structural = stop_fraction is None
    stop = min(bar.low_possible for bar in prior) - .25 if structural else nan
    if structural:
        output["stop_price"] = side * stop
        pre_open_contact = latency is not None and latency.low_possible <= stop
        opening_contact = opening is not None and opening.opening <= stop
        if pre_open_contact or opening_contact:
            cancellation = ("prefill_latency_guaranteed" if latency.low_guaranteed <= stop
                            else "prefill_latency_possible") if pre_open_contact else "prefill_open"
            return dict(output, status=1, reason=REASONS.index(cancellation), release_t=entry_t,
                        event_t=t if pre_open_contact else entry_t, gross_bps=0., sided_bps=0.,
                        net_bps=0., stress_bps=0., target_first_lo=0., target_first_hi=0.)
    missing = opening is None
    delayed = structural and latency is None
    if missing or delayed:
        reason = 9 if missing and delayed else 7 if delayed else 8
        gap = t if delayed else entry_t
        return dict(output, status=2, reason=reason, event_mask=7, event_gap_t=gap, settlement_gap_t=gap,
                    target_first_lo=0., target_first_hi=1.)
    entry_quote = opening.entry
    target_distance = target_fraction * adr
    target = entry_quote + target_distance
    if not structural:
        stop = entry_quote - stop_fraction * adr
    risk = entry_quote - stop
    output.update(entry_price=side * entry_quote, target_price=side * target, stop_price=side * stop,
                  risk_points=risk, reward_risk=target_distance / risk)
    event_mask, event_gap = first_event_set(data, entry_t, deadline, stop, target)
    output.update(event_mask=event_mask, event_gap_t=event_gap, target_first_lo=float(event_mask == TARGET),
                  target_first_hi=float(bool(event_mask & TARGET)))
    reason, at, price = next_open_bracket(data, entry_t, deadline, stop, target)
    if reason == "missing":
        prior_bar = data.get(at - 1) if at > entry_t else None
        trigger = 0
        if prior_bar is not None:
            trigger = TARGET * (prior_bar.high_possible >= target) + STOP * (prior_bar.low_possible <= stop)
        return dict(output, status=3, reason=11 if trigger else 10, event_t=at - 1 if trigger else at,
                    trigger_mask=trigger, settlement_gap_t=at)
    trigger = {"stop_open": STOP, "target_open": TARGET, "stop_touch": STOP, "target_touch": TARGET,
               "dual_touch": TARGET | STOP, "expiry": EXPIRY}[reason]
    at_touch = reason.endswith("_touch")
    event_t = at - 1 if at_touch else at
    notional = side * entry_quote
    scale = 10000 / notional
    px_change = price - entry_quote
    output.update(status=4, reason=13 if at_touch else 14 if reason == "expiry" else 12,
                  event_t=event_t, release_t=at, trigger_mask=trigger,
                  exit_price=side * price, gross_bps=(px_change + 2 * BASE_PAD) * scale,
                  sided_bps=px_change * scale, net_bps=(px_change - .61) * scale,
                  stress_bps=10000 * (px_change - .86) / (notional + side * .125))
    if trigger & STOP:
        output["stop_gap_bps"] = max(0., (stop - price) * scale)
    if trigger & TARGET:
        output["target_gap_bps"] = (price - target) * scale
    return output


def compare(reference, actual, key):
    for name in INT_COLUMNS:
        if int(actual[name]) != reference[name]:
            raise AssertionError((key, name, reference[name], int(actual[name])))
    errors = []
    for name in REAL_COLUMNS:
        x, y = reference[name], float(actual[name])
        alike = (isnan(x) and isnan(y)) or isclose(x, y, abs_tol=5e-11, rel_tol=2e-13)
        if not alike:
            raise AssertionError((key, name, x, y))
        if not isnan(x):
            errors.append(abs(x - y))
    return max(errors, default=0.)


def production_fixtures():
    """Read the production source with synthetic inputs and no JIT filesystem cache."""
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    import numpy as np

    spec = spec_from_file_location("audit_brackets", PACKET / "paths/brackets.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    def projected(op=100., low=None, high=None, known_low=None, known_high=None):
        return SignedMinute(op, op + .75, op if low is None else low, op if known_low is None else known_low,
                            op if known_high is None else known_high, op if high is None else high)

    cases = (
        ("through_stop_on_filled_open", {}, 0, 10., 42, True, +1, 4, 12),
        ("short_signed_open", {}, 0, 100., 42, True, -1, 4, 14),
        ("strict_scheduled_expiry", {24: projected(100., 90., 115., 90., 115.)}, 0, 100., 25, True, +1, 4, 14),
        ("same_minute_both", {7: projected(100., 95., 110., 95., 110.), 8: projected(106.)},
         0, 100., 42, True, +1, 4, 13),
        ("short_signed_target_open", {7: projected(106.)}, 0, 100., 42, True, -1, 4, 12),
        ("next_open_required", {7: projected(100., 95., 110., 95., 110.), 8: None},
         0, 100., 42, True, +1, 3, 11),
        ("incomplete_monitoring", {7: None}, 0, 100., 42, True, +1, 3, 10),
        ("missing_open", {6: None}, 0, 100., 42, True, +1, 2, 8),
        ("missing_structural_latency", {5: None}, 6, 100., 42, True, +1, 2, 7),
        ("missing_structural_both", {5: None, 6: None}, 6, 100., 42, True, +1, 2, 9),
        ("clear_preopen_cancels_despite_unknown_entry", {5: projected(100., 99.6, 101., 99.6, 101.), 6: None},
         6, 100., 42, True, +1, 1, 4),
        ("latent_possible_cancels_despite_unknown_entry", {5: projected(100., 99.6, 101., 99.9, 101.), 6: None},
         6, 100., 42, True, +1, 1, 5),
        ("opening_cancels_structure", {6: projected(99.5)}, 6, 100., 42, True, +1, 1, 6),
        ("decision_incomplete", {4: None}, 6, 100., 42, True, +1, 0, 2),
        ("causal_ineligible", {10: projected(1000.)}, 6, nan, 42, False, +1, 0, 0),
    )
    for name, changes, config, adr, end, eligible, side, expected_status, expected_reason in cases:
        data = {i: projected() for i in range(end)}
        data.update(changes)
        if side == -1:
            data = {i: SignedMinute(*(v - 200 for v in vars(bar).values())) if bar is not None else None
                    for i, bar in data.items()}
        x = np.full((end, 7), np.nan)
        for i, bar in data.items():
            if bar is not None:
                x[i] = (bar.opening, bar.opening, bar.low_possible, bar.low_guaranteed, bar.high_guaranteed,
                        bar.high_possible, bar.entry)
        target, stop, expiry = GRID[config]
        i, r = np.empty(len(INT_COLUMNS), dtype=np.int64), np.empty(len(REAL_COLUMNS))
        module.one(x, side, 5, adr, target, -1. if stop is None else stop, expiry, eligible, i, r)
        reference = path_reference(data, 5, 0, end, eligible, adr, side, config)
        assert (reference["status"], reference["reason"]) == (expected_status, expected_reason), name
        if reference["status"] in (3, 4):
            oriented_stop, oriented_target = side * reference["stop_price"], side * reference["target_price"]
            mo = first_target_range(data, 6, min(5 + expiry, end - 1), oriented_stop, oriented_target)
            assert mo == (reference["target_first_lo"], reference["target_first_hi"]), name
        actual = dict(zip((*INT_COLUMNS, *REAL_COLUMNS), (*i, *r), strict=True))
        compare(reference, actual, name)
    return [case[0] for case in cases]


def confirm_release(year, lockfile):
    """Require a packet-local stage receipt before decoding any real quotes."""
    if not lockfile.is_file() or lockfile.resolve().parent not in (PACKET, PACKET / "paths", PACKET / "learn"):
        raise ValueError("A packet-local stage lock is required")
    if year >= 2020 and lockfile.name != "EVAL_CALL_LOCK.json":
        raise ValueError("Evaluation decode requires EVAL_CALL_LOCK.json")
    for name, expected in json.loads(lockfile.read_bytes())["files"].items():
        artifact = (PACKET / name).resolve()
        if not artifact.is_relative_to(PACKET) or file_sha(artifact) != expected:
            raise ValueError(f"Stage lock mismatch at {name}")
    return file_sha(lockfile)


def compare_file(year, paths, lockfile, representative_only):
    """Full accounting on evaluation, or deterministic first witnesses for each transition."""
    import pandas as pd
    import pyarrow.parquet as pq

    lock_sha = confirm_release(year, lockfile)
    certificate = paths.with_suffix(".json")
    source_seal = json.loads(certificate.read_bytes())
    path_digest = file_sha(paths)
    if source_seal["year"] != year or source_seal["files"][paths.relative_to(PACKET).as_posix()] != path_digest:
        raise ValueError("Path seal differs from the released annual output")
    if source_seal["files"][lockfile.relative_to(PACKET).as_posix()] != lock_sha:
        raise ValueError("Path seal lacks the exact authorized stage lock")
    source = OriginalDayCache([year])
    prefix_file = PACKET / "inputs/PREFIX.parquet"
    prefix = pd.read_parquet(prefix_file, columns=["date", "year", "t", "session_end", "offset", "eligible", "adr"],
                             filters=[("year", "==", year)])
    bounds = ({"start": int(prefix.t.min()), "end": int(prefix.t.max()), "last_session": str(prefix.date.max())})
    if prefix.empty or not prefix.year.eq(year).all() or prefix.t.duplicated().any():
        raise ValueError("invalid prefix stage keys")
    columns = ["t", "side", "config_id", *INT_COLUMNS, *REAL_COLUMNS]
    known_keys = prefix.set_index("t")
    seen = set()
    reason_counts = Counter()
    tally = Counter()
    max_error = 0.
    total = 0
    day_prices = {}
    examples = []
    parquet = pq.ParquetFile(paths)
    for batch in parquet.iter_batches(batch_size=100000, columns=columns, use_threads=False):
        data = batch.to_pandas()
        if not data.t.isin(known_keys.index).all():
            raise ValueError("path records outside the released prefix")
        data = data.join(known_keys[["date", "offset", "session_end", "adr", "eligible"]], on="t", validate="many_to_one")
        if representative_only:
            data = (data.assign(side_and_mask=data.trigger_mask * 10 + data.event_mask)
                    .drop_duplicates(["side", "config_id", "status", "reason", "side_and_mask"]))
        for row in data.itertuples(index=False, name=None):
            actual = dict(zip(data.columns, row, strict=True))
            side, t, config = (int(actual[k]) for k in ("side", "t", "config_id"))
            if side not in (-1, 1) or not 0 <= config < len(GRID):
                raise ValueError("unknown path side or configuration")
            key = (t, side, config)
            if key in seen:
                raise ValueError(f"duplicate path key {key}")
            state = (int(actual["status"]), int(actual["reason"]), int(actual["trigger_mask"]), int(actual["event_mask"]))
            reason_counts[state] += 1
            if representative_only and tally[(side, *state)] >= 4:
                continue
            seen.add(key)
            day = str(actual["date"])
            session_start = t - int(actual["offset"])
            session_end = int(actual["session_end"])
            if day not in day_prices:
                if len(day_prices) == 4:
                    day_prices.pop(next(iter(day_prices)))
                day_prices[day] = opening_lookup(source, day, session_start, session_end)
            reference = path_reference(day_prices[day][side], t, session_start, session_end, bool(actual["eligible"]),
                                       float(actual["adr"]), side, config)
            max_error = max(max_error, compare(reference, actual, key))
            if tally[(side, *state)] == 0:
                examples.append({"date": day, "t": t, "side": side, "configuration": config,
                                 "status": state[0], "reason": REASONS[state[1]], "economic_trigger_mask": state[2],
                                 "target_order_mask": state[3]})
            tally[(side, *state)] += 1
            total += 1
    if not representative_only:
        configs = {key[2] for key in seen}
        expected = len(prefix) * 2 * len(configs)
        if configs != set(source_seal["config_ids"]) or expected != len(seen) or total != parquet.metadata.num_rows:
            raise AssertionError(("incomplete selected geometry grid", len(seen), expected))
    return {"year": year, "prefix_bounds": bounds, "stage_lock": lockfile.name, "stage_lock_sha256": lock_sha,
            "path_file": paths.relative_to(PACKET).as_posix(), "path_file_sha256": path_digest,
            "path_seal_sha256": file_sha(certificate),
            "prefix_file_sha256": file_sha(prefix_file), "checked_rows": total,
            "path_file_rows": parquet.metadata.num_rows, "representative_only": representative_only,
            "distinct_price_source_files": len(source.opened), "raw_file_sha256": source.opened,
            "max_absolute_numeric_difference": max_error, "witnesses": examples,
            "finished_utc": datetime.now(timezone.utc).isoformat()}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("synthetic", "source"))
    cli.add_argument("--year", type=int, choices=(2018, 2019, 2020, 2021))
    cli.add_argument("--path", type=Path)
    cli.add_argument("--lock", type=Path)
    cli.add_argument("--transitions-only", action="store_true")
    cli.add_argument("--seal-synthetic", action="store_true")
    args = cli.parse_args()
    if args.stage == "synthetic":
        result = {"issued_utc": datetime.now(timezone.utc).isoformat(),
                  "standalone_checks": fixtures(), "independent_vs_production": production_fixtures(),
                  "files": {name: file_sha(HERE / name) for name in ("audit_core.py", "verify_paths.py", "PRESCORE_REVIEW.md")},
                  "production_brackets_sha256": file_sha(PACKET / "paths/brackets.py"), "real_price_bodies_opened": 0}
        if args.seal_synthetic:
            write_once("PRESCORE_FIXTURES.json", result)
        print(json.dumps({"fixtures": len(result["standalone_checks"]) + len(result["independent_vs_production"])}, indent=2))
    else:
        if args.year is None or args.path is None or args.lock is None:
            cli.error("Source requires year, path and stage lock explicitly.")
        result = compare_file(args.year, args.path.resolve(), args.lock.resolve(), args.transitions_only)
        write_once(f"PATH_READBACK_{args.year}.json", result)
        print(json.dumps({"year": args.year, "rows": result["checked_rows"], "price_files": result["distinct_price_source_files"],
                          "maximum_absolute_difference": result["max_absolute_numeric_difference"]}, indent=2))


if __name__ == "__main__":
    main()
