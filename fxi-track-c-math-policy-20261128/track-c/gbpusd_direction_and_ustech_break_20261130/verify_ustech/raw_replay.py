"""Rebuild original USTech 5m break watches and settlements from the paired minute tape."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pyarrow.fs import LocalFileSystem

from source_readback import ORIGINAL, data, epoch_minute, pin, raw_metadata, read_json

MINUTE = 60_000
OPEN_PAD = 0.375
STRESS_PAD = 0.125
POINT_FEE = 0.61 / 2
STOP_INCREMENT = 0.25
QUOTE_COLUMNS = [
    "bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close",
    "bid_volume", "ask_volume",
]
WATCH_COLUMNS = ["pid", "date_id", "year", "decision", "side", "blow", "bhigh", "stop_break", "k", "bstart"]
OUTCOME_COLUMNS = [
    "pid", "date_id", "year", "decision", "side", "status", "reason", "entry_i", "release_i",
    "stop_px", "entry_px", "exit_px", "risk_px", "gross", "net", "stress", "fill_known",
]


def paired_minutes():
    source, spans, safe, metadata = raw_metadata()
    start = epoch_minute("2017-01-01") * MINUTE
    end = epoch_minute("2021-12-21") * MINUTE
    groups = [i for i in safe if spans[i].max >= start and spans[i].min < end]
    assert all(spans[i].max < epoch_minute("2022-01-01") * MINUTE for i in groups)
    path = Path(source["archive"])
    assert path.stat().st_size == read_json(Path(source["manifest"]))["archive"]["size_bytes"]
    fragment = ds.ParquetFileFormat().make_fragment(path.as_posix(), filesystem=LocalFileSystem(), row_groups=groups)
    date_filter = (ds.field("minute_ms") >= start) & (ds.field("minute_ms") < end)
    columns = ["minute_ms", *QUOTE_COLUMNS]
    left = fragment.to_table(columns=columns, filter=date_filter, use_threads=False)
    right = fragment.to_table(columns=columns, filter=date_filter, use_threads=False)
    assert left.equals(right)
    tape = left.to_pandas().set_index("minute_ms", verify_integrity=True)
    assert tape.index.is_monotonic_increasing and tape.index[0] >= start and tape.index[-1] < end
    assert (tape.index % MINUTE == 0).all()
    fingerprints = sha256()
    fingerprints.update(tape.index.to_numpy(dtype="<i8").tobytes())
    for name in QUOTE_COLUMNS:
        fingerprints.update(tape[name].to_numpy(dtype="<f8").tobytes())
    return tape, {
        **metadata, "consumed_row_groups": groups, "projected_rows": len(tape),
        "first_returned_minute_utc": str(pd.to_datetime(tape.index[0], unit="ms", utc=True)),
        "last_returned_minute_utc": str(pd.to_datetime(tape.index[-1], unit="ms", utc=True)),
        "projected_minute_frame_sha256": fingerprints.hexdigest(),
        "identical_read_count": 2, "whole_mixed_archive_hashed": False,
    }


def day_quotes(tape, session):
    minutes = np.arange(session.open_minute, session.close_minute, dtype=np.int64)
    day = tape.reindex(minutes * MINUTE).loc[:, QUOTE_COLUMNS].to_numpy(float, copy=True)
    bo, bh, bl, bc, ao, ah, al, ac, bv, av = day.T
    good = (
        np.isfinite(day).all(axis=1) & (ao > bo) & (ac >= bc) & (bv > 0) & (av > 0)
        & (bl > 0) & (al > 0) & (bl <= np.minimum(bo, bc)) & (al <= np.minimum(ao, ac))
        & (bh >= np.maximum(bo, bc)) & (ah >= np.maximum(ao, ac))
    )
    day[~good] = np.nan
    return day


def liquidation_coordinates(day, side):
    bo, bh, bl, bc, ao, ah, al, ac = day[:, :8].T
    midpoint = (bo + ao) / 2
    closing_midpoint = (bc + ac) / 2
    cross_one, cross_two = (bh + al) / 2, (bl + ah) / 2
    if side == 1:
        adverse = (bl + al) / 2
        definite = np.minimum.reduce([cross_one, cross_two, midpoint, closing_midpoint, al])
    else:
        adverse = -(bh + ah) / 2
        definite = -np.maximum.reduce([cross_one, cross_two, midpoint, closing_midpoint, bh])
    return side * midpoint - OPEN_PAD, adverse - OPEN_PAD, definite - OPEN_PAD, side * midpoint + OPEN_PAD


def settlement(day, side, decision, stop, coordinates):
    liquidation, adverse, definite, entries = coordinates
    fill, end = decision + 1, len(day) - 1
    result = {"entry_i": fill, "stop_px": side * stop, "entry_px": np.nan, "exit_px": np.nan, "risk_px": np.nan}
    if adverse[decision] <= stop or liquidation[fill] <= stop:
        reason = 1
        if adverse[decision] <= stop:
            reason = 6 if definite[decision] <= stop else 7
        return {**result, "release_i": fill, "status": 0, "reason": reason,
                "gross": 0.0, "net": 0.0, "stress": 0.0, "fill_known": 1}

    result.update(release_i=end, status=3, reason=5, gross=np.nan, net=np.nan, stress=np.nan, fill_known=0)
    if not (np.isfinite(liquidation[decision]) and np.isfinite(liquidation[fill])):
        return result

    entry = entries[fill]
    result.update(entry_px=side * entry, risk_px=entry - stop, status=2, fill_known=1)
    for minute in range(fill, end + 1):
        quote = liquidation[minute]
        if not np.isfinite(quote):
            return result
        if quote <= stop:
            release, reason = minute, 2
            break
        if minute == end:
            release, reason = end, 4
            break
        if adverse[minute] <= stop:
            release, reason = minute + 1, 3
            break

    mark = liquidation[release]
    if not np.isfinite(mark):
        return result
    normal = 10_000 * (mark - entry - 2 * POINT_FEE) / (side * entry)
    stressed_entry, stressed_exit = entry + STRESS_PAD, mark - STRESS_PAD
    stressed = 10_000 * (stressed_exit - stressed_entry - 2 * POINT_FEE) / (side * stressed_entry)
    return {**result, "exit_px": side * mark, "release_i": release, "status": 1, "reason": reason,
            "gross": 10_000 * (mark - entry) / (side * entry), "net": normal,
            "stress": stressed, "fill_known": 1}


def reproduce_days(tape, sessions):
    watches, outcomes, examples = [], [], {}
    for session in sessions.itertuples(index=False):
        day = day_quotes(tape, session)
        liquidation = {side: liquidation_coordinates(day, side) for side in (1, -1)}
        for block in range(60, len(day), 60):
            previous = day[block - 60:block]
            if np.isnan(previous).any():
                continue
            low, high = previous[:, 2].min(), previous[:, 1].max()
            if high <= low:
                continue
            seen = set()
            for offset in range(block, min(block + 60, len(day)), 5):
                completed = day[offset:offset + 5]
                clock = offset + 5
                if len(completed) != 5 or np.isnan(completed).any() or clock + 1 >= len(day) - 1:
                    break
                close = completed[-1, 3]
                side = 1 if close > high else -1 if close < low else 0
                if side == 0 or side in seen:
                    continue
                seen.add(side)
                stop = liquidation[side][1][offset:clock].min() - STOP_INCREMENT
                absolute = session.open_minute + clock
                pid = 2 * absolute + (side == -1)
                coordinates = {"pid": pid, "date_id": session.date_id, "year": session.year,
                               "decision": absolute, "side": side}
                watches.append({
                    **coordinates, "blow": low, "bhigh": high, "stop_break": stop, "k": offset // 5,
                    "bstart": block // 5,
                })
                settled = settlement(day, side, clock, stop, liquidation[side])
                outcomes.append({**coordinates, **settled})
                kind = (int(settled["status"]), int(settled["reason"]), side)
                if session.year >= 2018 and kind not in examples:
                    entry = int(settled["entry_i"])
                    release = int(settled["release_i"])
                    samples = {"decision_last": offset + 4, "latency": clock, "entry": entry, "release": release}
                    quotes = {name: {column: float(value) if np.isfinite(value) else None
                                     for column, value in zip(QUOTE_COLUMNS, day[index])}
                              for name, index in samples.items()}
                    examples[kind] = {
                        **coordinates, "session": session.session, "break_bar_close_bid": float(close),
                        "prior_low_bid": float(low), "prior_high_bid": float(high),
                        "settlement": {name: float(value) if np.isfinite(value) else None
                                       for name, value in settled.items()},
                        "absolute_source_minutes": {
                            name: int(session.open_minute + index) for name, index in samples.items()
                        },
                        "validated_quotes": quotes,
                    }
    return pd.DataFrame(watches), pd.DataFrame(outcomes), list(examples.values())


def verify_original(parents):
    tape, provenance = paired_minutes()
    sessions = data(
        ORIGINAL / "SESSIONS_USTech.parquet",
        ["session", "date_id", "year", "open_minute", "close_minute", "flatten_minute", "admitted"],
        [("year", ">=", 2017), ("admitted", "==", True)],
    ).sort_values("date_id")
    assert sessions.date_id.is_unique and sessions.session.between("2017-01-01", "2021-12-20").all()
    assert sessions.close_minute.sub(sessions.open_minute).eq(390).all()
    assert sessions.flatten_minute.eq(sessions.close_minute.sub(1)).all()
    watches, outcomes, examples = reproduce_days(tape, sessions)
    np.testing.assert_array_equal(watches.pid, parents.pid)
    pd.testing.assert_frame_equal(
        watches[WATCH_COLUMNS], parents[WATCH_COLUMNS].reset_index(drop=True), check_dtype=False,
        check_exact=True,
    )
    maximum_errors = {}
    for period, prefix, low, high in [("2017", "PRIOR", 2017, 2017), ("2018_2021", "FORWARD", 2018, 2021)]:
        name = f"{prefix}_USTech_5.parquet"
        seal = read_json(ORIGINAL / f"{prefix}_SEAL_USTech.json")
        provenance[name] = pin(ORIGINAL / name, seal["files"][name])
        original = data(
            ORIGINAL / name, OUTCOME_COLUMNS,
            [("year", ">=", low), ("year", "<=", high), ("route_id", "==", 0)],
        ).sort_values("pid").reset_index(drop=True)
        independent = outcomes.loc[outcomes.year.between(low, high), OUTCOME_COLUMNS].reset_index(drop=True)
        discrete = ["pid", "date_id", "year", "decision", "side", "status", "reason", "entry_i",
                    "release_i", "fill_known"]
        pd.testing.assert_frame_equal(original[discrete], independent[discrete], check_dtype=False, check_exact=True)
        continuous = [name for name in OUTCOME_COLUMNS if name not in discrete]
        np.testing.assert_allclose(original[continuous], independent[continuous], atol=1e-12, rtol=0,
                                   equal_nan=True)
        maximum_errors[period] = {
            "watches_and_original_route_rows": len(independent),
            "max_absolute_field_difference": float(np.nanmax(
                abs(original[continuous].to_numpy() - independent[continuous].to_numpy())
            )),
        }
    return sessions, outcomes, {"source": provenance, "mechanical_parity": maximum_errors, "examples": examples}
