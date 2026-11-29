"""Verified minute tapes and scheduled-clock inventory for Track B."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .dynamic_sleeves import read_minutes
from .shopster_development import _binding


NY = ZoneInfo("America/New_York")
CHICAGO = ZoneInfo("America/Chicago")
START = "2013-01-01"
END = "2022-01-01"
LAUNCH = "2019-05-05T22:00:00Z"
FX = ("EURUSD", "GBPUSD")
PROXY = {"USA500": ("ES", "MES"), "USTech": ("NQ", "MNQ")}
NATIVE_SOURCES = {"NQ_SYNCSTER": "SOURCE_NQ", "NQ_SECOND": "CHECK_NQ", "MNQ": "CHECK_MNQ"}
FRAMES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30,
          "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720}


def minute(value):
    stamp = pd.Timestamp(value)
    return stamp.value // 60_000_000_000


def utc(values):
    return pd.to_datetime(values, unit="m", utc=True)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def lookup(clock, requested):
    index = np.searchsorted(clock, requested)
    if not len(clock):
        return np.full(np.shape(index), -1, dtype=np.int64)
    return np.where((index < len(clock)) & (clock[np.minimum(index, len(clock) - 1)] == requested),
                    index, -1)


def write_json(path, value, *, create=True):
    with path.open("x" if create else "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


@dataclass(slots=True)
class Tape:
    market: str
    domain: str
    clock: np.ndarray
    prices: dict
    receipt: dict
    event_ms: np.ndarray | None = None

    def before(self, end):
        stop = np.searchsorted(self.clock, end)
        return Tape(self.market, self.domain, self.clock[:stop],
                    {name: values[:stop] for name, values in self.prices.items()}, self.receipt,
                    None if self.event_ms is None else self.event_ms[:stop])


def paired(source, market, end=END):
    if minute(end) > minute(END):
        raise ValueError("Track B development ends before 2022")
    data = source / "data/derived/shopster"
    is_fx = market in FX
    symbol = market if is_fx else PROXY[market][0]
    directory = data / ("shopster-paired-m1-development-20261122" if is_fx else
                        "cfd-paired-m1-development-20261122")
    archive = directory / f"bars-{symbol}.parquet"
    receipt = directory / f"manifest-{symbol}.json"
    stat = archive.stat()
    if is_fx:
        binding = _binding(symbol, archive)
    else:
        manifest = json.loads(receipt.read_bytes())
        expected = manifest["archive"]
        if (manifest["symbol"] != symbol or manifest["scope"] != "development"
                or expected["file"] != archive.name or expected["size_bytes"] != stat.st_size
                or expected["sha256"] != digest(archive)):
            raise ValueError(f"CFD archive mismatch: {archive}")
        binding = {"archive_sha256": expected["sha256"], "source_receipt_sha256": digest(receipt),
                   "snapshot_sha256": manifest["snapshot_sha256"]}
    data = read_minutes(symbol, archive, utc(minute(end)).to_pydatetime())
    event_ms = None
    if is_fx:
        events = pq.read_table(archive, columns=["minute_ms", "open_ms"], use_threads=False,
                               filters=[("minute_ms", "<", minute(end) * 60_000)])
        locate = lookup(events["minute_ms"].to_numpy(), data.clock * 60_000)
        if np.any(locate < 0):
            raise ValueError("Opening event missing from paired FX minute record")
        event_ms = events["open_ms"].to_numpy()[locate]
        if np.any(event_ms // 60_000 != data.clock):
            raise ValueError("Opening event outside its paired FX minute")
    if stat.st_mtime_ns != archive.stat().st_mtime_ns or digest(receipt) != binding["source_receipt_sha256"]:
        raise ValueError(f"Source changed during read: {archive}")
    for role in ("bid", "ask"):
        o, h, l, c = [data.prices[f"{role}_{field}"] for field in ("open", "high", "low", "close")]
        if np.any((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)):
            raise ValueError(f"Invalid {role} OHLC: {archive}")
    return Tape(market, "paired_jforex_fx" if is_fx else f"jforex_cfd_modeled_{PROXY[market][1]}",
                data.clock, data.prices, {**binding, "archive": str(archive),
                                           "source_receipt": str(receipt), "cutoff_exclusive": str(end)}, event_ms)


def native_tape(root, name, end=END):
    binding = root / f"{NATIVE_SOURCES[name]}.json"
    receipt = json.loads(binding.read_bytes())
    archive = root / receipt["filename"]
    before = archive.stat()
    if before.st_size != receipt["bytes"] or digest(archive) != receipt["sha256"]:
        raise ValueError(f"Native archive or custody receipt mismatch: {archive}")
    cutoff = utc(minute(end))
    if cutoff > utc(minute(END)):
        raise ValueError("Native replay may not open a later period")
    first = utc(minute(LAUNCH) if name == "MNQ" else minute("2017-01-01"))
    if archive.suffix == ".parquet":
        values = pq.read_table(archive, columns=["symbol", "ts", "open", "high", "low", "close", "volume"],
                               use_threads=False, filters=[("ts", ">=", first), ("ts", "<", cutoff)]).to_pandas()
        if not values.pop("symbol").eq("NQ").all():
            raise ValueError("Unexpected native signal market")
        stamps = values.pop("ts")
        convention = "UTC minute started; prior independent clock match"
    else:
        lower, upper = (stamp.tz_convert(CHICAGO).strftime("%Y-%m-%d,%H:%M:%S").encode("ascii")
                        for stamp in (first, cutoff))
        with archive.open("rb") as source:
            selected = BytesIO(source.readline())
            selected.seek(0, 2)
            for line in source:
                if line[:19] > upper:
                    break
                if line[:19] > lower:
                    selected.write(line)
        selected.seek(0)
        values = pd.read_csv(selected).rename(columns=str.lower)
        local = pd.to_datetime(values.pop("date") + " " + values.pop("time"), format="%Y-%m-%d %H:%M:%S")
        stamps = local.dt.tz_localize(CHICAGO, ambiguous="raise", nonexistent="raise").dt.tz_convert("UTC")
        stamps -= pd.Timedelta(minutes=1)
        convention = "Chicago minute end mapped to UTC minute start; prior two-feed alignment"
    fields = ["open", "high", "low", "close"]
    x = values[fields].to_numpy()
    ticks = np.rint(x * 4)
    if (archive.stat().st_mtime_ns != before.st_mtime_ns or not len(x)
            or not stamps.dt.floor("min").eq(stamps).all() or not stamps.is_monotonic_increasing
            or stamps.duplicated().any() or stamps.min() < first or stamps.max() >= cutoff
            or not np.isfinite(x).all() or (x <= 0).any() or not np.isfinite(values.volume).all()
            or not values.volume.gt(0).all() or not np.allclose(x * 4, ticks, atol=1e-6, rtol=0.)
            or np.any(ticks[:, 1] < ticks[:, [0, 2, 3]].max(axis=1))
            or np.any(ticks[:, 2] > ticks[:, [0, 1, 3]].min(axis=1))):
        raise ValueError(f"Native clock, OHLC or price increment failed: {archive}")
    prices = {f"{side}_{field}": ticks[:, i] / 4. for i, field in enumerate(fields) for side in ("bid", "ask")}
    clock = stamps.to_numpy(dtype="datetime64[m]").astype(np.int64)
    domain = "native_mnq_trade_bars" if name == "MNQ" else f"native_{name.lower()}_signal"
    return Tape("USTech", domain, clock, prices, {"archive": str(archive), "archive_sha256": receipt["sha256"],
                "source_receipt": str(binding), "source_receipt_sha256": digest(binding), "convention": convention,
                "cutoff_exclusive": str(end), "series": name})


def local_minute(day, clock, zone):
    return int(datetime.combine(day, clock, zone).timestamp()) // 60


def session_grid(market, start=START, end=END, *, exceptions=None, basis=None):
    """Named closes. Unknown exceptional schedules keep explicit unsupported rows."""
    market_is_fx = market in FX
    basis = basis or ("fx_ny17" if market_is_fx else "cfd_cash_hours_reference")
    exceptions = {} if exceptions is None else exceptions
    first = utc(minute(start)).tz_convert(NY).date()
    last = utc(minute(end)).tz_convert(NY).date() + timedelta(days=1)
    rows = []
    for day in pd.date_range(first, last).date:
        if day.weekday() >= 5:
            continue
        previous = day - timedelta(days=1)
        market_override = exceptions.get(day.isoformat(), {})
        close_override = market_override.get("close")
        status = market_override.get("status", "ordinary")
        if basis == "fx_ny17":
            lo = local_minute(previous, time(17), NY)
            hi = local_minute(day, time.fromisoformat(close_override or "17:00"), NY)
        elif basis == "cfd_cash_hours_reference":
            lo = local_minute(day, time(9, 30), NY)
            hi = local_minute(day, time.fromisoformat(close_override or "16:00"), NY)
        elif basis == "cfd_vendor_nominal":
            lo = local_minute(previous, time(17), CHICAGO)
            hi = local_minute(day, time.fromisoformat(close_override or "15:15"), CHICAGO)
        elif basis == "cme_archive_envelope":
            lo = local_minute(previous, time(17), CHICAGO)
            hi = local_minute(day, time.fromisoformat(close_override or "16:00"), CHICAGO)
        else:
            raise ValueError(basis)
        if hi <= minute(start) or lo >= minute(end):
            continue
        rows.append((day.isoformat(), lo, hi, hi - 1, basis, status, market_override.get("evidence")))
    return pd.DataFrame(rows, columns=["session", "open_minute", "close_minute", "flatten_minute",
                                        "calendar_basis", "calendar_status", "calendar_evidence"])


def session_summary(tape, grid, *, adr_admitted):
    """Emit range support and past-only ADR without forward-filling any session."""
    result = grid.copy()
    clock = tape.clock
    bid_h = tape.prices["bid_high"]
    bid_l = tape.prices["bid_low"]
    left = np.searchsorted(clock, result.open_minute)
    right = np.searchsorted(clock, result.close_minute)
    result["expected_minutes"] = result.close_minute - result.open_minute
    result["observed_minutes"] = right - left
    if "pause_open" in result:
        result["expected_minutes"] -= result.pause_close - result.pause_open
    result["flatten_index"] = lookup(clock, result.flatten_minute)
    eligible = result.calendar_status.isin(["ordinary", "documented_early_close"]).to_numpy()
    if "roll_guard" in result:
        eligible &= ~result.roll_guard.to_numpy()
        eligible &= np.searchsorted(clock, result.pause_close) == np.searchsorted(clock, result.pause_open)
    full = (result.observed_minutes.eq(result.expected_minutes).to_numpy() & eligible)
    result["range_supported"] = full
    result["day_high"] = [float(bid_h[a:b].max()) if use else np.nan for a, b, use in zip(left, right, full)]
    result["day_low"] = [float(bid_l[a:b].min()) if use else np.nan for a, b, use in zip(left, right, full)]
    prior_range = result.day_high - result.day_low
    # A source-certified closure is not an instrument session. An uncertain or
    # incomplete ordinary session occupies its prior-day slot and withholds ADR.
    schedule = result.calendar_status.ne("documented_closed")
    adr = prior_range[schedule].shift().rolling(14, min_periods=14).mean().where(lambda x: x > 0.)
    result["adr14"] = adr.reindex(result.index) if adr_admitted else np.nan
    return result


@dataclass(slots=True)
class Bars:
    decision: np.ndarray
    first: np.ndarray
    last: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ask_close: np.ndarray


def complete_bars(tape, width):
    minute_clock = tape.clock
    first = np.flatnonzero(minute_clock % width == 0)
    first = first[first + width <= len(minute_clock)]
    first = first[minute_clock[first + width - 1] == minute_clock[first] + width - 1]
    last = first + width - 1
    prices = tape.prices
    if len(first):
        high = np.lib.stride_tricks.sliding_window_view(prices["bid_high"], width)[first].max(axis=1)
        low = np.lib.stride_tricks.sliding_window_view(prices["bid_low"], width)[first].min(axis=1)
    else:
        high = low = np.empty(0)
    return Bars(minute_clock[last] + 1, first, last, prices["bid_open"][first], high, low,
                prices["bid_close"][last], prices["ask_close"][last])


def session_at(grid, closes):
    opens = grid.open_minute.to_numpy()
    ends = grid.close_minute.to_numpy()
    index = np.searchsorted(opens, closes, side="left") - 1
    return np.where((index >= 0) & (closes <= ends[np.maximum(index, 0)]), index, -1)


def clock_map(tape, grid, width, starts=START):
    complete = complete_bars(tape, width).decision
    scheduled = []
    for row in grid.itertuples(index=False):
        if row.calendar_status in ("documented_closed", "pre_listing"):
            continue
        pause = getattr(row, "pause_open", -1)
        ranges = ((row.open_minute, row.close_minute),) if pause < 0 else (
            (row.open_minute, pause), (row.pause_close, row.close_minute))
        for lo, hi in ranges:
            scheduled.append(np.arange(((lo + width - 1) // width + 1) * width, hi + 1, width, dtype=np.int64))
    expected = np.concatenate(scheduled)
    all_closes = np.union1d(complete, expected)
    all_closes = all_closes[(all_closes >= minute(starts)) & (all_closes < minute(END))]
    support = lookup(complete, all_closes) >= 0
    scheduled = lookup(expected, all_closes) >= 0
    session = session_at(grid, all_closes)
    opening = lookup(tape.clock, all_closes + 1)
    return pd.DataFrame({"decision_minute": all_closes, "session_index": session,
                         "calendar_expected": scheduled, "decision_supported": support,
                         "exact_next_slot_observed": opening >= 0})


def inventory(source, out, markets):
    out.mkdir(parents=True, exist_ok=False)
    for market in markets:
        start = perf_counter()
        tape = paired(source, market)
        grids = [session_grid(market)]
        if market in PROXY:
            grids.append(session_grid(market, basis="cfd_vendor_nominal"))
        receipt = {"inputs": tape.receipt, "minutes": len(tape.clock), "domain": tape.domain,
                   "first_minute": str(utc(tape.clock[0])), "last_minute": str(utc(tape.clock[-1])),
                   "grids": {}, "price_units": "quote currency per unit" if market in FX else "index points"}
        for grid in grids:
            basis = grid.calendar_basis.iat[0]
            # This inventory measures the candidate scale's support. The CFD
            # nominal-hour test does not admit those hours as historical fact.
            sessions = session_summary(tape, grid, adr_admitted=market in FX)
            ledger = out / f"{market}-{basis}.parquet"
            sessions.to_parquet(ledger, index=False, compression="zstd")
            receipt["grids"][basis] = {
                "session_file": ledger.name,
                "range_supported": int(sessions.range_supported.sum()),
                "prior_adr14_days": int(sessions.adr14.notna().sum()),
                "flatten_slot_observed": int(sessions.flatten_index.ge(0).sum()),
                "annual": sessions.assign(year=sessions.session.str[:4]).groupby("year").agg(
                    sessions=("session", "size"), scheduled=("expected_minutes", "sum"),
                    observed=("observed_minutes", "sum"), complete=("range_supported", "sum"),
                    adr14=("adr14", "count")).to_dict("index"),
            }
        primary = session_summary(tape, grids[0], adr_admitted=market in FX)
        for frame in ("5m", "15m"):
            clocks = clock_map(tape, primary, FRAMES[frame])
            clocks.insert(0, "decision_utc", utc(clocks.decision_minute.to_numpy()))
            clocks.to_parquet(out / f"{market}-{frame}-CLOCKS.parquet", index=False, compression="zstd")
            receipt[frame] = clocks.assign(year=clocks.decision_utc.dt.year).groupby("year").agg(
                roster=("decision_minute", "size"), scheduled=("calendar_expected", "sum"),
                supported=("decision_supported", "sum"), exact_entries=("exact_next_slot_observed", "sum")
            ).to_dict("index")
        receipt["seconds"] = perf_counter() - start
        write_json(out / f"{market}-INVENTORY.json", receipt)
        print(market, len(tape.clock), receipt["grids"][grids[0].calendar_basis.iat[0]]["prior_adr14_days"],
              round(receipt["seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--markets", nargs="+", choices=(*FX, *PROXY), default=(*FX, *PROXY))
    args = parser.parse_args()
    inventory(args.source, args.out, args.markets)


if __name__ == "__main__":
    main()
