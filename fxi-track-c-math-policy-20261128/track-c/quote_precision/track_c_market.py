"""Source-bound market observations, features and side-specific teaching labels."""

from datetime import date, datetime, timedelta, timezone
from hashlib import file_digest, sha256
from io import BytesIO, StringIO
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZipFile
import csv
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
LANE = HERE.parent
REPO = Path("H:/FX-Index-Research")
PIN = "10e4cf1c032222a519db8f633043fbed235f8baf"
DATA = REPO / "data/derived/shopster/shopster-paired-m1-development-20261122"
ARCHIVE = DATA / "bars-EURUSD.parquet"
ARCHIVE_SHA = "705895bf87e9778a5bbc9690c2cd13d8febe7fb337b6f5658e4be1a1373ef7b0"
UTC = timezone.utc
LONDON = ZoneInfo("Europe/London")
MIN = 60_000
BEGIN = date(2013, 1, 1)
LAST = date(2021, 12, 22)
RESERVE = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
PHI = (1 + np.sqrt(5)) / 2
FIB = np.array([-1 / PHI, 1 / PHI**2, 1 / PHI, PHI])
PRICE = ["return_1", "return_3", "return_12", "rv_12", "spread", "hour_10", "hour_11", "hour_12"]
SWING = PRICE + ["swing_sign", "range_bps", "age_bars", "retracement", "retracement_change"]
ARMS = {"price": PRICE, "swing": SWING, "ordinary": SWING + [f"ordinary_{i}" for i in range(4)],
        "fibonacci": SWING + [f"fib_{i}" for i in range(4)]}
sys.path.insert(0, str(REPO))
from fx_index.shopster_development import _schedule
from fx_index.shopster import replay
from fx_index.shopster_entry_economics import _net_units
from fx_index.shopster_pilot_ticks import UNIT


def net_bps(entry, exit_price, side):
    return 1e4 * _net_units(side, entry, exit_price) / entry


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def frozen_write(name, data):
    """Replay accepts byte-identical output and preserves every existing receipt."""
    path = HERE / name
    data = data.encode("utf-8") if isinstance(data, str) else data
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing receipt differs: {path.name}")
        return
    with path.open("xb") as handle:
        handle.write(data)


def save_json(name, record):
    frozen_write(name, json.dumps(record, indent=2, allow_nan=False) + "\n")


def save_csv(name, frame):
    frozen_write(name, frame.to_csv(index=False, lineterminator="\n", float_format="%.17g"))


def iso(ms):
    return datetime.fromtimestamp(int(ms) / 1000, UTC).isoformat(timespec="milliseconds")


def day_start(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def check_registration():
    reg = json.loads((LANE / "REGISTRATION.json").read_bytes())
    assert all(digest(LANE / name) == expected for name, expected in reg["files"].items())
    assert subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() == PIN
    for name in ("fx_index/shopster_development.py", "fx_index/shopster_entry_economics.py", "fx_index/shopster_pilot_ticks.py",
                 "framework/fx-baselines/FX/rd/shopster/development.py",
                 "framework/fx-baselines/FX/rd/shopster/replay.py", "fx_index/futures_costs.py",
                 "framework/gcc-pm/source/FX/rd/shopster/development.py",
                 "framework/gcc-pm/source/FX/rd/shopster/replay.py"):
        blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"{PIN}:{name}"])
        assert blob.replace(b"\r\n", b"\n") == (REPO / name).read_bytes().replace(b"\r\n", b"\n")
    assert replay.FEE_RATE == 0.00005 and UNIT == 100_000
    manifest = json.loads((DATA / "manifest-EURUSD.json").read_bytes())
    assert digest(ARCHIVE) == manifest["archive"]["sha256"] == ARCHIVE_SHA
    assert ARCHIVE.stat().st_size == manifest["archive"]["size_bytes"]


def owner_sources():
    packet = LANE.parent
    receipt = json.loads((packet / "INPUTS.json").read_bytes())
    dispatch = json.loads((packet / "DISPATCH.json").read_bytes())
    assert digest(packet / "INPUTS.json") == dispatch["source_receipt_sha256"]
    assert digest(packet / "ROLE.md") == receipt["role_sha256"] == dispatch["role_sha256"]
    pdf, bundle = (Path(receipt[k]["file"]).read_bytes() for k in ("pdf", "zip"))
    assert sha256(pdf).hexdigest() == receipt["pdf"]["sha256"]
    assert sha256(bundle).hexdigest() == receipt["zip"]["sha256"]
    with ZipFile(BytesIO(bundle)) as source:
        assert source.read("RESEARCH_REPORT.pdf") == pdf
        index_bytes = source.read("EXPERIMENT_INDEX.csv")
        rows = list(csv.DictReader(StringIO(index_bytes.decode("utf-8-sig"))))
        assert {int(row["stage"]) for row in rows} == set(range(1, 19)) and len(rows) == 18
        for row in rows:
            raw = source.read(row["archive_path"])
            assert len(raw) == int(row["zip_bytes"]) and sha256(raw).hexdigest() == row["sha256"]
        notes = ["README_START_HERE.md", "RESEARCH_REPORT.md", "EXPERIMENT_INDEX.csv",
                 *(f"ORIGINAL_READMES/{i}_01_README.md" for i in (15, 16, 18))]
        members = {name: sha256(source.read(name)).hexdigest() for name in notes}
    return {"role_sha256": receipt["role_sha256"], "pdf": receipt["pdf"]["sha256"],
            "zip": receipt["zip"]["sha256"], "embedded_pdf_identical": True, "experiment_zips_verified": 18,
            "members_read": members, "source_receipt_sha256": digest(packet / "INPUTS.json"),
            "framework_main": PIN, "paired_parquet_sha256": ARCHIVE_SHA,
            "paired_manifest_sha256": digest(DATA / "manifest-EURUSD.json")}


def roster(last=LAST):
    stop = day_start(last + timedelta(days=1))
    schedule = _schedule(datetime.fromtimestamp(stop / 1000, UTC), np)
    rows = []
    for day in pd.date_range(BEGIN, last, freq="B"):
        for hour in (9, 10, 11, 12):
            local = datetime(day.year, day.month, day.day, hour, tzinfo=LONDON)
            t = int(local.timestamp() * 1000)
            edges = [t - 65 * MIN, t + 31 * MIN]
            if not np.array_equal(schedule[np.searchsorted(schedule, edges)], edges):
                raise ValueError("London opportunity outside the native FX calendar")
            rows.append((t, local.year, hour))
    return rows


class PairedMinutes:
    def __init__(self, last=LAST):
        end = day_start(last + timedelta(days=1))
        if end > day_start(LAST + timedelta(days=1)):
            raise ValueError("Outside the registered development window")
        parquet = pq.ParquetFile(ARCHIVE)
        k = parquet.schema.names.index("minute_ms")
        groups = []
        for i in range(parquet.num_row_groups):
            stat = parquet.metadata.row_group(i).column(k).statistics
            if stat is None or not stat.has_min_max:
                raise ValueError("Unavailable minute bounds")
            if stat.min >= end:
                break
            if stat.max >= RESERVE:
                raise ValueError("Physical source group includes reserved observations")
            groups.append(i)
        table = parquet.read_row_groups(groups, use_threads=False)
        if any(col.null_count for col in table.columns):
            raise ValueError("Nulls in the selected paired source")
        self.groups = groups
        self.max_decoded_ms = int(table["minute_ms"][-1].as_py())
        self.clock = table["minute_ms"].to_numpy()
        limit = int(np.searchsorted(self.clock, end))
        self.clock = self.clock[:limit]
        if np.any(self.clock % MIN) or np.any(np.diff(self.clock) <= 0):
            raise ValueError("Invalid source clock")
        self.x = {col: table[col].to_numpy()[:limit] for col in table.column_names if col != "minute_ms"}
        x = self.x
        self.valid = ~x["same_ms_price_conflict"].copy()
        self.valid &= (x["open_ms"] >= self.clock) & (x["open_ms"] < self.clock + MIN)
        for side in ("bid", "ask"):
            o, h, l, c = [x[f"{side}_{field}"] for field in ("open", "high", "low", "close")]
            self.valid &= (l > 0) & (l <= o) & (l <= c) & (o <= h) & (c <= h) & np.isfinite(h)
        self.valid &= (x["bid_open"] <= x["ask_open"]) & (x["bid_close"] <= x["ask_close"])

    def span(self, start, end):
        left, right = np.searchsorted(self.clock, [start, end])
        if right - left != (end - start) // MIN:
            return None, "missing_minute"
        if not np.all(self.valid[left:right]):
            return None, "conflict_or_invalid_quote"
        return slice(left, right), "supported"

    def opening(self, slot):
        window, _ = self.span(slot, slot + MIN)
        if window is None:
            return None
        i = window.start
        return {"slot": iso(slot), "actual": iso(self.x["open_ms"][i]),
                "bid": float(self.x["bid_open"][i]), "ask": float(self.x["ask_open"][i])}

    def features(self, t, hour):
        hist, reason = self.span(t - 65 * MIN, t)
        if hist is None:
            return reason, {}, {}
        x = self.x
        lows = x["bid_low"][hist].reshape(13, 5)[:12].min(axis=1)
        highs = x["bid_high"][hist].reshape(13, 5)[:12].max(axis=1)
        ilow = 11 - int(lows[::-1].argmin())
        ihigh = 11 - int(highs[::-1].argmax())
        if ilow == ihigh or highs[ihigh] <= lows[ilow]:
            return "ambiguous_swing", {}, {}
        sign = 1 if ilow < ihigh else -1
        low, high = float(lows[ilow]), float(highs[ihigh])
        a, b = (low, high) if sign == 1 else (high, low)
        close = x["bid_close"][hist][4::5]
        bid, ask = float(close[-1]), float(x["ask_close"][hist][-1])
        returns = 1e4 * np.diff(np.log(close))
        r = (b - bid) / (b - a)
        prev = (b - close[-2]) / (b - a)
        features = {f"return_{n}": 1e4 * np.log(bid / close[-1 - n]) for n in (1, 3, 12)}
        features.update(rv_12=np.sqrt(returns @ returns), spread=2e4 * (ask - bid) / (ask + bid),
                        swing_sign=sign, range_bps=1e4 * (high - low) / bid,
                        age_bars=12 - max(ilow, ihigh), retracement=r, retracement_change=r - prev)
        features.update({f"hour_{h}": int(hour == h) for h in (10, 11, 12)})
        for group, levels in (("fib", FIB), ("ordinary", FIB + 1 / 16)):
            features.update({f"{group}_{i}": abs(r - level) for i, level in enumerate(levels)})
        ends = [t - (12 - idx) * 5 * MIN for idx in sorted((ilow, ihigh))]
        anchors = {"A": a, "A_bar_end": iso(ends[0]), "B": b, "B_bar_end": iso(ends[1]),
                   "selection_window_closed": iso(t - 5 * MIN), "last_bid_close": bid, "last_ask_close": ask}
        return "supported", features, anchors


def targets(entry, exit_quote):
    out = {}
    for side, name in ((1, "long"), (-1, "short")):
        e = entry["ask" if side == 1 else "bid"]
        x = exit_quote["bid" if side == 1 else "ask"]
        out[f"{name}_net"] = float(net_bps(e, x, side))
        out[f"{name}_gross"] = 1e4 * side * (x / e - 1)
    def summed_ticks(quote):
        prices = [quote["bid"], quote["ask"]]
        ticks = [round(p * UNIT) for p in prices]
        if any(abs(p - k / UNIT) > 1e-11 for p, k in zip(prices, ticks, strict=True)):
            raise ValueError("EURUSD price is off the native quote grid")
        return sum(ticks)

    start_ticks = summed_ticks(entry)
    delta_ticks = summed_ticks(exit_quote) - start_ticks
    out.update(move=1e4 * delta_ticks / start_ticks, up=int(delta_ticks > 0))
    return out


def entry_labels(tape, t):
    entry, terminal = tape.opening(t + MIN), tape.opening(t + 31 * MIN)
    row = {"decision_ms": t, "entry_witness": entry is not None, "exit_witness": terminal is not None,
           "mature_ms": t + 32 * MIN}
    if entry and terminal:
        row.update(targets(entry, terminal))
    return row


def tracer(tape, t, hour):
    state, features, anchors = tape.features(t, hour)
    past, _ = tape.span(t + MIN, t + 15 * MIN)
    entry, early, terminal = [tape.opening(t + n * MIN) for n in (1, 16, 31)]
    if state != "supported" or past is None or not all((entry, early, terminal)):
        return None
    held = {}
    last_bar = slice(past.stop - 5, past.stop)
    for side, name in ((1, "long"), (-1, "short")):
        liq = "bid" if side == 1 else "ask"
        x = tape.x
        bought = entry["ask" if side == 1 else "bid"]
        favorable = x[f"{liq}_high"][past].max() if side == 1 else x[f"{liq}_low"][past].min()
        adverse = x[f"{liq}_low"][past].min() if side == 1 else x[f"{liq}_high"][past].max()
        close = float(x[f"{liq}_close"][past][-1])
        now = net_bps(bought, early[liq], side)
        later = net_bps(bought, terminal[liq], side)
        held[name] = {
            "entry_price": bought, "liquidation_side": liq, "known_close": close,
            "observed_mark_net_bps": net_bps(bought, close, side),
            "observed_best_gross_bps": float(1e4 * side * (favorable / bought - 1)),
            "observed_worst_gross_bps": float(1e4 * side * (adverse / bought - 1)),
            "held_age_seconds": (t + 15 * MIN - int(x["open_ms"][past.start])) / 1000,
            "last_completed_bar": {k: float(val) for k, val in {
                "open": x[f"{liq}_open"][last_bar][0], "high": x[f"{liq}_high"][last_bar].max(),
                "low": x[f"{liq}_low"][last_bar].min(), "close": close}.items()},
            "exit_now_net_bps": now, "hold_net_bps": later, "hold_minus_exit_net_bps": later - now,
        }
    return {"decision": iso(t), "london_hour": hour, "history_start": iso(t - 65 * MIN),
            "anchors": anchors, "features": features, "entry": entry, "held_at": iso(t + 15 * MIN),
            "early_exit_quote": early, "terminal_quote": terminal, "entry_labels": targets(entry, terminal),
            "held_sides": held, "decision_target_mature_by": iso(t + 32 * MIN)}


def first_trace():
    check_registration()
    save_json("SOURCE_VERIFICATION.json", owner_sources())
    tape = PairedMinutes(date(2013, 1, 10))
    for t, _, hour in roster(date(2013, 1, 10)):
        if t >= day_start(date(2013, 1, 2)) and hour == 10:
            trace = tracer(tape, t, hour)
            if trace:
                break
    else:
        raise ValueError("No witnessed training example in the first bounded read")
    save_json("TRACER.json", trace)
    a, f, e = trace["anchors"], trace["features"], trace["entry"]
    h, early, end = trace["held_sides"]["long"], trace["early_exit_quote"], trace["terminal_quote"]
    y = trace["entry_labels"]
    notes = [
        "# One historical EURUSD five-minute training example", "",
        f"At {trace['decision']} the completed Bid close was {a['last_bid_close']:.5f}. "
        f"The earlier extreme A was {a['A']:.5f} in the bar ending {a['A_bar_end']}. "
        f"The later extreme B was {a['B']:.5f} in the bar ending {a['B_bar_end']}. "
        f"Both anchors were fixed by {a['selection_window_closed']}. The signed retracement was "
        f"{f['retracement']:.5f}, with a one-bar change of {f['retracement_change']:+.5f}.", "",
        f"The first paired quote of the entry minute arrived at {e['actual']}, Bid {e['bid']:.5f}, "
        f"Ask {e['ask']:.5f}. A hypothetical long bought the Ask and a short sold the Bid. "
        f"The terminal quote arrived at {end['actual']}, Bid {end['bid']:.5f}, Ask {end['ask']:.5f}. "
        f"The midpoint moved {y['move']:+.3f} bps. The entry training targets were "
        f"{y['long_net']:+.3f} net bps long, {y['short_net']:+.3f} short and zero for flat.", "",
        f"On the same long at {trace['held_at']}, the position was {h['held_age_seconds']:.3f} seconds old. "
        f"The last known Bid was {h['known_close']:.5f}, giving a liquidation mark of "
        f"{h['observed_mark_net_bps']:+.3f} net bps. Best and worst observed sided excursions were "
        f"{h['observed_best_gross_bps']:+.3f} and {h['observed_worst_gross_bps']:+.3f} gross bps. "
        f"The exit-now order could sell at {early['bid']:.5f} at {early['actual']}. "
        f"That returned {h['exit_now_net_bps']:+.3f} net bps versus {h['hold_net_bps']:+.3f} "
        f"at the common terminal mark. The hold-minus-exit training target was "
        f"{h['hold_minus_exit_net_bps']:+.3f} bps. It matured by {trace['decision_target_mature_by']}.", "",
        "This example generates historical training labels for all actions. The forward comparison uses "
        "earlier-fitted forecasts to choose an action. Both sided paths, last-bar OHLC and exact "
        "timestamps are in [the machine-readable tracer](TRACER.json).", ""]
    frozen_write("TRACER.md", "\n".join(notes))
    print(trace["decision"], "long", y["long_net"], "hold advantage", h["hold_minus_exit_net_bps"])


if __name__ == "__main__":
    first_trace()
