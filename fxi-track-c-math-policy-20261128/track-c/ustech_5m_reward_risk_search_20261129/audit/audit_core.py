"""Independent USTech reference mechanics. Synthetic mode reads no market data."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import Struct


BASE_PAD = 0.375
POINT_VALUE = 2.0
ROUND_TRIP_FEES = 1.22
CACHE_ROOT = Path("H:/FX-Index-Research/data/raw/jforex-cache/USATECHIDXUSD")
SNAPSHOT_SHA = "b0afd14e261b00f6abe160f4c4a5d579d04356049c7bec6d2477cd40b2f51144"
M1_RECORD = Struct(">5if")


@dataclass(frozen=True)
class Candle:
    open: float
    high: float
    low: float
    close: float

    def valid(self):
        return (
            all(isfinite(x) for x in (self.open, self.high, self.low, self.close))
            and 0 < self.low <= min(self.open, self.close)
            and self.high >= max(self.open, self.close)
        )


@dataclass(frozen=True)
class SignedMinute:
    opening: float
    entry: float
    low_possible: float
    low_guaranteed: float
    high_guaranteed: float
    high_possible: float


def executable_minute(bid, ask, side, pad=BASE_PAD):
    """Return quotes in coordinates where larger always favors the position."""
    if side not in (-1, 1):
        raise ValueError("require side +1 or -1")
    if not (bid.valid() and ask.valid() and bid.open < ask.open and bid.close <= ask.close):
        return None
    mid_open = (bid.open + ask.open) / 2
    mid_close = (bid.close + ask.close) / 2
    corner_a = (bid.high + ask.low) / 2
    corner_b = (bid.low + ask.high) / 2
    mid_low = (bid.low + ask.low) / 2
    mid_high = (bid.high + ask.high) / 2
    low_guaranteed = min(mid_open, mid_close, corner_a, corner_b, ask.low)
    high_guaranteed = max(mid_open, mid_close, corner_a, corner_b, bid.high)
    opening = side * mid_open - pad
    entry = side * mid_open + pad
    if side == 1:
        return SignedMinute(opening, entry, mid_low - pad, low_guaranteed - pad,
                            high_guaranteed - pad, mid_high - pad)
    return SignedMinute(opening, entry, -mid_high - pad, -high_guaranteed - pad,
                        -low_guaranteed - pad, -mid_low - pad)


def raw_side(raw):
    """Decode one hash-matched daily source side without using the study reader."""
    if len(raw) != 1440 * M1_RECORD.size:
        raise ValueError("unexpected daily cache size")
    minutes = []
    for index, (seconds, opening, close, low, high, volume) in enumerate(M1_RECORD.iter_unpack(raw)):
        if seconds != index * 60 or not isfinite(volume) or volume < 0:
            raise ValueError("invalid source clock or volume")
        candle = Candle(opening / 1000, high / 1000, low / 1000, close / 1000)
        if volume > 0 and not candle.valid():
            raise ValueError("invalid active source candle")
        minutes.append(candle if volume else None)
    return minutes


class OriginalDayCache:
    """Open only explicitly released UTC dates from the original minute snapshot."""

    def __init__(self, allowed_years, source=CACHE_ROOT):
        self.source = source
        self.allowed_years = frozenset(allowed_years)
        if not self.allowed_years or not self.allowed_years <= {2018, 2019, 2020, 2021}:
            raise ValueError("price replay is restricted to the released development years")
        raw = (source / "SNAPSHOT.json").read_bytes()
        if sha256(raw).hexdigest() != SNAPSHOT_SHA:
            raise ValueError("unexpected source snapshot hash")
        snapshot = json.loads(raw)
        if snapshot["symbol"] != "USATECHIDXUSD" or snapshot["type"] != "index CFD":
            raise ValueError("unexpected source snapshot symbol")
        self.files = {record["path"]: record for record in snapshot["files"]}
        if len(self.files) != len(snapshot["files"]):
            raise ValueError("duplicate snapshot key")
        self.opened = {}

    def day(self, session):
        key = date.fromisoformat(session)
        if key.year not in self.allowed_years or session > "2021-12-20":
            raise ValueError("refusing to read a day outside the release")
        directory = f"{key.year}/{key.month - 1:02d}/{key.day:02d}"
        sides = []
        for side in ("BID", "ASK"):
            relative = f"{directory}/{side}_candles_min_1.bi5"
            if relative not in self.files:
                sides.append([None] * 1440)
                continue
            expected = self.files[relative]
            raw = (self.source / relative).read_bytes()
            digest = sha256(raw).hexdigest()
            if len(raw) != expected["bytes"] or digest != expected["sha256"]:
                raise ValueError(f"raw minute cache bytes changed for {relative}")
            sides.append(raw_side(raw))
            self.opened[relative] = digest
        first_utc = int(datetime(key.year, key.month, key.day, tzinfo=timezone.utc).timestamp()) // 60
        return first_utc, tuple(zip(*sides, strict=True))


def usd(entry, exit_quote):
    return POINT_VALUE * (exit_quote - entry) - ROUND_TRIP_FEES


def brier_bounds(model, control, event_low, event_high):
    """Conservative paired Brier gains with an uncertain binary event."""
    if not (0 <= model <= 1 and 0 <= control <= 1 and 0 <= event_low <= event_high <= 1):
        raise ValueError("invalid probability or event bounds")
    scores = [(control - y)**2 - (model - y)**2 for y in range(event_low, event_high + 1)]
    return min(scores), max(scores)


def first_target_range(minutes, entry_i, last_i, stop, target):
    """Whether a target can or must precede a stop on the modeled quote path.

    The opening is checked before excursions. If neither threshold is
    guaranteed intra-minute, the path may reach the next opening.
    """
    if not (entry_i <= last_i and stop < target):
        raise ValueError("invalid first-event configuration")
    target_before_stop = set()
    for i in range(entry_i, last_i + 1):
        minute = minutes.get(i)
        if minute is None:
            target_before_stop.update((False, True))
            break
        if minute.opening <= stop:
            target_before_stop.add(False)
            break
        if minute.opening >= target:
            target_before_stop.add(True)
            break
        if i == last_i:
            target_before_stop.add(False)
            break
        if minute.low_possible <= stop:
            target_before_stop.add(False)
        if minute.high_possible >= target:
            target_before_stop.add(True)
        if minute.low_guaranteed <= stop or minute.high_guaranteed >= target:
            break
    return int(min(target_before_stop)), int(max(target_before_stop))


def next_open_bracket(minutes, entry_i, last_i, stop, target):
    """Reference execution for possible intraminute touch then next opening."""
    if not (entry_i <= last_i and stop < target):
        raise ValueError("invalid bracket configuration")
    for i in range(entry_i, last_i + 1):
        minute = minutes.get(i)
        if minute is None:
            return "missing", i, None
        if minute.opening <= stop:
            return "stop_open", i, minute.opening
        if minute.opening >= target:
            return "target_open", i, minute.opening
        if i == last_i:
            return "expiry", i, minute.opening
        stop_touch = minute.low_possible <= stop
        target_touch = minute.high_possible >= target
        if stop_touch or target_touch:
            following = minutes.get(i + 1)
            if following is None:
                return "missing", i + 1, None
            reason = "dual_touch" if stop_touch and target_touch else "stop_touch" if stop_touch else "target_touch"
            return reason, i + 1, following.opening
    raise AssertionError("unreachable path termination")


def fixtures():
    def line(op, lo=None, hi=None, low_known=None, high_known=None):
        return SignedMinute(op, op + 0.75, op if lo is None else lo,
                            op if low_known is None else low_known,
                            op if high_known is None else high_known, op if hi is None else hi)

    flat = line(100.0)
    exit_only_touch = line(100.5, 97.0, 106.0, 97.0, 106.0)
    cases = [
        ("exact_exit_open_before_excursions", {0: flat, 1: exit_only_touch}, 1,
         ("expiry", 1, 100.5), (0, 0)),
        ("stop_gap_precedes_any_interior_target", {0: flat, 1: line(97.0, 96, 109, 96, 109)}, 2,
         ("stop_open", 1, 97.0), (0, 0)),
        ("target_gap_precedes_any_interior_stop", {0: flat, 1: line(104.0, 90, 110, 90, 110)}, 2,
         ("target_open", 1, 104.0), (1, 1)),
        ("witnessed_stop_equality", {0: line(100.0, 98, 100, 98), 1: line(97.5)}, 1,
         ("stop_touch", 1, 97.5), (0, 0)),
        ("witnessed_target_equality", {0: line(100.0, 100, 103, high_known=103), 1: line(101.5)}, 1,
         ("target_touch", 1, 101.5), (1, 1)),
        ("same_minute_competing_touches", {0: line(100.0, 98, 103, 98, 103), 1: line(101.5)}, 1,
         ("dual_touch", 1, 101.5), (0, 1)),
        ("possible_target_then_witnessed_stop", {0: line(100.0, 99, 103), 1: line(97.5)}, 1,
         ("target_touch", 1, 97.5), (0, 1)),
        ("possible_stop_then_witnessed_target", {0: line(100.0, 98, 102), 1: line(103)}, 1,
         ("stop_touch", 1, 103), (0, 1)),
        ("missing_next_open_after_known_target", {0: line(100.0, 99, 103, high_known=103)}, 1,
         ("missing", 1, None), (1, 1)),
        ("missing_interior_minute_before_later_open", {0: flat, 2: line(106)}, 2,
         ("missing", 1, None), (0, 1)),
        ("missing_entry_open", {1: line(106)}, 1,
         ("missing", 0, None), (0, 1)),
        ("target_exact_expiry_open", {0: flat, 1: line(103.0, 90, 105, 90, 105)}, 1,
         ("target_open", 1, 103.0), (1, 1)),
        ("expiry_immediately_after_entry_open", {0: exit_only_touch}, 0,
         ("expiry", 0, 100.5), (0, 0)),
    ]
    for name, moments, end, booked, interval in cases:
        assert next_open_bracket(moments, 0, end, 98., 103.) == booked, name
        assert first_target_range(moments, 0, end, 98., 103.) == interval, name
    bid = Candle(100.0, 102.0, 98.0, 100.0)
    ask = Candle(100.5, 102.5, 98.5, 100.5)
    long = executable_minute(bid, ask, +1)
    short = executable_minute(bid, ask, -1)
    assert long == SignedMinute(99.875, 100.625, 97.875, 98.125, 101.625, 101.875)
    assert short == SignedMinute(-100.625, -99.875, -102.625, -102.375, -98.875, -98.625)
    assert executable_minute(bid, bid, +1) is None
    assert abs(usd(long.entry, long.opening) + 2.72) < 1e-14
    raw = b"".join(M1_RECORD.pack(i * 60, 100005, 100006, 99999, 100010, 1.0 if i == 243 else 0.0)
                   for i in range(1440))
    decoded = raw_side(raw)
    assert decoded[243] == Candle(100.005, 100.01, 99.999, 100.006)
    assert sum(x is not None for x in decoded) == 1
    assert all(abs(a - b) < 1e-14 for a, b in zip(brier_bounds(.75, .5, 0, 1), (-.3125, .1875)))
    assert brier_bounds(.75, .5, 1, 1) == (.1875, .1875)
    return [fixture[0] for fixture in cases] + ["synthetic_raw_bid_ask_bar", "economic_round_trip", "uncertain_brier"]


if __name__ == "__main__":
    print(json.dumps({"fixtures": fixtures(), "real_outcome_files_opened": 0}, indent=2))
