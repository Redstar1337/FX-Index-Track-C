"""Run the shared Shopster signal rules on saved ES and NQ chart candles."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

from .sessions import LONDON_NEW_YORK
from .shopster import RULE_POLICIES, WatchState, attempts, market, watch_events


SYMBOLS = ("ES", "NQ")
FRAMES = (5, 15)
PRICE_STEP = 0.25  # Same chart increment as the saved session preview.


@dataclass(frozen=True, slots=True)
class _ChartBar:
    start: datetime
    end: datetime
    bid: market.OHLC  # The signal engine reads its price reference here.

    @property
    def known_at(self) -> datetime:
        return self.end


@dataclass(frozen=True, slots=True)
class _ChartTape:
    pair: str
    minutes: int
    slots: tuple[market.Slot, ...]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _contiguous_tapes(symbol: str, frame: int, bars: list[_ChartBar]) -> Iterator[_ChartTape]:
    slots: list[market.Slot] = []
    for bar in bars:
        if slots and slots[-1].bar.end != bar.start:
            if slots[-1].bar.end > bar.start:
                raise ValueError("saved chart contains unordered or overlapping bars")
            yield _ChartTape(symbol, frame, tuple(slots))
            slots.clear()
        slots.append(market.Slot(bar.start, bar))
    yield _ChartTape(symbol, frame, tuple(slots))


def preview(symbol: str, frame: int, archive: Path) -> dict:
    if symbol not in SYMBOLS or frame not in FRAMES:
        raise ValueError("select an ES or NQ chart on 5m or 15m")
    manifest = (archive / "manifest.json").read_bytes()
    meta, = (row for row in json.loads(manifest) if row["name"] == symbol and row["interval"] == f"{frame}m")
    source = archive / f"{symbol}-{frame}m.csv.gz"
    if source.name != meta["file"] or _digest(source) != meta["sha256"]:
        raise ValueError("saved chart differs from its source manifest")
    width = timedelta(minutes=frame)
    bars = []
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            start = datetime.fromisoformat(row["time"])
            if start != market.period_start(start, frame):
                raise ValueError("saved chart contains an off-grid candle")
            price = market.OHLC(*(float(row[k]) for k in ("open", "high", "low", "close")))
            bars.append(_ChartBar(start, start + width, price))
    if (not bars or len(bars) != meta["bars"]
            or bars[0].start != datetime.fromisoformat(meta["first_bar_utc"])
            or bars[-1].start != datetime.fromisoformat(meta["last_bar_utc"])
            or _digest(source) != meta["sha256"]):
        raise ValueError("saved chart coverage differs from its source manifest")

    counts = {name: Counter() for name, _ in RULE_POLICIES}
    watch_counts = Counter()
    for tape in _contiguous_tapes(symbol, frame, bars):
        states = [row for row in watch_events(tape, pip=PRICE_STEP, tick=PRICE_STEP, record_features=False)
                  if isinstance(row, WatchState)]
        watch_counts["states"] += len(states)
        watch_counts["eligible"] += sum(row.eligible for row in states)
        for name, policy in RULE_POLICIES:
            for row, conflict in attempts(states, policy):
                found = [window.name for window in LONDON_NEW_YORK if window.contains(row.decision)]
                session = "overlap" if len(found) == 2 else next(iter(found), "outside")
                counts[name]["signals"] += 1
                counts[name][session] += 1
                counts[name]["same_clock_conflict"] += int(conflict)
    return {
        "scope": "shared Shopster signal rules on saved continuous chart OHLC",
        "symbol": symbol, "frame": frame, "execution_minutes": None,
        "bars": len(bars), "first_bar": bars[0].start.isoformat(), "last_bar": bars[-1].start.isoformat(),
        "source_file": source.name, "source_sha256": meta["sha256"],
        "source_manifest_sha256": sha256(manifest).hexdigest(), "minimum_price_step": PRICE_STEP,
        "calendar": "saved chart; reset indicator state across missing intervals",
        "watch_states": dict(watch_counts), "signals": counts,
        "fills_status": "dated-contract one-minute execution source pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=SYMBOLS, required=True)
    parser.add_argument("--frame", type=int, choices=FRAMES, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(preview(args.symbol, args.frame, args.archive), indent=2))


if __name__ == "__main__":
    main()
