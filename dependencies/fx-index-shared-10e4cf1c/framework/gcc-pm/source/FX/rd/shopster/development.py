"""Two-pair development diagnostic for context exits and optional swing protection."""

import argparse
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from hashlib import file_digest
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .market import CONTEXT_FRAME, Bar, OHLC, Slot, Tape, derive
from .modeling import fixed_fold
from .replay import FEE_RATE, ContextExit, Decisions, Held, Trade, exit_target, replay
from .setups import HELD, HTF, LTF, State, states
from .study import Frame, compare_swing_stop, entry_input

PAIRS = ("EURUSD", "GBPUSD")
FRAMES = (1, 3, 5, 15, 30)
BEGIN = datetime(2013, 1, 1, tzinfo=timezone.utc)
TRAIN_START = datetime(2013, 2, 1, tzinfo=timezone.utc)
VALIDATION_START = datetime(2022, 1, 1, tzinfo=timezone.utc)
DEVELOPMENT_END = datetime(2023, 1, 1, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
MINUTE_MS = 60_000
FEATURES = (*LTF, *HELD, *HTF, "unrealized_net_bps")
PRICE_COLUMNS = tuple(f"{side}_{part}" for side in ("bid", "ask") for part in ("open", "high", "low", "close"))
CLOCK_COLUMNS = ("minute_ms", "open_ms", "bid_low_ms", "bid_high_ms")
BAR_COLUMNS = (*CLOCK_COLUMNS, *PRICE_COLUMNS, "same_ms_price_conflict")
MODEL_PARAMETERS = dict(
    max_iter=80, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=128,
    l2_regularization=5.0, early_stopping=False, random_state=42,
)
MAX_FIT_ROWS_PER_CELL = 80_000


def _ms(stamp: datetime) -> int:
    return round(stamp.timestamp() * 1000)


def _clock(ms: int) -> datetime:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc)


def _sha(path: Path) -> str:
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def _write_json(path: Path, record: dict) -> None:
    with path.open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")


def _archive_binding(pair: str, archive: Path) -> dict:
    receipt = archive.with_name(f"manifest-{pair}.json")
    manifest = json.loads(receipt.read_text(encoding="utf-8"))
    binding = manifest["archive"]
    if (
        manifest["pair"] != pair or manifest["scope"] != "development"
        or manifest["source"]["utc_cutoff_exclusive"] != DEVELOPMENT_END.isoformat()
        or archive.name != binding["file"] or archive.stat().st_size != binding["size_bytes"]
        or _sha(archive) != binding["sha256"]
    ):
        raise ValueError(f"{pair} archive differs from its development receipt")
    return dict(archive_sha256=binding["sha256"], source_receipt_sha256=_sha(receipt),
                source_prefix_sha256=manifest["source"]["prefix_sha256"])


def _sessions() -> Iterator[tuple[datetime, datetime]]:
    """Diagnostic NY 17:00 weekday clock, with no historical holiday overlay."""
    ny = ZoneInfo("America/New_York")
    sunday = date(2012, 12, 30)
    while sunday <= DEVELOPMENT_END.date():
        for day in range(5):
            local = sunday + timedelta(days=day)
            start = datetime(local.year, local.month, local.day, 17, tzinfo=ny)
            close = start + timedelta(days=1)
            yield start.astimezone(timezone.utc), close.astimezone(timezone.utc)
        sunday += timedelta(days=7)


def _schedule(end: datetime) -> np.ndarray:
    return np.concatenate([
        np.arange(_ms(max(BEGIN, start)), _ms(min(end, close)), MINUTE_MS, dtype=np.int64)
        for start, close in _sessions() if close > BEGIN and start < end
    ])


def _training_cutoff() -> datetime:
    closes = tuple(end for _, end in _sessions())
    fold = fixed_fold(
        training_start=TRAIN_START, validation_start=VALIDATION_START,
        forward_start=DEVELOPMENT_END, forward_end=DEVELOPMENT_END + timedelta(days=365),
        session_closes=closes,
    )
    return fold.calibration_fit_cutoff


def _segments(pair: str, archive: Path, start: datetime, end: datetime,
              coverage: dict) -> Iterator[Tape]:
    """Reset at unobservable scheduled minutes, retaining pre-window warmup."""
    clock = _schedule(end)
    bars = pq.read_table(
        archive, columns=list(BAR_COLUMNS), use_threads=False,
        filters=[("minute_ms", ">=", _ms(BEGIN)), ("minute_ms", "<", _ms(end))],
    ).combine_chunks()
    data = {name: bars[name].to_numpy() for name in BAR_COLUMNS}
    del bars
    minutes = data["minute_ms"]
    if len(minutes) == 0 or np.any(minutes % MINUTE_MS) or np.any(minutes[1:] <= minutes[:-1]):
        raise ValueError("archive has no usable ordered UTC minute axis")
    rows = minutes.searchsorted(clock)
    np.minimum(rows, len(minutes) - 1, out=rows)
    observed = minutes[rows] == clock
    conflict = observed & data["same_ms_price_conflict"][rows]
    usable = observed & ~conflict
    scope = clock >= _ms(start)
    observed_in_scope = int(np.count_nonzero(scope & observed))
    coverage.update(
        scheduled_minutes=int(np.count_nonzero(scope)),
        observed_scheduled_minutes=observed_in_scope,
        off_schedule_minutes=len(minutes) - int(minutes.searchsorted(_ms(start))) - observed_in_scope,
        conflicting_minutes=int(np.count_nonzero(scope & conflict)),
        missing_minutes=int(np.count_nonzero(scope & ~observed)),
        longest_usable_span_minutes=0,
    )
    indices = np.flatnonzero(usable)
    print(pair, "minute coverage", coverage, flush=True)
    for segment in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if len(segment) == 0 or clock[segment[-1]] < _ms(start):
            continue
        first, last = segment[0], segment[-1]
        coverage["longest_usable_span_minutes"] = max(coverage["longest_usable_span_minutes"], len(segment))
        # The shortest indicator warm-up is 21 bars, and no candidate can precede it.
        if len(segment) < 21:
            continue
        slots = []
        for index in rows[first:last + 1]:
            stamp, opening, low, high = (_clock(data[name][index]) for name in CLOCK_COLUMNS)
            prices = [float(data[name][index]) for name in PRICE_COLUMNS]
            close = stamp + MINUTE
            bar = Bar(
                stamp, close, close, OHLC(*prices[:4]), OHLC(*prices[4:]),
                bid_low_from=low, bid_high_from=high, open_event_at=opening,
            )
            slots.append(Slot(stamp, bar))
        if last + 1 < len(clock):
            # Preserve the first missing slot so orders cannot jump over the break.
            slots.append(Slot(_clock(clock[last + 1]), None))
        yield Tape(pair, 1, slots[0].start, slots[-1].start + MINUTE, tuple(slots))


def _frames(tape: Tape) -> Iterator[Frame]:
    panels = {minute: derive(tape, minute) for minute in (*FRAMES, 60)}
    for minute in FRAMES:
        rows = states(panels[minute], panels[CONTEXT_FRAME[minute]], pip=0.0001, tick=0.00001)
        yield Frame(tape, Decisions(tape.pair, minute, tuple(rows)))


def _entries(frame: Frame, start: datetime, end: datetime) -> Iterator[tuple[State, datetime]]:
    seen = set()
    for state in frame.decisions.rows:
        if not state.eligible or state.episode in seen:
            continue
        seen.add(state.episode)
        if not start <= state.decision < end:
            continue
        context = entry_input(state)
        if start <= context.anchor_at <= state.decision:
            yield state, context.anchor_at


def _mark_net_bps(opening: float, closing: float, side: int) -> float:
    return 10_000 * (side * (closing / opening - 1) - FEE_RATE * (1 + closing / opening))


def _features(held: Held) -> tuple:
    state = held.state
    close = state.point.bar.bid.close if state.side == 1 else state.point.bar.ask.close
    unrealized = _mark_net_bps(held.filled.price, close, state.side)
    higher = state.htf if state.htf is not None else (None,) * len(HTF)
    return (*held.features, *higher, unrealized)


def _next_open(tape: Tape, when: datetime, side: int) -> tuple[float, datetime] | None:
    index = tape.next_index(when)
    if index == len(tape.slots):
        return None
    bar = tape.slots[index].bar
    if bar is None or not bar.open_fill:
        return None
    return (bar.bid.open if side == 1 else bar.ask.open), bar.known_at


def _probes(frame: Frame, entry: State, limit: int) -> Iterator[tuple[Held, Held, float, datetime]]:
    calls = 0

    def close_probe(_: Held) -> float:
        nonlocal calls
        calls += 1
        return float(calls == limit + 1)

    tape = frame.execution
    walk = replay(
        tape, frame.decisions, entry, collect_held=True,
        context_exit=ContextExit(close_probe, swing_stop=False, modeled_m1=True),
    )
    for now, later in zip(walk.held, walk.held[1:]):
        first = _next_open(tape, now.state.decision, entry.side)
        second = _next_open(tape, later.state.decision, entry.side)
        if first is None or second is None or first[1] >= second[1]:
            continue
        value = 10_000 * (entry.side - FEE_RATE) * (second[0] - first[0]) / walk.entry.price
        yield now, later, value, second[1]


LABEL_SCHEMA = pa.schema([
    ("frame", pa.int16()), ("anchor_ms", pa.int64()), ("entry_decision_ms", pa.int64()),
    ("decision_ms", pa.int64()), ("next_decision_ms", pa.int64()), ("maturity_ms", pa.int64()),
    ("weight", pa.float32()), ("target_bps", pa.float32()),
    ("features", pa.list_(pa.float32(), len(FEATURES))),
])


def _write_labels(writer: pq.ParquetWriter, buffer: list) -> None:
    columns = tuple(zip(*buffer, strict=True))
    features = np.asarray(columns[-1], dtype=np.float32)
    fields = list(LABEL_SCHEMA)[:-1]
    values = [pa.array(col, type=field.type) for col, field in zip(columns[:-1], fields, strict=True)]
    values.append(pa.FixedSizeListArray.from_arrays(pa.array(features.ravel()), len(FEATURES)))
    writer.write_table(pa.Table.from_arrays(values, schema=LABEL_SCHEMA))
    buffer.clear()


def extract(pair: str, archive: Path, out: Path) -> None:
    dest = out / f"labels-{pair}.parquet"
    receipt = out / f"training-{pair}.json"
    temp = dest.with_suffix(".partial")
    if any(path.exists() for path in (dest, receipt, temp)):
        raise FileExistsError(f"existing training output for {pair}")
    cutoff = _training_cutoff()
    rng = np.random.default_rng(11022 + PAIRS.index(pair))
    buffer = []
    cohorts = {m: Counter() for m in FRAMES}
    coverage = {}
    segments = 0
    source = _archive_binding(pair, archive)
    with pq.ParquetWriter(temp, LABEL_SCHEMA, compression="zstd") as writer:
        for tape in _segments(pair, archive, TRAIN_START, cutoff, coverage):
            segments += 1
            for frame in _frames(tape):
                minute = frame.decisions.frame
                counts = cohorts[minute]
                for entry, anchor in _entries(frame, TRAIN_START, cutoff):
                    counts["opportunities"] += 1
                    # Exogenous exploration of short and long holds; used only to collect labels.
                    limit = int(rng.geometric(1 / (64 if rng.random() < 0.15 else 8)))
                    samples = list(_probes(frame, entry, limit))
                    if not samples:
                        continue
                    counts["labeled_episodes"] += 1
                    counts["labels"] += len(samples)
                    counts["labels_elapsed_over_64"] += sum(held.features[len(LTF)] > 64
                                                             for held, _, _, _ in samples)
                    weight = 1 / len(samples)
                    for held, later, value, maturity in samples:
                        assert held.state.decision < later.state.decision < maturity <= cutoff
                        buffer.append((
                            minute, _ms(anchor), _ms(entry.decision), _ms(held.state.decision),
                            _ms(later.state.decision), _ms(maturity), weight, value, _features(held),
                        ))
                    if len(buffer) >= 8192:
                        _write_labels(writer, buffer)
            if segments % 100 == 0:
                print(pair, "train", tape.end.date(), segments, sum(c["labels"] for c in cohorts.values()), flush=True)
        if buffer:
            _write_labels(writer, buffer)
    temp.rename(dest)
    _write_json(receipt, dict(
        pair=pair, archive=str(archive), **source, labels_sha256=_sha(dest),
        training_start=TRAIN_START.isoformat(), maturity_cutoff=cutoff.isoformat(),
        coverage=coverage, cohorts={m: dict(c) for m, c in cohorts.items()}, segments=segments,
        features=FEATURES,
    ))
    print(pair, "labels complete", {m: c["labels"] for m, c in cohorts.items()}, flush=True)


def _fitting_groups(path: Path, rng: np.random.Generator) -> Iterator[tuple]:
    """Uniformly sample rows within each pair/frame, retaining episode weights."""
    parquet = pq.ParquetFile(path)
    frames = parquet.read(columns=["frame"], use_threads=False)["frame"].to_numpy()
    keep = np.zeros(len(frames), dtype=bool)
    for minute in FRAMES:
        indices = np.flatnonzero(frames == minute)
        if len(indices) > MAX_FIT_ROWS_PER_CELL:
            indices = rng.choice(indices, size=MAX_FIT_ROWS_PER_CELL, replace=False)
        if len(indices) < 2 * MODEL_PARAMETERS["min_samples_leaf"]:
            raise ValueError(f"insufficient training data in {path.name}/{minute}m")
        keep[indices] = True
    sample = np.empty((np.count_nonzero(keep), len(FEATURES) + 2), dtype=np.float32)
    offset = cursor = 0
    clock_columns = LABEL_SCHEMA.names[1:6]
    columns = [*clock_columns, "weight", "target_bps", "features"]
    cutoff, earliest = _ms(_training_cutoff()), _ms(TRAIN_START)
    for batch in parquet.iter_batches(batch_size=32_768, columns=columns, use_threads=False):
        anchor, entry, now, later, maturity = (batch[name].to_numpy() for name in clock_columns)
        if np.any((anchor < earliest) | (anchor > entry) | (entry >= now)
                  | (now >= later) | (later >= maturity) | (maturity > cutoff)):
            raise ValueError(f"training clock boundary failed for {path.name}")
        take = keep[offset:offset + len(batch)]
        offset += len(batch)
        limit = cursor + int(np.count_nonzero(take))
        features = batch["features"].flatten().to_numpy().reshape(len(batch), len(FEATURES))
        sample[cursor:limit, :-2] = features[take]
        sample[cursor:limit, -2] = batch["target_bps"].to_numpy()[take]
        sample[cursor:limit, -1] = batch["weight"].to_numpy()[take]
        cursor = limit
    if offset != len(frames) or cursor != len(sample):
        raise ValueError("training sample readback count mismatch")
    sampled_frames = frames[keep]
    for minute in FRAMES:
        group = sample[sampled_frames == minute]
        x, y, weights = group[:, :-2], group[:, -2], group[:, -1]
        yield minute, x, y, weights / weights.sum()


def _fit(out: Path) -> None:
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    manifests = []
    groups = []
    sample_counts = {}
    context_counts = {}
    rng = np.random.default_rng(9522)
    higher = FEATURES.index("higher_macd_tr20")
    ema729 = FEATURES.index("higher_close_from_ema729_tr20")
    for pair in PAIRS:
        record = json.loads((out / f"training-{pair}.json").read_text(encoding="utf-8"))
        path = out / f"labels-{pair}.parquet"
        if record["labels_sha256"] != _sha(path) or tuple(record["features"]) != FEATURES:
            raise ValueError(f"{pair} training sample binding mismatch")
        manifests.append(record)
        for group in _fitting_groups(path, rng):
            minute, x, target, _ = group
            cell = f"{pair}/{minute}m"
            sample_counts[cell] = len(target)
            context_counts[cell] = dict(
                higher_macd=int(np.count_nonzero(np.isfinite(x[:, higher]))),
                higher_ema729=int(np.count_nonzero(np.isfinite(x[:, ema729]))),
            )
            groups.append(group)
        print("loaded", pair, {cell: n for cell, n in sample_counts.items() if cell.startswith(pair)}, flush=True)
    models = {}
    for frame in (0, *FRAMES):
        selected = [row for row in groups if frame == 0 or row[0] == frame]
        x = np.concatenate([row[1] for row in selected])
        y = np.concatenate([row[2] for row in selected])
        w = np.concatenate([row[3] for row in selected])
        model = HistGradientBoostingRegressor(**MODEL_PARAMETERS)
        models[frame] = model.fit(x, y, sample_weight=w * (len(w) / w.sum()))
        print("fit", frame or "pooled", len(y), flush=True)
    path = out / "exit-models.joblib"
    if path.exists():
        raise FileExistsError(path)
    joblib.dump(models, path)
    _write_json(out / "fit.json", dict(
        models_sha256=_sha(path), model_parameters=MODEL_PARAMETERS, sklearn=sklearn.__version__,
        training=manifests, sample_counts=sample_counts, sampled_context_counts=context_counts, sampling_seed=9522,
        maximum_fit_rows_per_pair_frame=MAX_FIT_ROWS_PER_CELL,
        action="hold if predicted net continuation advantage exceeds zero",
    ))


def _rule(model):
    def action(held: Held) -> float:
        features = np.asarray([_features(held)], dtype=np.float32)
        return float(model.predict(features)[0] <= 0)
    return action


def _outcome(trade: Trade) -> dict:
    return dict(
        status=trade.status, reason=trade.reason,
        exit_slot=None if trade.exit is None else trade.exit.start.isoformat(),
        exit_event=None if trade.exit is None or trade.exit.event_at is None else trade.exit.event_at.isoformat(),
        exit_price=None if trade.exit is None else trade.exit.price,
        net_bps=None if trade.net is None else 10_000 * trade.net,
        held_minutes=None if trade.exit is None else (trade.exit.start - trade.entry.start) / MINUTE,
        held_decisions=len(trade.held),
        held_with_higher=sum(held.state.htf is not None for held in trade.held),
        policy_close_decision=trade.held[-1].state.decision.isoformat() if trade.reason == "RULE_EXIT" else None,
    )


def _boundary_value(trade: Trade, end_bar: Bar, side: int) -> float | None:
    if trade.status == "CLOSED":
        return 10_000 * trade.net
    if trade.entry is None or trade.reason not in ("OPEN_AT_END", "HELD_EVIDENCE"):
        return None
    price = end_bar.bid.close if side == 1 else end_bar.ask.close
    return _mark_net_bps(trade.entry.price, price, side)


def _validated(tape: Tape, frame: Frame, rules: dict) -> Iterator[dict]:
    end_bar = tape.slots[-1].bar or tape.slots[-2].bar
    for entry, anchor in _entries(frame, VALIDATION_START, DEVELOPMENT_END):
        for name, rule in rules.items():
            stop, free = compare_swing_stop(frame, entry, rule, modeled_m1=True, collect_held=True)
            difference = exit_target(stop, free)
            stop_worst = None
            if stop.reason == "STOP_MODELED":
                bar = tape.slots[tape.next_index(stop.exit.start, strictly_later=False)].bar
                adverse = bar.bid.low if entry.side == 1 else bar.ask.high
                stop_worst = _mark_net_bps(stop.entry.price, adverse, entry.side)
            protected_mark = _boundary_value(stop, end_bar, entry.side)
            policy_mark = _boundary_value(free, end_bar, entry.side)
            yield dict(
                model=name, pair=entry.pair, frame=entry.frame, side=entry.side,
                anchor=anchor.isoformat(), decision=entry.decision.isoformat(), depth=entry.geometry.depth,
                entry_higher_ready=entry.htf is not None,
                swing_stop=entry.stop, fib_levels=stop.fib_levels,
                entry_slot=None if stop.entry is None else stop.entry.start.isoformat(),
                entry_event=None if stop.entry is None else stop.entry.event_at.isoformat(),
                entry_price=None if stop.entry is None else stop.entry.price,
                protected=_outcome(stop), policy=_outcome(free),
                delta_bps=None if difference is None else 10_000 * difference[0],
                boundary_mark_delta_bps=None if protected_mark is None or policy_mark is None
                else protected_mark - policy_mark,
                protected_worst_touch_bps=stop_worst,
            )


def validate(pair: str, archive: Path, out: Path) -> None:
    import joblib
    import sklearn

    binding = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    path = out / "exit-models.joblib"
    if _sha(path) != binding["models_sha256"] or sklearn.__version__ != binding["sklearn"]:
        raise ValueError("frozen model binding mismatch")
    sources = {item["pair"]: item["archive_sha256"] for item in binding["training"]}
    if _sha(archive) != sources[pair]:
        raise ValueError(f"{pair} validation archive differs from the fitted source")
    models = joblib.load(path)
    coverage = {}
    count = 0
    dest = out / f"validation-{pair}.jsonl"
    temp = dest.with_suffix(".partial")
    if dest.exists() or (out / f"validation-{pair}.json").exists():
        raise FileExistsError(dest)
    with temp.open("x", encoding="utf-8") as stream:
        for segments, tape in enumerate(_segments(pair, archive, VALIDATION_START, DEVELOPMENT_END, coverage), 1):
            for frame in _frames(tape):
                for row in _validated(tape, frame, dict(
                    pooled=_rule(models[0]), framewise=_rule(models[frame.decisions.frame]),
                )):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    count += 1
            if segments % 100 == 0:
                print(pair, "validate", tape.end.date(), segments, count, flush=True)
    temp.rename(dest)
    _write_json(out / f"validation-{pair}.json", dict(
        pair=pair, validation_start=VALIDATION_START.isoformat(), end=DEVELOPMENT_END.isoformat(),
        rows=count, rows_sha256=_sha(dest), model_sha256=binding["models_sha256"], coverage=coverage,
    ))
    print(pair, "validation complete", count, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "fit", "validate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair", choices=PAIRS)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        _fit(args.out)
    else:
        if args.pair is None or args.archive is None:
            parser.error("extract and validate require --pair and --archive")
        action = extract if args.stage == "extract" else validate
        action(args.pair, args.archive, args.out)


if __name__ == "__main__":
    main()
