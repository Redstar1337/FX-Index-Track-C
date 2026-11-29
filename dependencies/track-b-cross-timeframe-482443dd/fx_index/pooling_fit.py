"""Maturity-safe, advancing folds for homogeneous groups of pooling panels."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryFile
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from .entry_clock import YEARS, stable_keys, year_minute
from .shopster_learning import SEEDS
from .shopster_pooling_data import training_weights


TAPE_COLUMNS = (
    "row_key", "decision_minute", "activation_minute", "entry_minute", "fill_known_at",
    "payoff_known_at", "side", "fill_label", "payoff", "unit", "cost", "session",
)
SCORE_COLUMNS = ("p_fill", "conditional_normalized", "conditional", "direct", "two_part", "winner")
MODELS = ("ridge20", "HGB", "EN_A", "HGB_A")
_CHUNK_ROWS = 65_536
_IN_MEMORY_MATRIX_BYTES = 512 * 1024 ** 2


def _batches(length):
    for start in range(0, length, _CHUNK_ROWS):
        yield slice(start, min(start + _CHUNK_ROWS, length))


@dataclass(frozen=True)
class ModelInput:
    """Selected train rows, in the same order across each view of the matrix."""

    y: np.ndarray
    weight: np.ndarray | None
    feature_names: tuple[str, ...]
    native_feature_names: tuple[str, ...]
    cell: np.ndarray
    row_key: np.ndarray
    decision_minute: np.ndarray
    _indices: np.ndarray
    _x: np.ndarray
    _x_native: np.ndarray

    @property
    def x(self):
        return self._x[self._indices]

    @property
    def x_native(self):
        return self._x_native[self._indices]

    def _scaled_batches(self):
        for batch in _batches(len(self.y)):
            x = self._x[self._indices[batch]].astype(np.float64)
            yield x, self.y[batch], None if self.weight is None else self.weight[batch]


@dataclass(frozen=True)
class FitResult:
    predictions: dict[Path, pd.DataFrame]
    metadata: dict


@dataclass(frozen=True)
class _Panel:
    path: Path
    receipt: dict
    receipt_hash: str
    names: tuple[str, ...]
    tape: dict[str, np.ndarray]

    @property
    def key(self):
        return tuple(self.receipt[name] for name in ("strategy", "variant", "market", "frame"))


@dataclass(frozen=True)
class _ScoreRows:
    tape: pd.DataFrame
    indices: np.ndarray


@dataclass(frozen=True)
class PreparedFold:
    fill: ModelInput
    conditional: ModelInput
    direct: ModelInput
    metadata: dict
    _score_rows: dict[Path, _ScoreRows]
    _x: np.ndarray
    _x_native: np.ndarray


def _digest(path):
    with path.open("rb") as source:
        digest = sha256()
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _panel(path, menu, verify_hashes):
    binding = path / "PANEL.json"
    original = binding.read_bytes()
    spec = json.loads(original)
    identity = ("strategy", "variant", "market", "frame")
    if (not isinstance(spec, dict) or type(spec.get("schema")) is not int or spec["schema"] != 1
            or any(not isinstance(spec.get(name), str) or not spec[name] for name in identity)
            or type(spec.get("rows")) is not int or spec["rows"] < 0 or not isinstance(spec.get("source"), dict)
            or not isinstance(spec.get("menus"), dict)):
        raise ValueError(f"Invalid pooling panel receipt at {binding}")
    digest = spec.get("sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError(f"Invalid ROWS.parquet digest at {binding}")
    parquet = path / "ROWS.parquet"
    if verify_hashes and _digest(parquet) != digest:
        raise ValueError(f"Pooling tape hash disagrees at {parquet}")
    with pq.ParquetFile(parquet) as source:
        schema = source.schema_arrow
        if len(schema.names) != len(set(schema.names)) or not set(TAPE_COLUMNS) <= set(schema.names):
            raise ValueError(f"Pooling tape columns disagree at {parquet}")
        for registered in dict.fromkeys(("compact", "broad", menu)):
            names = spec["menus"].get(registered)
            if (not isinstance(names, list) or not names
                    or not all(isinstance(name, str) and name.startswith("f__") for name in names)
                    or len(names) != len(set(names)) or not set(names) <= set(schema.names)
                    or any(not pa.types.is_floating(schema.field(name).type) for name in names)):
                raise ValueError(f"Pooling tape menu {registered} disagrees at {parquet}")
        if not set(spec["menus"]["compact"]) <= set(spec["menus"]["broad"]):
            raise ValueError(f"Compact features are missing from the broad menu at {parquet}")
        if not pa.types.is_uint64(schema.field("row_key").type):
            raise ValueError(f"Expected uint64 row_key at {parquet}")
        for name in TAPE_COLUMNS[1:8]:
            if not pa.types.is_signed_integer(schema.field(name).type):
                raise ValueError(f"Expected integer {name} at {parquet}")
        for name in ("payoff", "unit", "cost"):
            if not pa.types.is_floating(schema.field(name).type):
                raise ValueError(f"Expected floating {name} at {parquet}")
        if not pa.types.is_integer(schema.field("session").type):
            raise ValueError(f"Expected integer session bits at {parquet}")
        rows = source.read(columns=list(TAPE_COLUMNS), use_threads=False)
    if len(rows) != spec["rows"] or any(rows[name].null_count for name in TAPE_COLUMNS if name != "payoff"):
        raise ValueError(f"Pooling tape count or required values disagree at {parquet}")
    tape = {name: rows[name].to_numpy() for name in TAPE_COLUMNS}
    _validate_tape(tape, parquet)
    return _Panel(path, spec, sha256(original).hexdigest(), tuple(spec["menus"][menu]), tape)


def _validate_tape(tape, path):
    row_key, decision, activation, entry, fill_at, payoff_at, side, fill, payoff, unit, cost, session = (
        tape[name] for name in TAPE_COLUMNS
    )
    if len(np.unique(row_key)) != len(row_key):
        raise ValueError(f"Duplicate pooling parents at {path}")
    if (np.any(decision < 0) or np.any((activation < -1) | (activation > decision))
            or np.any((entry < -1) | ((entry >= 0) & (entry < decision)))
            or np.any((fill_at < -1) | ((fill_at >= 0) & (fill_at < decision)))
            or np.any((payoff_at < -1) | ((payoff_at >= 0) & (payoff_at < fill_at)))
            or not np.isin(side, (-1, 1)).all() or not np.isin(fill, (-1, 0, 1)).all()
            or not np.array_equal(fill >= 0, fill_at >= 0)
            or not np.array_equal(fill == 1, entry >= 0) or np.any((fill == 1) & (fill_at < entry))
            or not np.array_equal(np.isfinite(payoff), payoff_at >= 0) or np.isinf(payoff).any()
            or np.any((payoff_at >= 0) & (fill != 1)) or not np.isin(session, (0, 1, 2, 3)).all()
            or not np.isfinite(unit).all() or np.any(unit <= 0)
            or not np.isfinite(cost).all() or np.any(cost < 0)):
        raise ValueError(f"Pooling tape clocks, labels or units disagree at {path}")


def _train_rows(tape, task, train_start, fit_before):
    decision, activation = tape["decision_minute"], tape["activation_minute"]
    fill, fill_at, payoff_at = tape["fill_label"], tape["fill_known_at"], tape["payoff_known_at"]
    known = {"fill": fill_at, "conditional": payoff_at, "direct": np.where(fill == 0, fill_at, payoff_at)}[task]
    rows = np.flatnonzero((activation >= train_start) & (decision < fit_before) & (known >= 0)
                          & (known < fit_before) & (fill_at < fit_before))
    return rows, known


def _priority(panel, rows):
    # Changing path location or manifest ordering must not change the fit sample.
    salt = np.uint64(int.from_bytes(sha256("\0".join(panel.key).encode()).digest()[:8], "big"))
    return stable_keys(panel.tape["row_key"][rows] ^ salt)


def _balanced_prefix(candidates, panels, count):
    """One deterministic interleaving for all requested sample sizes."""
    available = sum(len(rows) for rows in candidates)
    if count is None or count >= available:
        return candidates
    priorities, groups, positions, percentiles = [], [], [], []
    for group, (panel, rows) in enumerate(zip(panels, candidates, strict=True)):
        if not len(rows):
            continue
        priority = _priority(panel, rows)
        order = np.lexsort((panel.tape["row_key"][rows], priority))
        priorities.append(priority[order])
        positions.append(rows[order])
        groups.append(np.full(len(rows), group, dtype=np.int32))
        percentiles.append((np.arange(len(rows), dtype=float) + .5) / len(rows))
    groups, positions = np.concatenate(groups), np.concatenate(positions)
    chosen = np.lexsort((positions, groups, np.concatenate(priorities), np.concatenate(percentiles)))[:count]
    return [np.sort(positions[chosen[groups[chosen] == group]]) for group in range(len(panels))]


def _years_for(rows, panel, year_bounds):
    return np.searchsorted(year_bounds, panel.tape["decision_minute"][rows], side="right") - 1


def _sample(candidates, panels, year_bounds, matched, cap, required_dates):
    """Match mature parents on dates the target shares with another training cell."""
    status = {"matched": [], "shortfall": 0, "matched_dates": None, "date_rule": None}
    if required_dates is not None:
        candidates = [rows[np.isin(panel.tape["decision_minute"][rows] // 1440, required_dates)]
                      for rows, panel in zip(candidates, panels, strict=True)]
    if matched is not None:
        target, original = matched
        target_years = _years_for(original, target, year_bounds)
        donor_days = [panel.tape["decision_minute"][rows] // 1440
                      for rows, panel in zip(candidates, panels, strict=True)]
        other_days = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *(
            days for panel, days in zip(panels, donor_days, strict=True) if panel.key != target.key
        )]))
        by_cell = [[] for _ in panels]
        common_dates = []
        for year in np.unique(target_years):
            days = target.tape["decision_minute"][original[target_years == year]] // 1440
            common = np.intersect1d(days, other_days)
            common_dates.extend(common.tolist())
            eligible = [rows[np.isin(dates, common)] for rows, dates in zip(candidates, donor_days, strict=True)]
            needed, offer = int(np.isin(days, common).sum()), sum(len(rows) for rows in eligible)
            for cell, rows in zip(by_cell, _balanced_prefix(eligible, panels, needed), strict=True):
                cell.append(rows)
            status["matched"].append({"year_start_minute": int(year_bounds[year]), "dates": len(common),
                                      "parents": needed, "target_total_parents": len(days), "available": offer})
            status["shortfall"] += max(needed - offer, 0)
        status["matched_dates"] = common_dates
        status["date_rule"] = "target_and_at_least_one_other_training_market_clock_have_mature_parent"
        candidates = [np.sort(np.concatenate(groups)) if groups else np.empty(0, dtype=np.int64)
                      for groups in by_cell]
    if cap is None or cap >= sum(len(rows) for rows in candidates):
        return candidates, status
    by_cell = [[] for _ in panels]
    years = [_years_for(rows, panel, year_bounds) for rows, panel in zip(candidates, panels, strict=True)]
    strata = [(cell, panel, rows[cell_years == year]) for year in range(len(year_bounds))
              for cell, (panel, rows, cell_years) in enumerate(zip(panels, candidates, years, strict=True))]
    selected = _balanced_prefix([rows for _, _, rows in strata], [panel for _, panel, _ in strata], cap)
    for (cell, _, _), rows in zip(strata, selected, strict=True):
        by_cell[cell].append(rows)
    return [np.sort(np.concatenate(groups)) for groups in by_cell], status


def overlap_weights(markets, frames, starts, ends):
    """Compute overlap over each market, then give every market-clock equal mass."""
    if not len(starts):
        return np.empty(0)
    weights = training_weights(np.arange(len(starts)), markets, starts * 60_000, ends * 60_000)
    groups = np.column_stack((markets, frames))
    _, group = np.unique(groups, axis=0, return_inverse=True)
    mass = np.bincount(group, weights=weights)
    return weights * (len(starts) / (len(mass) * mass[group]))


def _features(panel, rows, columns, output):
    if len(rows):
        with pq.ParquetFile(panel.path / "ROWS.parquet") as source:
            offset = 0
            for group in range(source.num_row_groups):
                end = offset + source.metadata.row_group(group).num_rows
                first, last = np.searchsorted(rows, [offset, end])
                if last > first:
                    start = offset
                    batches = source.iter_batches(batch_size=_CHUNK_ROWS, row_groups=[group],
                                                  columns=list(panel.names), use_threads=False)
                    for batch in batches:
                        stop = start + len(batch)
                        left, right = np.searchsorted(rows, [start, stop])
                        if right > left:
                            values = batch.take(pa.array(rows[left:right] - start))
                            for name in panel.names:
                                output[left:right, columns[name]] = values[name].to_numpy(zero_copy_only=False)
                        start = stop
                offset = end
    if np.isinf(output).any():
        raise ValueError(f"Infinite feature at {panel.path}")


def _identity_columns(panels, mature):
    """Use the selected mature fill sample to define one-hot category vocabularies."""
    support = [panel.key for panel, rows in zip(panels, mature) if len(rows)]
    definitions, columns = {}, []
    for name, index in (("market", 2), ("frame", 3)):
        observed = sorted({key[index] for key in support})
        encoded = observed if len(observed) > 1 else []
        definitions[name] = {"train_categories": observed, "columns": [f"{name}:{value}" for value in encoded],
                             "unseen": "all_zero", "constant_axis": "omitted"}
        for value in encoded:
            columns.append((f"{name}:{value}", index, value))
    return tuple(columns), definitions


def _matrix(shape, *, file_backed, scratch_dir, order="C"):
    if not file_backed or not all(shape):
        return np.empty(shape, dtype=np.float32, order=order)
    # The mapping retains the temporary backing file after the handle closes.
    # Releasing the arrays removes scratch files, including on Windows.
    with TemporaryFile(prefix="fxi-pool-matrix-", dir=scratch_dir) as stream:
        return np.memmap(stream, mode="w+", dtype=np.float32, shape=shape, order=order)


def _design(raw, fill, names, min_feature_support, panels, active, identity, *, file_backed, scratch_dir):
    """Use only mature fill-train rows for every learner's feature design."""
    n = len(fill)
    support, keep, masks = {}, [], []
    for col, name in enumerate(names):
        train = raw[fill, col]
        observed = np.isfinite(train)
        count = int(observed.sum())
        use_value = count >= min_feature_support
        use_mask = use_value and count < n
        support[name] = {"observed": count, "missing": n - count, "used": use_value, "mask": use_mask}
        if use_value:
            keep.append(col)
        if use_mask:
            masks.append(col)
    medians, centers, scales = [], [], []
    for col in keep:
        train = raw[fill, col]
        median = float(np.nanmedian(train))
        filled_train = np.where(np.isfinite(train), train, median).astype(np.float64)
        center, scale = float(filled_train.mean()), float(filled_train.std()) or 1.
        medians.append(median)
        centers.append(center)
        scales.append(scale)
        support[names[col]].update(median=median, center=center, scale=scale)
    n_numeric, n_masks = len(keep), len(masks)
    n_scaled = n_numeric + n_masks
    x = _matrix((len(raw), n_scaled + len(identity)), file_backed=file_backed, scratch_dir=scratch_dir)
    native = _matrix((len(raw), n_numeric + len(identity)), file_backed=file_backed, scratch_dir=scratch_dir)
    medians, centers, scales = (np.asarray(value, dtype=np.float32) for value in (medians, centers, scales))
    mask_indices = [keep.index(col) for col in masks]
    for batch in _batches(len(raw)):
        values = raw[batch, keep]
        observed = np.isfinite(values)
        native[batch, :n_numeric] = values
        x[batch, :n_numeric] = (np.where(observed, values, medians) - centers) / scales
        x[batch, n_numeric:n_scaled] = observed[:, mask_indices]
    if identity:
        end = 0
        for panel in panels:
            start, end = end, end + len(active[panel.path])
            bits = [panel.key[index] == value for _, index, value in identity]
            x[start:end, n_scaled:] = bits
            native[start:end, n_numeric:] = bits
    used = tuple(names[col] for col in keep)
    identity_names = tuple(name for name, _, _ in identity)
    return x, native, (*used, *(f"present:{names[col]}" for col in masks), *identity_names), (*used, *identity_names), support


def _paths(values):
    paths = [Path(value).resolve() for value in values]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("The pooling group requires a nonempty list of distinct panel paths")
    return paths


def _active_sets(panels, fit_before, score_start, score_end, targets, selections):
    """Gather only selected training and own-year inference features."""
    score_rows, active_rows, locations, offset = {}, {}, {}, 0
    for index, panel in enumerate(panels):
        clock = panel.tape["decision_minute"]
        evaluate = np.flatnonzero((clock >= fit_before) & (clock < score_end))
        evaluate = evaluate if panel.path in targets else evaluate[:0]
        forward = clock[evaluate] >= score_start
        carry = panel.tape["activation_minute"][evaluate] < np.where(forward, score_start, fit_before)
        eligible = evaluate[~carry]
        active = np.unique(np.concatenate([eligible, *(rows[index] for rows in selections.values())]))
        active_rows[panel.path] = active
        locations[panel.path] = np.searchsorted(active, eligible) + offset
        offset += len(active)
        if panel.path in targets:
            frame = pd.DataFrame({name: panel.tape[name][evaluate] for name in TAPE_COLUMNS})
            frame["role"] = np.where(forward, "forward", "calibration")
            frame["carry"] = carry
            frame["score_eligible"] = ~carry
            score_rows[panel.path] = _ScoreRows(frame, locations[panel.path])
    return active_rows, score_rows, offset


def _train_inputs(panels, active, rows, clocks, task):
    indices, values, starts, ends, markets, frames, cells, keys = [], [], [], [], [], [], [], []
    market_ids = {value: index for index, value in enumerate(sorted({panel.key[2] for panel in panels}))}
    frame_ids = {value: index for index, value in enumerate(sorted({panel.key[3] for panel in panels}))}
    offset = 0
    for cell, (panel, chosen, known) in enumerate(zip(panels, rows, clocks, strict=True)):
        indices.append(np.searchsorted(active[panel.path], chosen) + offset)
        tape = panel.tape
        fill = tape["fill_label"][chosen]
        if task == "fill":
            target = fill
        else:
            target = tape["payoff"][chosen] / tape["unit"][chosen]
            if task == "direct":
                target = np.where(fill == 0, 0., target)
        values.append(target)
        starts.append(tape["decision_minute"][chosen])
        ends.append(known[chosen])
        markets.append(np.full(len(chosen), market_ids[panel.key[2]], dtype=np.int32))
        frames.append(np.full(len(chosen), frame_ids[panel.key[3]], dtype=np.int32))
        cells.append(np.full(len(chosen), cell, dtype=np.int32))
        keys.append(tape["row_key"][chosen])
        offset += len(active[panel.path])
    indices, y, decision, maturity, market, frame = map(np.concatenate, (indices, values, starts, ends, markets, frames))
    weight = None if task == "fill" else overlap_weights(market, frame, decision, maturity)
    return indices, y, weight, decision, maturity, np.concatenate(cells), np.concatenate(keys)


def _task_support(panels, chosen, inputs, available, status, threshold):
    _, y, weight, decision, maturity, _, _ = inputs
    digest = sha256()
    for panel, rows in zip(panels, chosen, strict=True):
        digest.update(bytes.fromhex(panel.receipt_hash))
        digest.update(panel.tape["row_key"][rows].astype("<u8", copy=False).tobytes())
    support = {
        "parents": len(y), "available": available, "minimum": threshold,
        "positive": int((y > 0).sum()), "zero": int((y == 0).sum()), "negative": int((y < 0).sum()),
        "row_keys_sha256": digest.hexdigest(),
        "by_cell": {str(panel.path): len(rows) for panel, rows in zip(panels, chosen, strict=True)},
        "first_decision": int(decision.min()) if len(y) else None,
        "last_decision": int(decision.max()) if len(y) else None,
        "last_maturity": int(maturity.max()) if len(y) else None,
        "effective_parents": float(weight.sum() ** 2 / np.square(weight).sum()) if weight is not None and len(y) else len(y),
        **status,
    }
    return support


def prepare_fold(cell_paths, *, target_paths, menu, score_year, train_start_year=2013,
                 matched_target=None, matched_dates=None, payoff_cap=None, verify_hashes=True,
                 min_training=400, min_conditional=32, min_feature_support=32, scratch_dir=None):
    """Prepare one homogeneous group, feature menu and advancing development fold.

    ``cell_paths`` are training cells, and ``target_paths`` may contain unseen
    test cells. ``matched_target`` fixes per-year sample sizes to one cell on
    mature UTC dates shared with at least one other training market/clock cell.
    Pass the resulting ``support[task]['matched_dates']``
    by task as ``matched_dates`` to fit the corresponding restricted baseline.
    ``payoff_cap`` caps only conditional, priced training parents. Propensity
    and direct samples remain fixed across learning-curve arms.
    Both matrix views include market/frame indicators for varying categories
    observed in mature fill training. Constant axes are omitted and unseen
    category values produce all-zero indicators.
    Large matrices use delete-on-close files in ``scratch_dir`` or the system
    temporary directory. Neither storage choice changes the selected rows.
    """
    if score_year not in YEARS or not isinstance(menu, str) or not menu or train_start_year >= score_year - 1:
        raise ValueError("Unknown advancing development fold or pooling menu")
    limits = (min_training, min_conditional, min_feature_support)
    if payoff_cap is not None:
        limits += (payoff_cap,)
    if any(type(value) is not int or value <= 0 for value in limits):
        raise ValueError("Support floors and payoff caps must be positive integer parent counts")
    dates = {} if matched_dates is None else matched_dates
    task_names = ("fill", "conditional", "direct")
    if set(dates) - set(task_names):
        raise ValueError("Unknown training task in matched-date restriction")
    train_paths, targets = _paths(cell_paths), _paths(target_paths)
    match = Path(matched_target).resolve() if matched_target is not None else None
    paths = sorted(set(train_paths + targets + ([match] if match else [])))
    loaded = {path: _panel(path, menu, verify_hashes) for path in paths}
    if len({panel.key for panel in loaded.values()}) != len(loaded):
        raise ValueError("The pooling group contains duplicate panel identities")
    if len({panel.key[:2] for panel in loaded.values()}) != 1:
        raise ValueError("Pooling groups must share the same strategy and variant")
    train = sorted((loaded[path] for path in train_paths), key=lambda panel: panel.key)
    panels = train + sorted((loaded[path] for path in set(targets) - set(train_paths)), key=lambda panel: panel.key)
    year_bounds = np.array([year_minute(year) for year in range(train_start_year, score_year + 2)])
    train_start, fit_before, score_start, score_end = (int(year_bounds[index]) for index in (0, -3, -2, -1))
    names = tuple(sorted({name for panel in panels for name in panel.names}))
    selections, known, support = {}, {}, {}
    for task in task_names:
        candidates, known[task] = map(list, zip(*(_train_rows(panel.tape, task, train_start, fit_before)
                                                 for panel in train), strict=True))
        reference = (loaded[match], _train_rows(loaded[match].tape, task, train_start, fit_before)[0]) if match else None
        cap = payoff_cap if task == "conditional" else None
        rows, status = _sample(candidates, train, year_bounds, reference, cap, dates.get(task))
        status["requested_date_restriction"] = dates.get(task) is not None
        support[task] = (sum(len(rows) for rows in candidates), status)
        selections[task] = rows

    train_only = {task: rows + [np.empty(0, dtype=np.int64)] * (len(panels) - len(train))
                  for task, rows in selections.items()}
    active, score_rows, total = _active_sets(panels, fit_before, score_start, score_end, targets, train_only)
    identity, category_support = _identity_columns(train, selections["fill"])
    raw_shape = (total, len(names))
    maximum_matrix_bytes = total * np.dtype(np.float32).itemsize * (4 * len(names) + 2 * len(identity))
    file_backed = maximum_matrix_bytes > _IN_MEMORY_MATRIX_BYTES
    raw = _matrix(raw_shape, file_backed=file_backed, scratch_dir=scratch_dir, order="F")
    raw.fill(np.nan)
    position = {name: index for index, name in enumerate(names)}
    offset = 0
    for panel in panels:
        rows = active[panel.path]
        _features(panel, rows, position, raw[offset:offset + len(rows)])
        offset += len(rows)
    for panel in loaded.values():
        if (sha256((panel.path / "PANEL.json").read_bytes()).hexdigest() != panel.receipt_hash
                or (verify_hashes and _digest(panel.path / "ROWS.parquet") != panel.receipt["sha256"])):
            raise ValueError(f"Pooling input changed while reading {panel.path}")

    inputs, summary = {}, {}
    for task, selections_for_task in selections.items():
        inputs[task] = _train_inputs(train, active, selections_for_task, known[task], task)
        floor = min_conditional if task == "conditional" else min_training
        summary[task] = _task_support(train, selections_for_task, inputs[task], *support[task], floor)
    x, x_native, design_names, native_names, feature_support = _design(
        raw, inputs["fill"][0], names, min_feature_support, panels, active, identity,
        file_backed=file_backed, scratch_dir=scratch_dir,
    )
    del raw
    prepared = {task: ModelInput(y, weight, design_names, native_names, cell, keys, decision, selected, x, x_native)
                for task, (selected, y, weight, decision, _, cell, keys) in inputs.items()}
    cells = {}
    for path, panel in loaded.items():
        cells[str(path)] = {
            **{name: panel.receipt[name] for name in ("strategy", "variant", "market", "frame", "rows", "source")},
            "panel_sha256": panel.receipt_hash, "rows_sha256": panel.receipt["sha256"],
            "train": path in train_paths, "target": path in targets, "matched_target": path == match,
            "structurally_absent_features": sorted(set(names) - set(panel.names)),
        }
        if path in score_rows:
            tape = score_rows[path].tape
            cells[str(path)]["roles"] = {
                role: {"parents": int((tape["role"] == role).sum()),
                       "carry": int(((tape["role"] == role) & tape["carry"]).sum()),
                       "eligible": int(((tape["role"] == role) & tape["score_eligible"]).sum())}
                for role in ("calibration", "forward")
            }
            missing = [role for role, count in cells[str(path)]["roles"].items() if not count["eligible"]]
            cells[str(path)]["score_support"] = ({"status": "unsupported", "reason": "no own-year parents",
                                                  "missing_roles": missing} if missing else {"status": "eligible"})
    propensity = {
        "menu": menu, "fit_before": fit_before, "score_year": score_year, "hashes_verified": verify_hashes,
        "training": summary["fill"]["row_keys_sha256"], "feature_support": feature_support,
        "category_support": category_support,
        "minimum": min_training, "target_panels": {str(path): loaded[path].receipt_hash for path in targets},
    }
    metadata = {
        "schema": 1, "menu": menu, "score_year": score_year, "fit_before": fit_before,
        "cutoffs": {"train_start": train_start, "calibration_start": fit_before,
                    "score_start": score_start, "score_end": score_end},
        "cells": cells, "support": summary, "feature_support": feature_support, "payoff_cap": payoff_cap,
        "category_support": category_support,
        "matrix_storage": {"file_backed": file_backed, "raw_shape": raw_shape, "scaled_shape": x.shape,
                           "native_shape": x_native.shape, "upper_bytes": maximum_matrix_bytes},
        "hashes_verified": verify_hashes,
        "propensity_binding": sha256(json.dumps(propensity, sort_keys=True, allow_nan=False).encode()).hexdigest(),
    }
    return PreparedFold(**prepared, metadata=metadata, _score_rows=score_rows, _x=x, _x_native=x_native)


class _ChunkedLogit:
    """Binary logistic loss with the same unpenalized intercept as sklearn."""

    def get_params(self):
        return {"solver": "lbfgs", "C": 1., "max_iter": 1000, "tol": 1e-4, "chunk_rows": _CHUNK_ROWS}

    def fit_input(self, data):
        def loss_gradient(theta):
            coef, intercept = theta[:-1], theta[-1]
            loss = .5 * (coef @ coef)
            gradient = np.r_[coef.copy(), 0.]
            for x, y, _ in data._scaled_batches():
                score = x @ coef + intercept
                loss += np.logaddexp(0., np.where(y, -score, score)).sum()
                residual = expit(score) - y
                gradient[:-1] += x.T @ residual
                gradient[-1] += residual.sum()
            return loss / len(data.y), gradient / len(data.y)

        params = self.get_params()
        fitted = minimize(loss_gradient, np.zeros(len(data.feature_names) + 1), method="L-BFGS-B", jac=True,
                          options={"maxiter": params["max_iter"], "gtol": params["tol"], "maxls": 50,
                                   "ftol": 64 * np.finfo(np.float64).eps})
        if not fitted.success:
            warnings.warn(str(fitted.message), ConvergenceWarning, stacklevel=2)
        self.coef_, self.intercept_ = fitted.x[:-1], fitted.x[-1]
        self.iterations = int(fitted.nit)

    def predict_proba(self, x):
        p = expit(x @ self.coef_ + self.intercept_)
        return np.column_stack((1. - p, p))


class _ChunkedRidge:
    """Solve the same weighted ridge problem from centered sufficient statistics."""

    def get_params(self):
        return {"alpha": 20., "solver": "centered_cholesky", "chunk_rows": _CHUNK_ROWS}

    def fit_input(self, data):
        dimensions = len(data.feature_names)
        x_sum, y_sum, mass = np.zeros(dimensions), 0., 0.
        for x, y, weight in data._scaled_batches():
            if weight is None:
                x_sum += x.sum(axis=0)
                y_sum += y.sum()
                mass += len(y)
            else:
                x_sum += x.T @ weight
                y_sum += y @ weight
                mass += weight.sum()
        x_center, y_center = x_sum / mass, y_sum / mass
        normal = self.get_params()["alpha"] * np.eye(dimensions)
        target = np.zeros(dimensions)
        for x, y, weight in data._scaled_batches():
            x -= x_center
            y = y - y_center
            if weight is not None:
                scale = np.sqrt(weight)
                x *= scale[:, None]
                y *= scale
            normal += x.T @ x
            target += x.T @ y
        self.coef_ = cho_solve(cho_factor(normal, check_finite=False), target, check_finite=False)
        self.intercept_ = y_center - x_center @ self.coef_

    def predict(self, x):
        return x @ self.coef_ + self.intercept_


def _regressors(learner):
    if learner == "ridge20":
        return [_ChunkedRidge()]
    if learner == "HGB":
        return [HistGradientBoostingRegressor(max_iter=50, max_depth=3, min_samples_leaf=100, random_state=79)]
    if learner == "EN_A":
        return [ElasticNet(alpha=.001, l1_ratio=.5, selection="cyclic", fit_intercept=True, max_iter=10000, tol=1e-7)]
    return [HistGradientBoostingRegressor(
        loss="squared_error", max_iter=100, max_depth=3, max_leaf_nodes=7, min_samples_leaf=20,
        learning_rate=.03, l2_regularization=1, early_stopping=False, random_state=seed,
    ) for seed in SEEDS]


def _fit_task(task, canonical, prepared, data, learner, external, weighted):
    support = prepared.metadata["support"][canonical]
    if support["shortfall"]:
        return [], "scaled", {"status": "unsupported", "reason": "matched parent count fell short"}
    if len(data.y) < support["minimum"] or not any(feature["used"] for feature in prepared.metadata["feature_support"].values()):
        return [], "scaled", {"status": "unsupported", "reason": "insufficient mature parents or features"}
    if task in ("fill", "winner") and np.ptp(data.y) == 0:
        return [], "scaled", {"status": "unsupported", "reason": "binary training label has only one class"}
    if not weighted:
        data = replace(data, weight=None)
    mode = "native" if task != "fill" and learner == "HGB_A" else "scaled"
    with warnings.catch_warnings(record=True) as reported:
        warnings.simplefilter("always", ConvergenceWarning)
        if external is not None and task != "fill":
            try:
                models = [external(task, data)]
            except Exception as error:
                status, receipt = getattr(error, "status", None), getattr(error, "receipt", None)
                if not isinstance(status, str) or not isinstance(receipt, dict):
                    raise
                return [], "scaled", {"status": status, "reason": str(error), "receipt": receipt}
            mode = getattr(models[0], "pooling_input", "scaled")
            if mode not in ("native", "scaled") or not hasattr(models[0], "predict"):
                raise TypeError("External learner must return a fitted predictor with an optional pooling_input mode")
        else:
            models = [_ChunkedLogit()] if task == "fill" else _regressors(learner)
            if task == "fill" or learner == "ridge20":
                models[0].fit_input(data)
            else:
                x = data.x_native if mode == "native" else data.x
                for model in models:
                    model.fit(x, data.y, sample_weight=data.weight)
    convergence = [str(item.message) for item in reported if issubclass(item.category, ConvergenceWarning)]
    metadata = {"status": "fit", "matrix": mode, "weighting": "overlap_equal_market_clock" if data.weight is not None else "unweighted"}
    if external is None or task == "fill":
        metadata["parameters"] = [model.get_params() for model in models]
        if task == "fill":
            metadata["iterations"] = models[0].iterations
    elif isinstance(getattr(models[0], "receipt", None), dict):
        metadata["receipt"] = models[0].receipt
    if convergence:
        metadata.update(status="unsupported", reason="solver did not converge", convergence_warnings=convergence)
        models = []
    return models, mode, metadata


def _prediction(models, mode, prepared, rows, task):
    source = prepared._x_native if mode == "native" else prepared._x
    out = np.empty(len(rows))
    for batch in _batches(len(rows)):
        x = source[rows[batch]]
        if task == "fill":
            values = models[0].predict_proba(x)[:, 1]
        else:
            values = np.mean([model.predict(x) for model in models], axis=0)
        if values.shape != (len(x),) or not np.isfinite(values).all():
            raise ValueError(f"{task} learner returned invalid scores")
        out[batch] = values
    return out


def fit_fold(prepared, *, learner="ridge20", weighted=True, external=None,
             conditional_only=False, conditional_task="conditional", shared_fill=None):
    """Fit and score a fold with either the presets or an external learner.

    The callback ``external(task, data)`` returns a fitted object exposing
    ``predict(x)``. Define ``pooling_input = 'native'`` on that object to receive
    the raw, NaN-preserving prediction matrix; the callback fits on
    ``data.x_native`` in that case. The ``winner`` task uses positive realized
    net payoff as its binary label. Propensity always uses unweighted logistic
    loss, independent of the conditional or direct learner and payoff cap.
    """
    learner = {"ridge": "ridge20", "hgb": "HGB"}.get(learner, learner)
    if learner not in MODELS and external is None:
        raise ValueError(f"Unknown pooling regression learner {learner}")
    if conditional_task not in ("conditional", "winner") or (conditional_task == "winner" and external is None):
        raise ValueError("Unknown conditional task or winner task without an external binary learner")
    if shared_fill is not None:
        if (shared_fill.metadata["propensity_binding"] != prepared.metadata["propensity_binding"]
                or set(shared_fill.predictions) != set(prepared._score_rows)):
            raise ValueError("Shared fill predictions belong to a different propensity fold")
    selections = {"fill": prepared.fill, conditional_task: prepared.conditional}
    if conditional_task == "winner":
        selections["winner"] = replace(prepared.conditional, y=(prepared.conditional.y > 0).astype(np.int8))
    if not conditional_only:
        selections["direct"] = prepared.direct

    results = {}
    cells = {path: dict(info) for path, info in prepared.metadata["cells"].items()}
    metadata = {**prepared.metadata, "cells": cells, "learner": learner, "models": {}, "conditional_only": conditional_only}
    with threadpool_limits(limits=1):
        models = {}
        for task, data in selections.items():
            if task == "fill" and shared_fill is not None:
                metadata["models"][task] = {**shared_fill.metadata["models"][task], "reused": True}
                continue
            canonical = "conditional" if task == "winner" else task
            fitted, mode, status = _fit_task(task, canonical, prepared, data, learner, external, weighted)
            models[task] = fitted, mode
            metadata["models"][task] = status

        for path, target in prepared._score_rows.items():
            tape = target.tape.copy()
            for name in SCORE_COLUMNS:
                tape[name] = np.nan
            eligible = tape["score_eligible"]
            if shared_fill is not None:
                source = shared_fill.predictions[path]
                if not np.array_equal(tape["row_key"], source["row_key"]):
                    raise ValueError("Shared fill predictions have different row keys or ordering")
                tape["p_fill"] = source["p_fill"].to_numpy(copy=True)
            if len(target.indices):
                for task, (fitted, mode) in models.items():
                    if not fitted:
                        continue
                    predicted = _prediction(fitted, mode, prepared, target.indices, task)
                    if task == "conditional":
                        tape.loc[eligible, "conditional_normalized"] = predicted
                    name = "p_fill" if task == "fill" else task
                    tape.loc[eligible, name] = predicted * tape.loc[eligible, "unit"] if task in ("conditional", "direct") else predicted
                tape["two_part"] = tape["p_fill"] * tape["conditional"]
            support = cells[str(path)]["score_support"]
            if support["status"] == "eligible":
                if tape[list(SCORE_COLUMNS)].notna().any().any():
                    cells[str(path)]["score_support"] = {"status": "scored"}
                else:
                    cells[str(path)]["score_support"] = {"status": "unsupported", "reason": "no fitted model scores"}
            results[path] = tape
    return FitResult(results, metadata)
