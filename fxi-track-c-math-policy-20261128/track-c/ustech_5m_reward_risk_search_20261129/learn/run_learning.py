"""Select only on 2019 paths, then issue immutable 2020–2021 prefix-only calls."""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pooled_model import GEOMETRIES, ORDINARY_COLUMNS, SIDES, choose_actions, fit_payout


ROOT = Path(__file__).resolve().parents[1]
LEARN = ROOT / "learn"
DEVELOPMENT = (2018, 2019)
EVALUATION = (2020, 2021)
DESIGN_PATHS = ("PROTOCOL.md", "OWNER_AMENDMENT.md", "learn/MODEL_SPEC.md")
CODE_PATHS = ("learn/run_learning.py", "learn/pooled_model.py", "economics/replay.py")
PREFIX_PATH = "inputs/PREFIX.parquet"
PREFIX_RECEIPT = "inputs/INPUTS.json"
DEVELOPMENT_FORECAST = "learn/2019_FORECASTS.parquet"
SELECTION = "learn/2019_SELECTION.json"
EVALUATION_FORECAST = "learn/2020_2021_FORECASTS.parquet"
FIT_2018 = "learn/2018_FIT.json"
REFIT = "learn/2018_2019_REFIT.json"
FORECAST_SEAL = "learn/FORECAST_SEAL.json"


def file_hash(relative):
    with (ROOT / relative).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_hashes(files):
    for relative, expected in files.items():
        actual = file_hash(relative)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch in {relative}: {actual} != {expected}")


def read_receipt(relative):
    content = (ROOT / relative).read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def locked_files():
    lock, lock_hash = read_receipt("DESIGN_LOCK.json")
    files = lock["files"]
    design = {path: files[path] for path in DESIGN_PATHS}
    if lock["design_sha256"] != design["PROTOCOL.md"]:
        raise ValueError("design SHA256 does not bind PROTOCOL.md")
    design["DESIGN_LOCK.json"] = lock_hash
    if all(path in files for path in CODE_PATHS):
        design.update({path: files[path] for path in CODE_PATHS})
    else:
        code_lock, code_hash = read_receipt("LEARN_CODE_LOCK.json")
        if code_lock["design_lock_sha256"] != lock_hash:
            raise ValueError("learner code lock does not bind DESIGN_LOCK.json")
        code = {path: code_lock["files"][path] for path in CODE_PATHS}
        if any(files.get(path, sha) != sha for path, sha in code.items()):
            raise ValueError("learner code lock disagrees with a locked design member")
        design.update(code)
        design["LEARN_CODE_LOCK.json"] = code_hash
    verify_hashes(design)
    return design


def output_path(relative):
    destination = ROOT / relative
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists():
        raise FileExistsError(f"learning artifact already started or sealed: {relative}")
    return partial, destination


def write_json(relative, values):
    partial, destination = output_path(relative)
    with partial.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(values, stream, indent=2, allow_nan=False)
        stream.write("\n")
    partial.rename(destination)


@dataclass(frozen=True)
class Prefix:
    date: np.ndarray
    year: np.ndarray
    t: np.ndarray
    duration: np.ndarray
    eligible: np.ndarray
    raw: np.ndarray

    def in_years(self, years):
        selected = np.isin(self.year, years)
        return Prefix(self.date[selected], self.year[selected], self.t[selected], self.duration[selected],
                      self.eligible[selected], self.raw[selected])


def load_prefix(files):
    receipt, digest = read_receipt(PREFIX_RECEIPT)
    new_files = {PREFIX_RECEIPT: digest, PREFIX_PATH: receipt["files"]["PREFIX.parquet"]}
    verify_hashes(new_files)
    names = ("date_id", "year", "t", "offset", "session_end", "eligible", "mid_decision", "adr", *ORDINARY_COLUMNS, "p_move")
    table = pq.read_table(ROOT / PREFIX_PATH, columns=list(names))
    v = {key: table[key].to_numpy(zero_copy_only=False) for key in names}
    dates = v["date_id"].astype(np.int64)
    years = dates.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    if (np.any(np.diff(v["t"]) <= 0) or np.any(v["t"] // 1440 != dates)
            or not np.array_equal(years, v["year"]) or tuple(np.unique(years)) != DEVELOPMENT + EVALUATION):
        raise ValueError("prefix chronology or year coverage differs from the design")
    eligible = v["eligible"]
    if eligible.dtype != np.dtype(bool) or not np.all(np.isfinite(v["mid_decision"][eligible])):
        raise ValueError("prefix eligibility or decision price is invalid")
    mid = np.where(v["mid_decision"] > 0, v["mid_decision"], np.nan)
    adr_bps = 10_000 * v["adr"] / mid
    if not np.all(np.isfinite(adr_bps[eligible]) & (adr_bps[eligible] > 0)):
        raise ValueError("eligible decisions require finite positive lagged ADR and decision price")
    raw = np.column_stack([*(v[name] for name in ORDINARY_COLUMNS), adr_bps, v["p_move"]]).astype(float)
    duration = (v["session_end"] - v["t"] + v["offset"]).astype(np.int64)
    prefix = Prefix(dates, years, v["t"], duration, eligible, raw)
    if len(prefix.t) != receipt["scheduled_rows"] or int(eligible.sum()) != receipt["eligible_rows"]:
        raise ValueError("prefix row counts differ from the input receipt")
    verify_hashes(new_files)
    files.update(new_files)
    return prefix


def load_paths(year, prefix, files, for_replay=False):
    if year not in DEVELOPMENT or np.any(prefix.year != year):
        raise ValueError("learner can open only its designated annual development paths")
    parquet = f"paths/PATHS_{year}.parquet"
    receipt_path = f"paths/PATHS_{year}.json"
    receipt, receipt_digest = read_receipt(receipt_path)
    new_files = {receipt_path: receipt_digest, parquet: receipt["files"][parquet]}
    verify_hashes(new_files)
    required = ["date_id", "t", "side", "config_id", "status", "net_bps"]
    details = ["release_t", "entry_t", "stress_bps"]
    optional = ["gross_bps", "sided_bps", "stop_gap_bps", "target_gap_bps"]
    with pq.ParquetFile(ROOT / parquet) as source:
        columns = required
        if for_replay:
            columns = [*required, *details, *(name for name in optional if name in source.schema_arrow.names)]
        table = source.read(columns=columns)
    shape = (len(prefix.t), len(SIDES), len(GEOMETRIES))
    if len(table) != int(np.prod(shape)):
        raise ValueError(f"{year} path cube differs from the scheduled full-grid roster")
    fields = {name: table[name].to_numpy(zero_copy_only=False).reshape(shape) for name in columns}
    if (np.any(fields.pop("date_id") != prefix.date[:, None, None])
            or np.any(fields.pop("t") != prefix.t[:, None, None])
            or np.any(fields.pop("side") != np.array(SIDES)[None, :, None])
            or np.any(fields.pop("config_id") != np.arange(len(GEOMETRIES))[None, None, :])):
        raise ValueError(f"{year} path keys or ordering do not agree with prefix and grid")
    status = fields["status"]
    net = fields["net_bps"]
    if (np.any((status < 0) | (status > 4))
            or np.any((status == 0) != ~prefix.eligible[:, None, None])
            or np.any(~np.isfinite(net[status == 4])) or np.any(net[status == 1] != 0)
            or np.any(~np.isnan(net[(status != 4) & (status != 1)]))):
        raise ValueError(f"{year} outcome states and payoff support do not match design")
    verify_hashes(new_files)
    files.update(new_files)
    return fields


def fit_model(prefix, paths, years, destination):
    status = np.concatenate([fields["status"] for fields in paths]) if len(paths) > 1 else paths[0]["status"]
    payout = np.concatenate([fields["net_bps"] for fields in paths]) if len(paths) > 1 else paths[0]["net_bps"]
    _, day_index = np.unique(prefix.date, return_inverse=True)
    model = fit_payout(prefix.raw, prefix.eligible, day_index, status, payout)
    write_json(destination, {
        "years": years,
        "scheduled_rows": len(prefix.t),
        "eligible_rows": int(prefix.eligible.sum()),
        "path_status_counts": np.bincount(status.ravel(), minlength=5).tolist(),
        **model.receipt(),
    })
    return model


def issue_forecasts(relative, prefix, model, configs, fixed=None):
    partial, destination = output_path(relative)
    context = model.context(prefix.raw[prefix.eligible])
    existing = None
    ordinary_by_config = {}
    try:
        for config in configs:
            prediction, plus = model.predict(context, config)
            if not (np.isfinite(prediction).all() and np.isfinite(plus).all()):
                raise ValueError("every eligible decision requires finite predictions for both actions")
            forecasts = {"date_id": prefix.date, "t": prefix.t,
                         "config_id": np.full(len(prefix.t), config, dtype=np.int16), "eligible": prefix.eligible}
            for model_name, pair in (("ordinary", prediction), ("plus", plus)):
                for side_column, side in enumerate(("short", "long")):
                    values = np.full(len(prefix.t), np.nan)
                    values[prefix.eligible] = pair[:, side_column]
                    forecasts[f"{model_name}_{side}_bps"] = values
                actions = np.zeros(len(prefix.t), dtype=np.int8)
                actions[prefix.eligible] = choose_actions(pair)
                forecasts[f"{model_name}_action"] = actions
            ordinary_by_config[config] = forecasts["ordinary_action"]
            if fixed is not None:
                forecasts["fixed_action"] = np.where(prefix.eligible, fixed[config], 0).astype(np.int8)
            table = pa.table(forecasts)
            if existing is None:
                existing = pq.ParquetWriter(partial, table.schema, compression="zstd")
            existing.write_table(table)
    finally:
        if existing is not None:
            existing.close()
    if not configs:
        raise ValueError("no geometry locked for forecast issuance")
    partial.rename(destination)
    return ordinary_by_config


def add_geometry(row):
    target, stop, expiry = GEOMETRIES[row["config_id"]]
    row.update({"target_adr_fraction": target, "stop_adr_fraction": stop, "expiry_minutes": expiry})


def exploratory_frontier(rows):
    metrics = ("common_mean_net_bps_per_session", "payoff_ratio", "net_hit_rate")
    comparable = [row for row in rows if all(row[field] is not None for field in metrics)]
    frontier = []
    for row in comparable:
        dominates = any(all(other[key] >= row[key] for key in metrics)
                        and any(other[key] > row[key] for key in metrics) for other in comparable)
        if not dominates:
            frontier.append(row["config_id"])
    leaders = {}
    for field in metrics[1:]:
        valid = [row for row in rows if row[field] is not None and row[metrics[0]] is not None]
        leaders[field] = max(valid, key=lambda row: (row[field], row[metrics[0]], -row["config_id"]), default=None)
    return {"pareto_config_ids": frontier, "raw_leaders": leaders, "metrics": metrics}


def select(prefix, files):
    sys.path.insert(0, str(ROOT / "economics"))
    from replay import PathBook, build_schedule, choose_fixed, rank_profiles, replay

    train = prefix.in_years((2018,))
    train_paths = load_paths(2018, train, files)
    fit = fit_model(train, [train_paths], (2018,), FIT_2018)
    del train_paths
    validation = prefix.in_years((2019,))
    configs = tuple(range(len(GEOMETRIES)))
    policies = issue_forecasts(DEVELOPMENT_FORECAST, validation, fit, configs)
    files.update({path: file_hash(path) for path in (FIT_2018, DEVELOPMENT_FORECAST)})

    validation_paths = load_paths(2019, validation, files, for_replay=True)
    dates, first = np.unique(validation.date, return_index=True)
    schedule = build_schedule(dates, validation.date, validation.t, validation.duration[first])

    def book(config):
        rows = {name: cube[:, :, config].ravel() for name, cube in validation_paths.items()}
        rows.update({"date_id": validation.date.repeat(2), "t": validation.t.repeat(2),
                     "side": np.tile(SIDES, len(validation.t))})
        return PathBook.from_rows(schedule, rows)

    ranks = rank_profiles({config: replay(schedule, book(config), policies[config]) for config in configs})
    for row in ranks["rows"]:
        add_geometry(row)
    selected = sorted({value for value in ranks["selected"].values() if value is not None})
    fixed = {}
    long = validation.eligible.astype(np.int8)
    for config in selected:
        paths = book(config)
        fixed[str(config)] = choose_fixed(replay(schedule, paths, long), replay(schedule, paths, -long))
    verify_hashes(files)
    write_json(SELECTION, {
        "design_sha256": files["PROTOCOL.md"],
        "fit_years": [2018],
        "selection_year": 2019,
        "selected_config_ids": selected,
        "ranking": ranks,
        "exploratory_frontier": exploratory_frontier(ranks["rows"]),
        "fixed_by_config": fixed,
        "files_base": "packet root",
        "files": files,
    })
    print(json.dumps({"selected": ranks["selected"], "selected_config_ids": selected,
                      "common_dates": ranks["common_complete_sessions"]}))


def seal(prefix, files):
    selected, selection_digest = read_receipt(SELECTION)
    verify_hashes(selected["files"])
    if any(selected["files"].get(path) != digest for path, digest in files.items()):
        raise ValueError("selection does not bind current design, code and prefix")
    configs = selected["selected_config_ids"]
    expected = sorted({value for value in selected["ranking"]["selected"].values() if value is not None})
    if not configs or configs != expected or any(not 0 <= config < len(GEOMETRIES) for config in configs):
        raise ValueError("selection does not bind identified and valid geometry IDs")
    fixed = {config: selected["fixed_by_config"][str(config)]["selected_side"] for config in configs}
    if any(side not in (-1, 0, 1) for side in fixed.values()):
        raise ValueError("selection has an invalid fixed action")
    train = prefix.in_years(DEVELOPMENT)
    paths = [load_paths(year, prefix.in_years((year,)), files) for year in DEVELOPMENT]
    fit = fit_model(train, paths, DEVELOPMENT, REFIT)
    del paths
    test = prefix.in_years(EVALUATION)
    issue_forecasts(EVALUATION_FORECAST, test, fit, configs, fixed=fixed)
    files.update({SELECTION: selection_digest, REFIT: file_hash(REFIT), EVALUATION_FORECAST: file_hash(EVALUATION_FORECAST)})
    verify_hashes(files)
    write_json(FORECAST_SEAL, {
        "design_sha256": files["PROTOCOL.md"],
        "fit_years": DEVELOPMENT,
        "selection_year": 2019,
        "forward_years": EVALUATION,
        "selected_config_ids": configs,
        "selected_profiles": selected["ranking"]["selected"],
        "fixed_side_by_config": fixed,
        "forecast_sort": ["config_id", "date_id", "t"],
        "scheduled_rows_per_config": len(test.t),
        "eligible_rows_per_config": int(test.eligible.sum()),
        "forecast_rows": len(configs) * len(test.t),
        "outcome_years_opened": DEVELOPMENT,
        "files_base": "packet root",
        "files": files,
    })
    print(json.dumps({"selected_config_ids": configs, "forecast_rows": len(configs) * len(test.t),
                      "forecasts_sha256": files[EVALUATION_FORECAST]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "seal"), required=True)
    stage = parser.parse_args().stage
    for path in ((FIT_2018, DEVELOPMENT_FORECAST, SELECTION) if stage == "select"
                 else (REFIT, EVALUATION_FORECAST, FORECAST_SEAL)):
        output_path(path)
    files = locked_files()
    prefix = load_prefix(files)
    (select if stage == "select" else seal)(prefix, files)


if __name__ == "__main__":
    main()
