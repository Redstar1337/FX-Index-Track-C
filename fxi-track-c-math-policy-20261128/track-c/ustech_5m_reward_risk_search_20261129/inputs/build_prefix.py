"""Freeze the published USTech 5m as-of roster for the reward/risk search."""

from datetime import datetime, timezone
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


OUTPUT = Path(__file__).resolve().parent
TRACK = OUTPUT.parent.parent
DEEP = TRACK / "market_math_deep_20261129"
FIRST = "2018-01-01"
LAST = "2021-12-20"
OFFSETS = np.arange(5, 360, 5, dtype=np.int64)
ROWS = 69_225
KEY = ["date_id", "t"]
FEATURES = [
    "return5", "return15", "volatility30", "prior_position", "current_range_bps",
    "prior_range_bps", "spread_bps", "elapsed_sin", "elapsed_cos", "mid_decision",
]
COLUMNS = [
    "date", "date_id", "year", "t", "offset", "session_end", "feature_supported",
    "eligible", "adr", "p_move", "p_price", *FEATURES, "p_price_up_minus_down",
    "adr_issued", "forecast_valid",
]
SOURCE_SEALS = {
    "17_combinations/SOURCE_USTech.json": (
        "a78f230f0280b68b25800a880c6b2e2e01b849860f05f8ca714610da0353f635",
        ("PREFIX_USTech.parquet", "CALENDAR_USTech.csv"),
        "forward_values_joined",
    ),
    "04_remaining_adr/ISSUED_USTech_5.json": (
        "2822050ac154037ffd3859e86b645744cfed53f560cb0117563ac322234e7cbe",
        ("ISSUED_USTech_5.parquet",),
        "forward_labels_joined",
    ),
    "stack_solver_review/FORECAST_LOCK.json": (
        "f48f2ce9bb956ea213d3efb7c551cbb1b33ce08e275707b379bc68ae0e1f2352",
        ("FORECASTS.parquet",),
        "forward_label_tables_opened",
    ),
}


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def bind_sources():
    bindings = {}
    for name, (expected, files, outcomes_field) in SOURCE_SEALS.items():
        receipt = DEEP / name
        payload = receipt.read_bytes()
        assert sha256(payload).hexdigest() == expected, receipt
        record = json.loads(payload)
        assert record[outcomes_field] == 0, receipt
        bindings[receipt] = expected
        for filename in files:
            source = receipt.with_name(filename)
            bindings[source] = record["files"][filename]
    check_hashes(bindings)
    return bindings


def check_hashes(bindings):
    for path, expected in bindings.items():
        assert digest(path) == expected, path


def load_roster():
    source = DEEP / "17_combinations"
    calendar = pd.read_csv(source / "CALENDAR_USTech.csv", dtype={"session": str})
    calendar = calendar[calendar["clock_supported"] & calendar["session"].between(FIRST, LAST)]
    assert len(calendar) == 975 and calendar["date_id"].is_unique
    assert calendar["calendar_status"].eq("full_cash_market_admitted").all()
    assert calendar["ny_end"].sub(calendar["ny_start"]).eq(390).all()
    calendar = calendar.set_index("date_id")
    prefix = pd.read_parquet(
        source / "PREFIX_USTech.parquet",
        columns=["date", *KEY, "year", "feature_supported", "last_source_start_minute", *FEATURES],
        filters=[("market", "=", "USTech"), ("frame", "=", 5), ("stage", "=", "forward")],
        use_threads=False,
    ).sort_values("t", ignore_index=True)
    assert len(prefix) == ROWS and prefix["t"].is_unique
    assert prefix["last_source_start_minute"].eq(prefix["t"] - 1).all()
    assert prefix["year"].eq(prefix["date_id"].map(calendar["year"])).all()
    assert prefix["date"].eq(prefix["date_id"].map(calendar["session"])).all()
    date_as_days = pd.to_datetime(prefix["date"]).to_numpy(dtype="datetime64[D]").astype(np.int64)
    np.testing.assert_array_equal(prefix["date_id"], date_as_days)
    prefix["offset"] = prefix["t"] - prefix["date_id"].map(calendar["ny_start"])
    prefix["session_end"] = prefix["date_id"].map(calendar["ny_end"])
    scheduled = calendar.sort_values("ny_start")["ny_start"].to_numpy()[:, None] + OFFSETS
    np.testing.assert_array_equal(prefix["t"], scheduled.ravel())
    return prefix.drop(columns="last_source_start_minute")


def load_adr(prefix):
    adr = pd.read_parquet(
        DEEP / "04_remaining_adr/ISSUED_USTech_5.parquet",
        columns=["date_id", "decision_minute", "t", "side", "year", "issued", "seen", "adr"],
        use_threads=False,
    ).rename(columns={"t": "offset", "decision_minute": "t"})
    assert set(adr["side"]) == {-1, 1} and not adr.duplicated([*KEY, "side"]).any()
    assert adr["issued"].eq(adr["seen"] & adr["adr"].gt(0)).all()
    sides = [adr[adr["side"].eq(side)].drop(columns="side").set_index(KEY).sort_index() for side in (1, -1)]
    pd.testing.assert_frame_equal(*sides, check_exact=True)
    matched = sides[0].loc[pd.MultiIndex.from_frame(prefix[KEY])].reset_index()
    for name in ("date_id", "t", "year", "offset"):
        np.testing.assert_array_equal(matched[name], prefix[name])
    assert (np.isfinite(matched.loc[matched["issued"], "adr"])).all()
    return matched[["adr", "issued"]].rename(columns={"issued": "adr_issued"})


def load_forecasts(prefix):
    additive = [f"converged_additive_p{cls}" for cls in range(3)]
    price = [f"best_single_p{cls}" for cls in range(3)]
    path = DEEP / "stack_solver_review/FORECASTS.parquet"
    # The pinned artifact stores the entire stocked USTech 5m roster first.
    # Stop the batch iterator there and validate its identity before using values.
    forecasts = next(pq.ParquetFile(path).iter_batches(
        batch_size=ROWS,
        columns=["market", "scope", "frame", "stage", *KEY, "year", "feature_supported", *additive, *price],
        use_threads=False,
    )).to_pandas().sort_values("t", ignore_index=True)
    for name, expected in {"market": "USTech", "scope": "stocked", "frame": 5, "stage": "forward"}.items():
        assert forecasts[name].eq(expected).all(), name
    for name in (*KEY, "year", "feature_supported"):
        np.testing.assert_array_equal(forecasts[name], prefix[name])
    values = forecasts[[*additive, *price]].to_numpy()
    valid = np.isfinite(values).all(axis=1)
    np.testing.assert_array_equal(valid, prefix["feature_supported"])
    assert np.isnan(values[~valid]).all()
    assert ((values[valid] >= 0) & (values[valid] <= 1)).all()
    for simplex in (values[valid, :3], values[valid, 3:]):
        np.testing.assert_allclose(simplex.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    return pd.DataFrame({
        "p_move": forecasts[additive[0]] + forecasts[additive[2]],
        "p_price": forecasts[price[0]] + forecasts[price[2]],
        "p_price_up_minus_down": forecasts[price[2]] - forecasts[price[0]],
        "forecast_valid": valid,
    })


def publish():
    parquet = OUTPUT / "PREFIX.parquet"
    receipt = OUTPUT / "INPUTS.json"
    for target in (parquet, receipt):
        if target.exists():
            raise FileExistsError(target)
    code = {path: digest(path) for path in (Path(__file__).resolve(), OUTPUT / "verify_prefix.py")}
    sources = bind_sources()
    roster = load_roster()
    prefix = pd.concat([roster, load_adr(roster), load_forecasts(roster)], axis=1)
    prefix["eligible"] = prefix["adr_issued"] & prefix["forecast_valid"]
    prefix = prefix[COLUMNS]
    eligible = prefix[prefix["eligible"]]
    assert (len(eligible), eligible["date_id"].nunique()) == (65_777, 927)
    check_hashes({**sources, **code})

    buffer = BytesIO()
    prefix.to_parquet(buffer, index=False, compression="zstd")
    payload = buffer.getbuffer()
    record = {
        "market": "USTech",
        "frame_minutes": 5,
        "files": {**{path.name: sha for path, sha in code.items()}, parquet.name: sha256(payload).hexdigest()},
        "source_files": {path.relative_to(TRACK).as_posix(): sha for path, sha in sources.items()},
        "columns": COLUMNS,
        "t_unit": "absolute UTC epoch minute",
        "offset_unit": "minutes from 09:30 New York cash-session open",
        "session_end": "exclusive cash close as absolute UTC epoch minute",
        "adr": "two-sided #04 agreement on lagged ADR14 in index points",
        "eligibility": "both #04 sides issued and both #17 three-class forecasts valid",
        "p_move": "converged stocked additive p0 + p2",
        "p_price": "stocked best single p0 + p2",
        "p_price_up_minus_down": "stocked best single p2 minus p0, positive favors up",
        "probability_classes": "#17 class 0 down at least 10 bps, class 1 inside, class 2 up at least 10 bps",
        "window": {"from_inclusive": FIRST, "last_session": LAST, "reserve_from": "2022-01-01"},
        "raw_price_files_read": 0,
        "outcome_files_read": 0,
        "scheduled_rows": len(prefix),
        "scheduled_dates": int(prefix["date_id"].nunique()),
        "eligible_rows": len(eligible),
        "eligible_dates": int(eligible["date_id"].nunique()),
        "invalid_forecast_rows": int((~prefix["forecast_valid"]).sum()),
        "valid_forecast_not_adr_issued_rows": int((prefix["forecast_valid"] & ~prefix["adr_issued"]).sum()),
        "first_t": int(prefix["t"].iat[0]),
        "last_t": int(prefix["t"].iat[-1]),
        "eligible_rows_by_year": {int(year): int(rows) for year, rows in eligible.groupby("year").size().items()},
        "missing_feature_values_eligible": {name: int(eligible[name].isna().sum()) for name in FEATURES},
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    with parquet.open("xb") as target:
        target.write(payload)
    assert digest(parquet) == record["files"][parquet.name]
    with receipt.open("x", encoding="utf-8", newline="\n") as target:
        target.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"Frozen {len(prefix):,} scheduled clocks, {len(eligible):,} eligible clocks.")


if __name__ == "__main__":
    publish()
