"""Reproduce the fixed GBPUSD calls from calendar and forecast projections only."""

from datetime import date, datetime, time, timedelta, timezone
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
LANE = HERE.parent.parent
TRANSFER = LANE / "market_math_deep_20261129/16_transfer"
CALENDAR = LANE / "adr_leg_experiment_20261129_r2"
FRAMEWORK = Path("H:/FX-Index-Research")
BARS = FRAMEWORK / "data/derived/shopster/shopster-paired-m1-development-20261122/bars-GBPUSD.parquet"
NY = ZoneInfo("America/New_York")
UTC = timezone.utc
SEED = 291129
START = date(2018, 1, 1)
LAST = date(2021, 12, 20)
MODELS = {"candidate": "up__hold_clock", "price": "up__price", "seasonal": "up__seasonal"}
REHEARSAL_FILE = "CALL_READBACK.json"
CALLS_FILE = "REBUILT_CALLS.parquet"


def utc_minute(day):
    return int(datetime.combine(day, time(), UTC).timestamp()) // 60


def stamp(minute):
    return datetime.fromtimestamp(int(minute) * 60, UTC).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def save_bytes(path, data):
    if path.exists():
        assert path.read_bytes() == data, path
    else:
        with path.open("xb") as stream:
            stream.write(data)


def save_json(path, obj):
    save_bytes(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def save_frame(path, frame):
    contents = BytesIO()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), contents, compression="zstd")
    save_bytes(path, contents.getvalue())


def timestamp_rank(minute):
    mask = (1 << 64) - 1
    state = (int(minute) + SEED + 0x9E3779B97F4A7C15) & mask
    state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
    state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & mask
    return state ^ (state >> 31)


def reconstruct():
    files = {}
    calendar_path = CALENDAR / "SESSIONS_GBPUSD.parquet"
    calendar_seal = CALENDAR / "DELIVERY.json"
    forecast_path = TRANSFER / "CALLS_GBPUSD_3.parquet"
    forecast_seal = TRANSFER / "FORECAST_LOCK.json"
    prefix_path = TRANSFER / "PREFIX_GBPUSD_3.parquet"
    prefix_seal = TRANSFER / "SOURCE_GBPUSD.json"
    forecast_record = read_json(forecast_seal)
    assert forecast_record["forward_targets_joined"] == 0
    for path, seal in [(calendar_path, calendar_seal), (forecast_path, forecast_seal), (prefix_path, prefix_seal)]:
        data = digest(path)
        assert data == read_json(seal)["files"][path.name], path
        files[str(path)] = data
        files[str(seal)] = digest(seal)

    columns = ["session", "date_id", "year", "open_minute", "close_minute", "flatten_minute", "admitted", "calendar_status"]
    cal = pd.read_parquet(calendar_path, columns=columns).sort_values("session", ignore_index=True)
    considered = cal.loc[(cal.year >= 2017) & (cal.session <= LAST.isoformat())]
    assert considered.date_id.is_unique
    scheduled = []
    for sess in considered.itertuples(index=False):
        close_date = date.fromisoformat(sess.session)
        assert sess.date_id == (close_date - date(1970, 1, 1)).days
        assert sess.year == close_date.year and close_date.weekday() < 5
        expected_open = datetime.combine(close_date - timedelta(days=1), time(17), NY)
        expected_close = datetime.combine(close_date, time(17), NY)
        assert (sess.open_minute, sess.close_minute) == (
            int(expected_open.timestamp()) // 60, int(expected_close.timestamp()) // 60,
        )
        assert sess.flatten_minute == sess.close_minute - 1
        if not sess.admitted:
            continue
        elapsed = np.arange(3, sess.close_minute - sess.open_minute - 29, 3)
        t = sess.open_minute + elapsed
        scheduled.append(pd.DataFrame({
            "t": t, "u": t + 30, "date_id": sess.date_id, "session": sess.session, "year": sess.year,
            "open_minute": sess.open_minute, "close_minute": sess.close_minute, "session_elapsed": elapsed,
        }))
    grid = pd.concat(scheduled, ignore_index=True)
    rehearsal_start = utc_minute(date(2017, 1, 1))
    rehearsal_stop = utc_minute(date(2017, 12, 17))
    forward_start = utc_minute(START)
    keep = ((grid.t >= rehearsal_start) & (grid.t < forward_start) & (grid.u < rehearsal_stop)) | (grid.t >= forward_start)
    grid = grid.loc[keep].reset_index(drop=True)
    assert grid.t.is_unique and grid.t.is_monotonic_increasing

    keys = ["t", "u", "date_id", "session_elapsed"]
    forecast = pd.read_parquet(forecast_path, columns=[*keys, "complete", "higher_t", *MODELS.values()])
    prefix = pd.read_parquet(prefix_path, columns=[*keys, "complete", "higher_t"])
    pd.testing.assert_frame_equal(forecast[keys], grid[keys], check_dtype=False)
    pd.testing.assert_frame_equal(
        forecast[[*keys, "complete", "higher_t"]],
        prefix.set_index("t").loc[grid.t].reset_index()[[*keys, "complete", "higher_t"]],
        check_dtype=False,
    )
    assert ((forecast.higher_t < 0) | (forecast.higher_t <= forecast.t)).all()
    grid["in_session"] = grid.t.add(31).lt(grid.close_minute)
    probabilities = forecast[list(MODELS.values())].to_numpy(dtype=np.float64)
    finite = np.isfinite(probabilities)
    assert np.all((probabilities[finite] >= 0) & (probabilities[finite] <= 1))
    grid["common"] = finite.all(axis=1)
    assert (grid.common == forecast.complete).all()
    grid["eligible"] = grid.common & grid.in_session
    train = (grid.year == 2017) & grid.eligible
    budget = (int(train.sum()) + 9) // 10
    assert budget == 10918
    t = grid.t.to_numpy()
    order_token = np.fromiter(map(timestamp_rank, t), dtype=np.uint64, count=len(t))
    parameters = {}
    for index, arm in enumerate(MODELS):
        probability = probabilities[:, index]
        dist = np.abs(probability - 0.5)
        train_ix = np.flatnonzero(train)
        ordered = sorted(train_ix, key=lambda i: (dist[i], int(order_token[i]), t[i]), reverse=True)
        pivot = ordered[budget - 1]
        confidence, token, clock = dist[pivot], order_token[pivot], t[pivot]
        tie_accepted = (order_token > token) | ((order_token == token) & (t >= clock))
        qualifies = (dist > confidence) | ((dist == confidence) & tie_accepted)
        sign = (probability > 0.5).astype(np.int8) - (probability < 0.5).astype(np.int8)
        grid[arm + "_sign"] = np.where(grid.common, sign, 0).astype(np.int8)
        grid[arm + "_side"] = np.where(grid.eligible & qualifies, sign, 0).astype(np.int8)
        assert set(np.flatnonzero(train & grid[arm + "_side"].ne(0))) == set(ordered[:budget])
        parameters[arm] = {
            "confidence": float(confidence), "rank": int(token), "t": int(clock), "t_utc": stamp(clock),
            "strictly_above": int(np.count_nonzero(train & (dist > confidence))),
            "equal_confidence": int(np.count_nonzero(train & (dist == confidence))),
            "equal_confidence_admitted": int(np.count_nonzero(train & (dist == confidence) & qualifies)),
            "rehearsal_active": int(np.count_nonzero(train & grid[arm + "_side"].ne(0))),
        }

    bars = pq.ParquetFile(BARS)
    time_col = bars.schema.names.index("minute_ms")
    reserve = utc_minute(date(2022, 1, 1)) * 60000
    cutoff = utc_minute(LAST + timedelta(days=1)) * 60000
    bands = {}
    for index in range(bars.num_row_groups):
        stats = bars.metadata.row_group(index).column(time_col).statistics
        assert stats is not None and stats.has_min_max
        bands[index] = (int(stats.min), int(stats.max))
    overlapping = {
        i: (low, high) for i, (low, high) in bands.items()
        if high >= forward_start * 60000 and low < cutoff
    }
    admitted = [i for i, (_, high) in overlapping.items() if high < reserve]
    held = [i for i in overlapping if i not in admitted]
    assert admitted == list(range(170, 326)) and held == [326]
    years = {}
    for year, rows in grid.groupby("year"):
        years[str(year)] = {
            "sessions": int(rows.session.nunique()), "scheduled_clocks": len(rows),
            "first_session": rows.session.iloc[0], "last_session": rows.session.iloc[-1],
            "first_t_utc": stamp(rows.t.iloc[0]), "last_t_utc": stamp(rows.t.iloc[-1]),
            "latest_original_label_maturity_utc": stamp(rows.u.max()),
            "calendar_eligible_execution": int(rows.in_session.sum()),
            "all_calls_available": int(rows.common.sum()),
            "all_calls_available_and_inside": int(rows.eligible.sum()),
            "call_intentions": {
                arm: {
                    "short": int(rows[arm + "_side"].eq(-1).sum()),
                    "long": int(rows[arm + "_side"].eq(1).sum()),
                } for arm in MODELS
            },
        }
    return grid, {
        "files": files, "cutoff_budget": budget, "cutoffs": parameters, "by_year": years,
        "calendar_exceptions": considered.loc[~considered.admitted, ["session", "calendar_status"]].to_dict("records"),
        "bars_metadata_only": {
            "file": str(BARS), "total_groups": bars.num_row_groups,
            "potential_development_groups_below_reserve": admitted,
            "last_whole_group": {"index": admitted[-1], "max_utc": stamp(bands[admitted[-1]][1] // 60000)},
            "mixed_groups_held_out": {
                str(i): {"min_utc": stamp(bands[i][0] // 60000), "max_utc": stamp(bands[i][1] // 60000)}
                for i in held
            },
        },
        "forward_quote_bodies_read": 0,
        "forward_target_or_payoff_bodies_read": 0,
        "reserve_observations_decoded": 0,
    }


def main():
    calls, receipt = reconstruct()
    save_frame(HERE / CALLS_FILE, calls)
    receipt["independent_calls_sha256"] = digest(HERE / CALLS_FILE)
    receipt["verification_code_sha256"] = digest(Path(__file__))
    save_json(HERE / REHEARSAL_FILE, receipt)
    print(json.dumps({"cutoffs": receipt["cutoffs"], "by_year": receipt["by_year"]}, indent=2))


if __name__ == "__main__":
    main()
