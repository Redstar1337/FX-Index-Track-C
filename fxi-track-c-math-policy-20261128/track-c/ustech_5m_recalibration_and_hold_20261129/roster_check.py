"""Verify the issued clocks and the common holding-time schedule without outcomes."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "ustech_5m_discrete_taylor_nomination_20261129"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    lock = json.loads((HERE / "DESIGN_LOCK.json").read_bytes())
    assert digest(HERE / "PROTOCOL.md") == lock["files"]["PROTOCOL.md"]
    receipt = PARENT / "DELIVERY.json"
    assert digest(receipt) == lock["inputs"][str(receipt)]
    originals = json.loads(receipt.read_bytes())["files"]
    for name in ["PREFIX.parquet", "FORECASTS.parquet"]:
        assert digest(PARENT / name) == originals[name]
    prefix = pd.read_parquet(
        PARENT / "PREFIX.parquet",
        columns=["t", "date_id", "year", "offset", "last_source_start_minute", "eligible", "side", "log_vol"],
        filters=[("year", ">=", 2018), ("year", "<=", 2021)],
    )
    clocks = pd.read_parquet(
        PARENT / "FORECASTS.parquet",
        columns=["t", "date_id", "date", "year", "session_end", "eligible", "side", "C_flag"],
    )
    keys = ["t", "date_id", "year", "eligible", "side"]
    frame = clocks.merge(prefix, on=keys, how="outer", indicator=True, validate="one_to_one")
    assert (frame["_merge"] == "both").all()
    assert frame.date.max() == "2021-12-20" and frame.year.min() == 2018
    assert frame.t.is_unique and (frame.last_source_start_minute == frame.t - 1).all()
    assert (frame.t - frame.offset + 390 == frame.session_end).all()
    assert frame.groupby("date").t.size().eq(71).all()
    assert not (frame.C_flag & ~frame.eligible).any()
    frame["common"] = frame.t + 91 < frame.session_end
    assert frame.groupby("date").common.sum().eq(59).all()
    assert np.array_equal(frame.common, frame.offset.between(5, 295))
    issues = []
    for year, group in frame.groupby("year", sort=True):
        common = group[group.common & group.eligible & group.side.ne(0)]
        flags = common[common.C_flag]
        issues.append({
            "year": int(year),
            "role": "first earlier reference" if year == 2018 else "development evaluation",
            "scheduled_dates": int(group.date.nunique()),
            "all_scheduled_clocks": len(group),
            "all_issued_move_forecasts": int(group.eligible.sum()),
            "dates_with_an_issued_forecast": int(group.loc[group.eligible, "date"].nunique()),
            "scheduled_both_horizons": int(group.common.sum()),
            "common_eligible_nonzero_side": len(common),
            "common_without_finite_volatility": int((~np.isfinite(common.log_vol)).sum()),
            "original_taylor_common_flags": len(flags),
            "long_flags": int(flags.side.gt(0).sum()),
            "short_flags": int(flags.side.lt(0).sum()),
        })
    release = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "design_lock_sha256": digest(HERE / "DESIGN_LOCK.json"),
        "source_sha256": {n: originals[n] for n in ["PREFIX.parquet", "FORECASTS.parquet"]},
        "script_sha256": digest(Path(__file__)),
        "years": issues,
        "outcome_columns_read": [],
    }
    with (HERE / "ROSTER_CHECK.json").open("x", encoding="utf-8") as stream:
        json.dump(release, stream, indent=2)
        stream.write("\n")
    for row in issues:
        print(row["year"], row["scheduled_dates"], row["all_issued_move_forecasts"],
              row["common_eligible_nonzero_side"], row["original_taylor_common_flags"])


if __name__ == "__main__":
    main()
