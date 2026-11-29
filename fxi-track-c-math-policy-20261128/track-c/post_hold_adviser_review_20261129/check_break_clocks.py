"""Check exact pre-2022 time-key and forecast availability without trade outcomes."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
WATCH = LANE / "adr_leg_experiment_20261129_r2/CALL_USTech_5.parquet"
SCORES = LANE / "market_math_deep_20261129/stack_solver_review/FORECASTS.parquet"


def verify(path, expected):
    table = pq.ParquetFile(path)
    axis = table.schema.names.index("year")
    assert all(table.metadata.row_group(i).column(axis).statistics.max <= 2021 for i in range(table.num_row_groups))
    with path.open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == expected


def main():
    watch_hash = "9cae9a74e1a7286ca11b13f7c1864b9b31223f19f67fc514e64b12fdf25f744e"
    score_hash = "89348acc990b908fa11c8da4c3b7ef92f1159131a4c6149c69881234230bd7bc"
    verify(WATCH, watch_hash)
    verify(SCORES, score_hash)
    watch = pd.read_parquet(WATCH, columns=["pid", "decision", "date_id", "year"], filters=[("year", ">=", 2018)])
    scores = pd.read_parquet(SCORES, columns=["t", "date_id", "year", "feature_supported", "converged_additive_p0", "converged_additive_p2"],
                             filters=[("market", "==", "USTech"), ("frame", "==", 5), ("scope", "==", "stocked")])
    assert len(watch) == 4148 and len(scores) == 69225 and scores.t.is_unique
    joined = watch.merge(scores, how="left", left_on=["date_id", "year", "decision"], right_on=["date_id", "year", "t"],
                         indicator=True, validate="many_to_one")
    bounds = scores.groupby("date_id").t.agg(["min", "max"])
    joined = joined.join(bounds, on="date_id", validate="many_to_one")
    assert joined["max"].notna().all()
    def coverage(g):
        exact = g["_merge"].eq("both")
        finite = exact & g.feature_supported.eq(True) & np.isfinite(g.converged_additive_p0 + g.converged_additive_p2)
        return {"watch_records":len(g), "exact_decision_stamp":int(exact.sum()), "with_issued_score":int(finite.sum()),
                "exact_stamp_without_supported_score":int((exact & ~finite).sum()),
                "before_first_forecast":int(g.decision.lt(g["min"]).sum()),
                "after_last_forecast":int(g.decision.gt(g["max"]).sum())}
    out = {"utc":datetime.now(timezone.utc).isoformat(), "sources":{WATCH.name:watch_hash, SCORES.name:score_hash},
           "all":coverage(joined), "by_year":{str(year):coverage(g) for year,g in joined.groupby("year")},
           "no_labels_or_returns_joined":True, "forward_dates_reused":"2018 through 20 December 2021"}
    with (HERE / "BREAK_CLOCK_SUPPORT.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out["all"]))


if __name__ == "__main__":
    main()
