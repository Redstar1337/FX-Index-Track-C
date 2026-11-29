"""Independent score readback using the two constituent pinball losses."""
import range_inputs as s
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def identity(y, lo, hi):
    below = y - lo
    above = y - hi
    return 10. * (np.maximum(.1 * below, -.9 * below) + np.maximum(.9 * above, -.1 * above))


def readback():
    names = ["DESIGN_SEAL.json", "SCORER_SEAL.json", "FORECAST_LOCK.json", "SCORE_SEAL.json"]
    receipts = [s.verify(name) for name in names]
    assert [r["utc"] for r in receipts] == sorted(r["utc"] for r in receipts)
    assert receipts[2]["forward_labels_joined"] == 0
    assert receipts[3]["forecast_lock_sha256"] == s.digest(s.ROOT / "FORECAST_LOCK.json")
    proofs = s.load(s.ROOT / "VERIFICATION.json")
    summary = pd.read_csv(s.ROOT / "PAIRED.csv")
    totals = [0, 0]
    cases = []
    for p in sorted(s.ROOT.glob("CALL_*.parquet")):
        y = s.pq.read_table(s.ROOT / p.name.replace("CALL_", "LABEL_"), use_threads=False).to_pandas()
        rows = s.pq.read_table(p, use_threads=False).to_pandas()
        keys = ["market", "frame", "target", "decision", "maturity", "day"]
        pd.testing.assert_frame_equal(rows[keys], y[keys])
        assert len(rows) == rows.decision.nunique()
        assert (rows.decision < rows.maturity).all() and (rows.maturity < s.old.END).all()
        if rows.frame.iat[0] in ("5m", "15m"):
            assert (rows.maturity == rows.decision + 15).all()
        fit = s.load(s.ROOT / p.name.replace("CALL_", "TRAIN_").replace(".parquet", ".json"))
        assert fit["fit"]["last_maturity"] is None or fit["fit"]["last_maturity"] < s.old.FIT_CUT
        assert fit["cal"]["last_maturity"] is None or fit["cal"]["last_maturity"] < s.old.CAL_CUT
        for arm in ("clock", "trailing", "ewma", "har", "har_context", "tree", "tree_context", "tree_path"):
            q = rows[[f"{arm}_{k}" for k in s.QUANTILES]].to_numpy(dtype=float)
            assert ((q >= 0) | ~np.isfinite(q)).all()
            complete = np.isfinite(q).all(axis=1)
            assert (np.diff(q[complete], axis=1) >= 0).all()
        known = y.y.notna() & rows.tree_context_p90.notna() & rows.trailing_p90.notna()
        b = rows.loc[known]
        yt = y.y.loc[known].to_numpy()
        def arm_loss(arm):
            return identity(yt, b[f"{arm}_p10"].to_numpy(dtype=float), b[f"{arm}_p90"].to_numpy(dtype=float))
        g = pd.Series(arm_loss("trailing") - arm_loss("tree_context"), index=b.day).groupby(level=0).mean()
        w = summary[(summary.market == rows.market.iat[0]) & (summary.frame == rows.frame.iat[0])
                    & (summary.target == rows.target.iat[0]) & (summary.population == "available")
                    & (summary.period == "all") & (summary.test == "tree_context") & (summary.control == "trailing")]
        assert len(w) == 1
        np.testing.assert_allclose(g.mean(), w.gain.iat[0], rtol=1e-10, atol=1e-8)
        totals[0] += len(rows)
        totals[1] += int(y.y.notna().sum())
        cases.append(p.stem.replace("CALL_", ""))
    assert totals == [proofs["forecasts"], proofs["known_targets"]] and len(cases) == proofs["cells"]
    traces = s.load(s.ROOT / "PREFIX_TRACERS.json")
    intraday = [row for row in traces if "frame" in row]
    assert len(intraday) == 8
    for sample in intraday:
        assert sample["archive_exact_close"] and sample["latest_raw_price_minute"] == sample["decision"] - 1
        assert sample["source_receipt"]["latest_decoded_normalized_minute"][:10] < "2022-01-01"
    result = {"status": "PASS", "sealed_receipts_checked": len(names), "recomputed_formula_points": len(cases),
              "intraday_clock_traces": len(intraday), "daily_weekly_close_traces": len(traces) - len(intraday),
              "forecast_rows": totals[0], "target_rows": totals[1]}
    path = s.ROOT / "INDEPENDENT_READBACK.json"
    if path.exists():
        assert s.load(path) == result
    else:
        s.save(path, result)
    print(result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        readback()
