"""Read back physical clocks, label identity, fit cutoffs and paired loss from persisted files."""

from build_transfer import (
    CUT_2016, DAILY, FRAMES, HEADS, MARKETS, ROOT, START_2018, STOP, hash_file, read_json, seal, verify, write_json, write_table,
)
from fit_transfer import call_file, label_position
from pathlib import Path
import numpy as np
import pandas as pd
import subprocess


def independent_frame(market, width, base_label, score, contrasts, identity, synchronous):
    calls = pd.read_parquet(ROOT / call_file(market, width), use_threads=False, columns=[
        "t", "u", "date_id", "complete", "higher_t", "common_clock_scheduled", "common_clock_observed",
        "same_market_pair_tu_scheduled", "same_market_pair_tu_observed", "up__native", "abs10__native",
        "up__pool_full", "abs10__pool_full",
    ])
    g = calls.loc[calls.t.ge(START_2018)]
    assert g.t.is_monotonic_increasing and g.t.is_unique and (g.t.lt(STOP)).all() and (g.u.lt(STOP)).all()
    assert (g.higher_t.le(g.t)).all()
    assert g.loc[~g.complete, ["up__native", "abs10__native"]].isna().all().all()
    ix, match = label_position(base_label.t.to_numpy(), g.t.to_numpy())
    assert match.all() and (base_label.u.to_numpy()[ix] == g.u.to_numpy()).all()
    if width == DAILY:
        assert (g.u.eq(-1) | g.u.gt(g.t)).all()
    else:
        assert g.u.sub(g.t).eq(30).all()
    table = score.query("market == @market and frame_min == @width and phase == 'forward' and scope == 'all' and year == 'period'")
    delta = contrasts.query(
        "market == @market and frame_min == @width and phase == 'forward' and scope == 'all' "
        "and test == 'pool_full' and control == 'native' and assignment == 'resolved'"
    )
    for head in HEADS:
        expected = table.loc[table["head"].eq(head) & table.arm.eq("native")].iloc[0]
        y = base_label[head].to_numpy()[ix].astype(float)
        p = g[f"{head}__native"].to_numpy(float)
        q = g[f"{head}__pool_full"].to_numpy(float)
        accepted = np.isfinite(y) & np.isfinite(p)
        sessions = g.date_id.to_numpy()
        own = pd.Series((p[accepted] - y[accepted]) ** 2, index=sessions[accepted]).groupby(level=0).mean()
        np.testing.assert_allclose(own.mean(), expected.brier, rtol=1e-10, atol=1e-11)
        assert int(accepted.sum()) == expected.known and len(own) == expected.graded_days
        common = accepted & np.isfinite(q)
        loss_gain = (p[common] - y[common]) ** 2 - (q[common] - y[common]) ** 2
        paired = pd.Series(loss_gain, index=sessions[common]).groupby(level=0).mean()
        ref = delta.loc[delta["head"].eq(head)].iloc[0]
        np.testing.assert_allclose(paired.mean(), ref.gain, rtol=1e-10, atol=1e-11)
        assert int(common.sum()) == ref.paired_graded and len(paired) == ref.days
    if width != DAILY:
        identity.append({"frame": width, "timestamps": g.t.to_numpy(), "targets_known": int(np.isfinite(base_label.up.to_numpy()[ix]).sum())})
    forward_known = np.isfinite(base_label.up.to_numpy()[ix]) & g.complete.to_numpy()
    terms = g.u.to_numpy() > g.t.to_numpy()
    pairs = 100_000_000 * g.t.to_numpy() + g.u.to_numpy()
    synchronous[width][market] = {"calendar": pairs[terms], "resolved": pairs[terms & forward_known]}
    return len(g)


def check_archived_indicator_code():
    base = "H:/FX-Index-Research"
    source_revision = "10e4cf1c032222a519db8f633043fbed235f8baf"
    results = {}
    for name in ("fx_index/fast_trend_sweep.py", "fx_index/shopster_stochastic_completion.py"):
        committed = subprocess.check_output(["git", "-C", base, "show", f"{source_revision}:{name}"])
        p = Path(base) / name
        assert committed.replace(b"\r\n", b"\n") == p.read_bytes().replace(b"\r\n", b"\n")
        results[name] = hash_file(p)
    return results


def run():
    for receipt in ("REGISTRATION.json", "FIT_REGISTRATION.json", "SCORE_REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json"):
        verify(receipt)
    verified_code = check_archived_indicator_code()
    training = pd.read_csv(ROOT / "TRAINING.csv")
    assert training["last_maturity_minute"].dropna().lt(CUT_2016).all()
    assert (training.loc[training["up_fit"] & training["abs10_fit"], ["rows", "dates"]] >= [100, 60]).all().all()
    score = pd.read_csv(ROOT / "SCORES.csv", dtype={"year": str})
    contrasts = pd.read_csv(ROOT / "PAIRED_BRIER.csv")
    coverage = pd.read_csv(ROOT / "TARGET_IDENTITY.csv")
    total = 0
    covered_cells = 0
    synchronous = {frame: {} for frame in FRAMES}
    for market in MARKETS:
        proof = read_json(ROOT / f"SOURCE_{market}.json")["safe_tape"]
        assert pd.Timestamp(proof["latest_decoded_normalized_minute"]) < pd.Timestamp("2022-01-01", tz="UTC")
        assert pd.Timestamp(proof["last_analysis_minute"]) < pd.Timestamp("2021-12-21", tz="UTC")
        label = {w: pd.read_parquet(ROOT / f"FORWARD_LABELS_{market}_{w}.parquet", use_threads=False) for w in (1, DAILY)}
        assert all(f.t.is_unique and f.t.is_monotonic_increasing for f in label.values())
        keys = []
        for width in FRAMES:
            total += independent_frame(market, width, label[DAILY if width == DAILY else 1], score, contrasts, keys, synchronous)
            covered_cells += 1
        for instrument in ("declared_intraday", "with_held_10m"):
            a = [k for k in keys if instrument == "with_held_10m" or k["frame"] != 10]
            union = np.unique(np.concatenate([k["timestamps"] for k in a]))
            expected = coverage.loc[coverage.market.eq(market) & coverage.scope.eq(instrument)].iloc[0]
            assert len(union) == expected.distinct_physical_targets
            assert sum(len(k["timestamps"]) for k in a) - len(union) == expected.redundant_clock_targets
    counts = {
        "forward_clock_rows_including_held_10m": total,
        "market_clock_cells_verified": covered_cells,
        "independent_native_and_pool_brier_recomputations": covered_cells * len(HEADS) * 2,
        "chronological_training_maturity_checked": len(training),
        "archive_indicator_sha256": verified_code,
        "reserve_rows_in_scores": 0,
    }
    records = []
    for width, universe in synchronous.items():
        for markets in (MARKETS[:2], MARKETS[2:], MARKETS):
            for mask in ("calendar", "resolved"):
                common = universe[markets[0]][mask]
                for market in markets[1:]:
                    common = np.intersect1d(common, universe[market][mask], assume_unique=True)
                records.append({
                    "frame_min": width, "scope": "+".join(markets), "support": mask,
                    "common_exact_decision_and_maturity_pairs": len(common),
                    "status": "supported" if len(common) else "no_exact_timestamp_pairs",
                })
    write_table("SYNCHRONOUS_COVERAGE.csv", pd.DataFrame(records))
    write_json("VERIFICATION.json", counts)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "delivery":
        report = ROOT / "REPORT.md"
        assert report.exists() and (ROOT / "VERIFICATION.json").exists()
        verify("SCORE_LOCK.json")
        verify("BASELINE_CHECK.json")
        files = ("PROTOCOL.md", "build_transfer.py", "fit_transfer.py", "score_transfer.py", "verify_transfer.py",
                 "baseline_checks.py", "BASELINE_CHECK.json", "DIRECT_BASELINES.csv",
                 "REGISTRATION.json", "FIT_REGISTRATION.json", "SCORE_REGISTRATION.json", "FORECAST_LOCK.json", "SCORE_LOCK.json",
                 "REHEARSAL_SELECTION.csv", "TRAINING.csv", "SELECTION.json", "MODELS.joblib", "COVERAGE.csv", "SCORES.csv",
                 "PAIRED_BRIER.csv", "PAIRED_LOG_LOSS_AND_IDENTITY.csv", "TARGET_IDENTITY.csv", "DAILY_LINKS.csv", "DAY_SCORES.parquet",
                 "SYNCHRONOUS_COVERAGE.csv",
                 "TRACES.json", "VERIFICATION.json", "REPORT.md")
        seal("DELIVERY.json", files, experiment_id=16, evaluated_market_clock_cells=40, reserve_used=False,
             evidence_state="completed_reused_development",
             first_preparation_attempt={"receipt_sha256": hash_file(ROOT / "ATTEMPT0/REGISTRATION.json"),
                                        "reason": "Pandas rejected the datetime unit min before any panel files existed"})
    else:
        run()
