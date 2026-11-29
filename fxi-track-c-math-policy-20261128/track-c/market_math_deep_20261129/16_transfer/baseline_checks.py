"""Direct price and seasonal comparisons on the same frozen rows."""

from build_transfer import ROOT, c, seal, verify, write_table
import numpy as np
import pandas as pd

ARMS = ("native", "higher", "elapsed", "clock_zero", "market_zero", "pool_full", "pool_size", "hold_market", "hold_clock")
CONTROLS = ("price", "seasonal")


def run():
    verify("SCORE_LOCK.json")
    f = pd.read_parquet(ROOT / "DAY_SCORES.parquet", filters=[("phase", "==", "forward"), ("scope", "==", "all")],
                        use_threads=False)
    checks, series = [], []
    for (market, frame, head), g in f.groupby(["market", "frame_min", "head"], sort=True):
        brier = g.pivot(index="date_id", columns="arm", values="brier")
        nll = g.pivot(index="date_id", columns="arm", values="log_loss")
        counts = g.pivot(index="date_id", columns="arm", values="rows")
        events = g.pivot(index="date_id", columns="arm", values="event_rate")
        probabilities = g.pivot(index="date_id", columns="arm", values="mean_probability")
        for test in ARMS:
            if test not in brier or (test == "hold_clock" and frame == 10):
                continue
            for control in CONTROLS:
                if control not in brier:
                    continue
                used = brier[test].notna() & brier[control].notna()
                assert (counts.loc[used, test] == counts.loc[used, control]).all()
                np.testing.assert_allclose(events.loc[used, test], events.loc[used, control], rtol=0, atol=0)
                checks.append({
                    "market": market, "frame_min": frame, "head": head, "test": test, "control": control,
                    "paired_graded": int(counts.loc[used, test].sum()),
                    "test_brier": brier.loc[used, test].mean(), "control_brier": brier.loc[used, control].mean(),
                    "test_calibration_gap": (probabilities.loc[used, test] - events.loc[used, test]).mean(),
                    "control_calibration_gap": (probabilities.loc[used, control] - events.loc[used, control]).mean(),
                    "log_loss_gain": (nll.loc[used, control] - nll.loc[used, test]).mean(),
                })
                series.append(brier.loc[used, control] - brier.loc[used, test])
    write_table("DIRECT_BASELINES.csv", c.interval_table(checks, series, "forward"))
    seal("BASELINE_CHECK.json", ("baseline_checks.py", "DIRECT_BASELINES.csv", "SCORE_LOCK.json"),
         diagnostic="same frozen models, separate simultaneous contrast family",
         arm_row_weights="session equal on identical scored observations")


if __name__ == "__main__":
    run()
