"""Seal completed experiment 06 after the independent readback."""

import experiment as e


def main():
    receipts=("REGISTRATION.json","PRE_FIT_FIX.json","PRE_FIT_FIX_V2.json","FIT_LOCK.json",
              "FORECAST_LOCK.json","LABEL_LOCK.json","SCORE_LOCK.json","DAILY_CALL_LOCK.json","DAILY_LOCK.json")
    for receipt in receipts:
        e.verify(receipt)
    artifacts=["PROTOCOL.md","REPORT.md","REPRODUCE.md","experiment.py","market.py","physics.py",
               "staged.py","staged_v2.py","score.py","daily.py","verify.py","release.py",
               "SOLVER_AUDIT.json","TRAINING.json","FORECAST_SOURCE.json","QUOTE_REPLAY.json","VERIFICATION.json",
               "COVERAGE.csv","SCORES.csv","CALIBRATION.csv","CALIBRATION_SUMMARY.csv","COHERENCE.csv",
               "WAVE_MASK_REPLAY.csv","PAIRED_PHYSICAL.csv","PAIRED_NATIVE.csv","DAILY_SCORES.csv",
               "DAILY_TRAINING.json"]
    for basis in e.BASIS:
        artifacts.extend((f"CALLS_{basis}.parquet",f"LABELS_{basis}.parquet"))
    for market in e.m.MARKETS:
        artifacts.extend((f"FIT_{market}.joblib",f"DAILY_CALLS_{market}.parquet",f"DAILY_LABELS_{market}.parquet"))
    e.seal("DELIVERY.json",[*receipts,*artifacts],experiment=6,status="completed_development",threads=1,
           train_cutoff_exclusive="2016-12-19",rehearsal_cutoff_exclusive="2017-12-18",
           development_through="2021-12-20",reserve_start="2022-01-01")
    print(e.sha(e.ROOT/"DELIVERY.json"))


if __name__=="__main__":
    main()
