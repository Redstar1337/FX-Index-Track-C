"""Bind the complete finite market transfer evidence."""

import study as s
import verify


def main():
    receipts=[x+".json" for x in verify.STAGES]
    for n in receipts:
        s.verify(n)
    names=["PROTOCOL.md","REPORT.md","REPRODUCE.md","finite.py","study.py","score.py","verify.py","release.py",
           "OWNER_SOURCES.json","VERIFICATION.json","COVERAGE.csv","FORECAST_SCORES.csv","RELIABILITY.csv",
           "CALIBRATION.csv","ACTIVATIONS.csv","PAIRED_FORECAST.csv","ECONOMICS.csv","PAIRED_ECONOMICS.csv"]
    for m in s.MARKETS:
        names.extend([f"MODEL_{m}.joblib",f"TRAINING_{m}.json",f"SCREEN_{m}.json",
                      *[f"{x}_{m}.parquet" for x in ("GATE_CALLS","GATE_LABELS","CALLS","LABELS","BOOK")]])
    s.seal("DELIVERY.json",[*receipts,*names],experiment=15,status="completed_development",threads=1,
           tests_are_setup_free=True,cutoff="2021-12-20",reserve_start="2022-01-01")
    print(s.digest(s.ROOT/"DELIVERY.json"))


if __name__=="__main__":
    main()
