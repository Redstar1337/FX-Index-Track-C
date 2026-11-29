"""Bind the verified original #7 evidence in one create-once receipt."""

import run as r


def main():
    for name in ("REGISTRATION", "FIT_LOCK", "ISSUE_REPAIR", "FORECAST_LOCK", "LABEL_LOCK", "SCORE_LOCK"):
        r.verify(f"{name}.json")
    included = (
        "PROTOCOL.md", "REPORT.md", "REPRODUCE.md", "run.py", "issue.py", "score.py", "verify.py",
        "prefix_audit.py", "release.py", "REGISTRATION.json", "FIT_LOCK.json", "TRAINING.json",
        "ISSUE_REPAIR.json", "FORECAST_LOCK.json", "LABEL_LOCK.json", "SCORE_LOCK.json", "SOURCE_TRACE.json",
        "INDICATOR_PREFIX.json", "VERIFICATION.json", "DUPLICATE_CLOCKS.csv", "COVERAGE.csv", "SCORECARD.csv",
        "CALIBRATION.csv", "CALIBRATION_SUMMARY.csv", "PAIRED_TIMING.csv", "ECONOMICS.csv", "PAIRED_ECONOMICS.csv",
    )
    detailed = []
    for m in r.MARKETS:
        detailed.extend(f"{stem}_{m}.parquet" for stem in ("GATE_CALLS", "GATE_LABELS", "GATE_BOOK",
                        "CALLS", "LABELS", "BOOK", "EXPIRY_gate", "EXPIRY_forward"))
        detailed.append(f"MODELS_{m}.joblib")
    r.seal("DELIVERY.json", [*included, *detailed], experiment=7, status="completed_development",
           earlier_fit_cutoff_exclusive="2016-12-19", rehearsal_cutoff_exclusive="2017-12-18",
           development_through="2021-12-20", reserve_start="2022-01-01", market_threads=1)
    print(r.sha(r.ROOT / "DELIVERY.json"))


if __name__ == "__main__":
    main()
