"""Seal the complete supervised native engine packet."""

import pre as p
import verify


def main():
    stage_files=[x+".json" for x in verify.STAGES]
    for n in stage_files:
        p.verify(n)
    files=["PROTOCOL.md","REPORT.md","REPRODUCE.md","pre.py","native.py","worker.py","study.py","watch.py",
           "score.py","verify.py","release.py","ROSTER.parquet","PREFIXES.jsonl","TAPE_SOURCE.json",
           "NATIVE_RESULTS.jsonl","FIT_LABELS.parquet","MODELS.joblib","TRAINING.json","CALLS.parquet",
           "STATES.parquet","LABELS.parquet","QUOTE_TRACE.json","APPEND_PREFIXES.jsonl","APPEND_RESULTS.jsonl",
           "ACTIVE_WATCHES.csv","LEVEL_TOUCHES.csv","GUIDE_TRANSITIONS.csv","VERIFICATION.json","FIT_COVERAGE.csv",
           "SCORES.csv","PAIRED.csv","COVERAGE.csv","BOOK.parquet","ECONOMICS.csv","PAIRED_BOOK.csv",
           "LEFT36_SCORES.csv","LEFT36_STATES.csv"]
    p.seal("DELIVERY.json",[*stage_files,*files],experiment=11,status="completed_development",
           source="f8013913a5e61c3895dd79706a03f0c01aa1365d",reserve_start="2022-01-01",
           latest_development_date="2021-12-20",native_max_children=3,native_worker_threads=1)
    print(p.digest(p.ROOT/"DELIVERY.json"))


if __name__=="__main__":
    main()
