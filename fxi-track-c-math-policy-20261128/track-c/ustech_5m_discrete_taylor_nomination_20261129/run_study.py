"""Verify the delivery or replay the registered study in a fresh sibling evidence directory."""
from common import *
from pathlib import Path
import re
import subprocess
import sys

LOCKS=["DESIGN_LOCK.json","PREFIX_LOCK.json","METHOD_LOCK.json","TRAIN_LABEL_LOCK.json","FORECAST_LOCK.json",
       "SCORER_LOCK.json","FORWARD_LABEL_LOCK.json","RESULTS_LOCK.json","VERIFICATION.json","CALIBRATION_READBACK.json"]


def final_manifest():
    locks=[verify(k) for k in LOCKS]
    recorded=[datetime.fromisoformat(v["utc"]) for v in locks]
    assert all(a<b for a,b in zip(recorded,recorded[1:]))
    result=locks[7]
    verdict=("Nomination passed the registered comparison" if result["nomination_increment_over_all_controls"]
             else "No incremental nomination advantage established")
    paths=sorted(v.name for v in ROOT.iterdir() if v.is_file() and v.name!="DELIVERY.json")
    seal("DELIVERY.json",paths,study="Residual factorial/Taylor nomination against additive, joint L1 and random nomination",
         endpoint="USTech 5m, 0.25 percent midpoint touch in either direction within 30m",disposition=verdict,
         forward_window=["2018-01-02","2021-12-20"],reserve_untouched_from="2022-01-01",fit_arms=4,
         forecast_rows_per_arm=result["issued"],resolved_rows_per_arm=result["graded"],report="REPORT.md",
         source_fixture="Shared #110 export checker; positive case and deliberate substitution reproduced")


def report_links():
    path=ROOT/"REPORT.md"
    if path.is_file():
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8")):
            assert (ROOT/link).is_file(),link


def replay():
    if any((ROOT/k).exists() for k in [*LOCKS,"DELIVERY.json","PREFIX.parquet","FORWARD_LABELS.parquet"]):
        raise FileExistsError("Replay requires a fresh sibling directory with the study scripts and protocol.")
    import source,learn,labels,grade,verify_study,verify_reporting
    source.sources();source.shared_fixture()
    seal("DESIGN_LOCK.json",["PROTOCOL.md","common.py"],source17=source.SOURCE17,source_rulers=source.R2_HASH,
         minimum_cell_count=100,selected_pairs=3,selected_triples=2,market="USTech",frame=5,
         primary_event="25 basis point touch from midpoint entry within 30 minutes",outcomes_inspected_before_freeze=0,
         latest_source_date="2021-12-20")
    source.prepare()
    assert learn.fixtures() and labels.fixtures()==8
    seal("METHOD_LOCK.json",["DESIGN_LOCK.json","PREFIX_LOCK.json","source.py","labels.py","learn.py","common.py"],
         label_entrypoint="labels.py exact integral threshold",nomination_budget={"pairs":3,"triples":2},min_cells_all_three_folds=100,
         folds=[2014,2015,2016],train_labels_created=0,forecast_years=[2018,2019,2020,2021])
    labels.settle("train");learn.run()
    assert grade.fixtures()
    seal("SCORER_LOCK.json",["DESIGN_LOCK.json","METHOD_LOCK.json","FORECAST_LOCK.json","grade.py"],forward_outcomes_constructed=0,
         main_metric="adverse binary Brier, joint vs A B D",block_draws=8192,seed=291129)
    labels.settle("forward");grade.run();verify_study.run();verify_reporting.run()
    subprocess.run([sys.executable,"-B",str(ROOT/"plot_results.py")],check=True)
    final_manifest();report_links()


if __name__=="__main__":
    if sys.argv[1:]==["replay"]:
        replay()
    elif not sys.argv[1:] or sys.argv[1:]==["verify"]:
        d=verify("DELIVERY.json")
        for n in LOCKS:
            verify(n)
        report_links()
        print("Verified",len(d["files"]),"files and",len(LOCKS),"receipts. SHA-256",sha(ROOT/"DELIVERY.json"))
    else:
        raise SystemExit("Use verify or replay.")
