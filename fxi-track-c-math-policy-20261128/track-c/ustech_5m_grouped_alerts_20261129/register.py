"""Freeze the second-look decision, source receipts, code and constructed checks."""
import sys
from pathlib import Path
from records import ROOT, PARENT, PARENT_SHA, FREEZE, SETTINGS_SHA, check, read, sha, seal
from select_alerts import fixtures as state_fixtures
from score_groups import fixtures as scoring_fixtures

DESIGN_SHA="371740424b686d4bfdda746f1102e7a21dd1157ab7af557df26d8473b88d0fbc"
FABLE_DESIGN_SHA="eb317d97e73e95c820a9a64059089c25ce1ff5df28677b1eb2c6b3639b914211"


def register():
    check(ROOT/"DESIGN.md",DESIGN_SHA)
    check(ROOT/"FABLE_DESIGN_RAW.txt",FABLE_DESIGN_SHA)
    assert "APPROVE_UNCHANGED" in (ROOT/"FABLE_DESIGN_RAW.txt").read_text(encoding="utf-8")
    check(PARENT/"DELIVERY.json",PARENT_SHA)
    check(FREEZE,SETTINGS_SHA)
    source_manifest=read(PARENT/"DELIVERY.json")["files"]
    settings=read(FREEZE)
    assert settings["alert_boundaries"]["additive"]==0.6689034584438935
    assert settings["alert_boundaries"]["simple"]==0.6720650671420036
    assert state_fixtures()==6
    scoring_fixtures()
    files=["DESIGN.md","FABLE_DESIGN_RAW.txt","FABLE_DESIGN_DISPOSITION.md","register.py","records.py",
           "select_alerts.py","score_groups.py","verify_groups.py","pregrade.py"]
    seal("DESIGN_LOCK.json",files,role="Track C primary decision maker; Fable advisory",
         fable_run="20261129-154709-2e8ef609",fable_design_sha256=DESIGN_SHA,fable_verdict="APPROVE_UNCHANGED",
         source_delivery_sha256=PARENT_SHA,frozen_settings_sha256=SETTINGS_SHA,
         parent_files={k:source_manifest[k] for k in ["FORECASTS.parquet","SETTLEMENT.parquet","CONFIRMATION_ROSTER.csv","ALERTS.csv"]},
         late_band_start_local="15:05",late_band_last_close_local="15:25",calendar_bands=12,
         actual_forecast_or_settlement_rows_computed_for_new_rule=0,constructed_state_scenarios=6,constructed_scoring_fixture="pass")
    print("Design frozen",DESIGN_SHA)


if __name__=="__main__":
    register()
