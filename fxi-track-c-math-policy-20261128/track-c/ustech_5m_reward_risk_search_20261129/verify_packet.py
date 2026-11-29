"""Read-only validation of the delivered study, decisions and report links."""
from pathlib import Path
import re
from packet import ROOT,read,sha,check,geometry,verify


def verify_packet():
    delivery=read(ROOT/"DELIVERY.json")
    for rel,h in delivery["files"].items():
        check(ROOT/rel,h)
    for name in ["DESIGN_LOCK.json","EVAL_CALL_LOCK.json","reach/REACH_FORECAST_SEAL.json",
                 "reach/RESULTS.json","learn/FORECAST_SEAL.json","economics/ECONOMICS_LOCK.json"]:
        verify(name)
    s=read(ROOT/"learn/2019_SELECTION.json")
    assert s["ranking"]["selected"]=={"ev":8,"payoff":None,"win_rate":None}
    assert geometry(8)==(.1,.05,30) and len(s["ranking"]["rows"])==56
    assert len(s["ranking"]["excluded_date_ids"])==2
    c=read(ROOT/"economics/ECONOMICS.json")
    assert c["scheduled_evaluation_total"]==486
    gate=c["by_config"]["8"]["economics_gate_pending_independent_verification"]
    assert not any(v["numeric_gate_passed"] for v in gate.values())
    assert len(read(ROOT/"audit/AUDIT_SEAL.json"))>0
    for link in re.findall(r"\]\(([^)]+)\)",(ROOT/"REPORT.md").read_text(encoding="utf-8")):
        assert (ROOT/link).is_file(),link
    print("Verified",len(delivery["files"]),"hashed files and all decision gates.")


if __name__=="__main__":
    verify_packet()
