"""Freeze actual calls, code, chronology, controls and the earlier routing rule before grading."""
import common as c
from routes import DEPTH,TICKS
from pathlib import Path
def run():
    stages=["INPUTS.json","MODEL_DESIGN.json","SECONDARY_DESIGN.json","DAILY_DESIGN.json","DAILY_pilot_CONTROLS_LOCK.json","DAILY_pilot_LOCK.json",
      "OPUS_DESIGN.json","GCC_RECEIPT.json","LONGER_LOCK.json"]
    for m in c.MARKETS:stages += [f"ISSUED_{m}.json",f"SECONDARY_{m}.json",f"PRIOR_{m}.json",f"FEATURES_{m}.json"]
    for path in stages:c.verify(path)
    assert not any(c.load(c.ROOT/"DECISION_gate.json")["cells"].values())
    for m in c.MARKETS:assert not (c.ROOT/f"FORWARD_{m}.json").exists()
    names=stages+["lock.py","score.py","secondary_score.py","stress_check.py","routes.py","advice.py","DESIGN_DISPOSITION.md","FOLLOWUP_DESIGN.md",
        "DECISION_gate.json","ECONOMICS_gate.csv","SECONDARY_gate_SCORES.csv","STRESS_gate_CONTRASTS.csv",
        "ROUTE_gate_WATCHES.csv","ROUTE_gate_CONTRASTS.csv","ROUTE_gate_HOURS.json","ROUTE_RULE.json"]
    external={str(p):c.digest(p) for p in (DEPTH/"depth_quotes.py",DEPTH/"depth_common.py",DEPTH/"TICK_HOURS_EURUSD.json",TICKS/"tick_source.py")}
    c.seal("FORECAST_LOCK.json",names,external=external,forward_intraday_labels_joined=0,learned_held_exit_cells=0,reserve="2022-01-01")
if __name__=="__main__":run()
