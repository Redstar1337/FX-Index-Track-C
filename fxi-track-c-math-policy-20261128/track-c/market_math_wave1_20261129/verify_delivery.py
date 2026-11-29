"""Read-only inspection of the sealed deliverable, upstream pins, time splits and dispositions."""
from hashlib import sha256
from pathlib import Path
from datetime import datetime
import json
import re
import sys
import csv
ROOT=Path(__file__).resolve().parent
def h(p):
    with p.open("rb") as f:
        total=sha256()
        for b in iter(lambda:f.read(1<<20),b""):total.update(b)
    return total.hexdigest()
def obj(p):return json.loads(p.read_bytes())
def verify():
    root=ROOT/"DELIVERY.json";outer=h(root);meta=obj(root)
    excluded={"DELIVERY.json"}
    assert set(meta["files"])=={x.name for x in ROOT.iterdir() if x.is_file() and x.name not in excluded}
    for n,v in meta["files"].items():assert h(ROOT/n)==v,n
    seals=["INPUTS.json","MODEL_DESIGN.json","SECONDARY_DESIGN.json","LONGER_LOCK.json","FORECAST_LOCK.json","DAILY_pilot_LOCK.json",
       "DAILY_pilot_CONTROLS_LOCK.json","GCC_RECEIPT.json","OPUS_DESIGN.json","OPUS_RESULTS.json","QA.json"]
    seals.extend(f"{stage}_{m}.json" for stage in ("FEATURES","PRIOR","ISSUED","SECONDARY","FORWARD") for m in ("EURUSD","USTech"))
    for n in seals:
        stage=obj(ROOT/n)
        for fn,v in stage["files"].items():assert meta["files"][fn]==v,(n,fn)
    stages=obj(ROOT/"FORECAST_LOCK.json")
    for p,v in stages["external"].items():assert h(Path(p))==v,p
    assert stages["forward_intraday_labels_joined"]==0
    for m in ("EURUSD","USTech"):
        assert datetime.fromisoformat(obj(ROOT/f"FORWARD_{m}.json")["utc"])>datetime.fromisoformat(stages["utc"])
        assert obj(ROOT/f"FORWARD_{m}.json")["max_decoded"][:10]<'2022-01-01'
    for p,v in meta["ancestor_manifests"].items():assert h(Path(p))==v,p
    g=obj(ROOT/"GCC_RECEIPT.json");assert g["release_max"]<"2022-01-01" and g["primary_eligible_next_pairs"]==0
    for phase in ("gate","forward"):
        gate=obj(ROOT/f"DECISION_{phase}.json");assert len(gate["cells"])==4 and not any(gate["cells"].values())
    for registry in ("REGISTRY_20.csv","REVIEWED_20.csv"):
        with (ROOT/registry).open(encoding="utf-8",newline="") as f:rows=list(csv.DictReader(f))
        assert [int(r["id"]) for r in rows]==list(range(1,21))
        for r in rows:
            for fn in r["wave_files"].split(";"):assert fn in meta["files"]
    for fn in ("REPORT.md","RESULTS_REVIEW.md","REPRODUCE.md"):
        for url in re.findall(r"\]\(([^()]+)\)",(ROOT/fn).read_text("utf-8")):
            if "://" not in url:assert (ROOT/url).resolve().is_file(),(fn,url)
    assert h(root)==outer
    print(json.dumps(dict(files=len(meta["files"]),sha256=outer,registry=len(rows),stages=len(seals),status="PASS")))
if __name__=="__main__":verify()
