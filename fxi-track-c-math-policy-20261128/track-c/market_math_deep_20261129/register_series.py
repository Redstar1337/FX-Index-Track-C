"""Bind the existing 20 proposals, named worker roles and common source/evidence boundaries."""
import json
from pathlib import Path
import hashlib,csv
from batch_seal import BATCH
ROOT=Path(__file__).resolve().parent
AGENDA=ROOT.parent/"market_math_research_agenda_shopster_20261129"
WORKER={1:"one",2:"two",4:"three",7:"four",16:"five",18:"one",3:"two",5:"three",6:"four",8:"five",
        9:"one",12:"two",10:"three",11:"four",13:"five",19:"one",14:"two",20:"three",15:"four",17:"five"}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    source=AGENDA/"EXPERIMENTS_01_20.csv";seal=AGENDA/"DELIVERY.json"
    assert sha(seal)=="63db8f234e4f3a4514985192361ee887a1c0ffe8bd00956a0f029c9bc74a73e8" and json.loads(seal.read_bytes())["files"][source.name]==sha(source)
    with source.open(encoding="utf-8-sig",newline="") as f:proposals={int(r["id"]):r for r in csv.DictReader(f)}
    mapping=[dict(batch=n,id=i,owner="research_"+WORKER[i],proposal=proposals[i]["experiment"],original_endpoint=proposals[i]["primary_measure"]) for n,ids in BATCH.items() for i in ids]
    assert len(mapping)==20 and len({r["id"] for r in mapping})==20 and all(len(v)==5 for v in BATCH.values())
    doc=dict(model="gpt-6.2-sol",reasoning_effort="max",concurrent_experiment_workers=5,source_agenda_sha256=sha(source),brief_sha256=sha(ROOT/"BRIEF.md"),
      reserve_start="2022-01-01",decision="Four batches of five with coordinator scientific review between batches",experiments=mapping)
    data=(json.dumps(doc,indent=2,ensure_ascii=False)+"\n").encode()
    file=ROOT/"ASSIGNMENTS.json"
    if file.exists():assert file.read_bytes()==data
    else:
        with file.open("xb") as out:out.write(data)
if __name__=="__main__":main()
