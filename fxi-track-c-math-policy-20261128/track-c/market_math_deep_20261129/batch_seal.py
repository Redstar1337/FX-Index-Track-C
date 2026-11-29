"""Bind each completed set of five independent experiments to its scientific review."""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import file_digest
import json,sys
ROOT=Path(__file__).resolve().parent
BATCH={1:[1,2,4,7,16],2:[3,5,6,8,18],3:[9,10,11,12,13],4:[14,15,17,19,20]}
def sha(p):
    with p.open("rb") as f:return file_digest(f,"sha256").hexdigest()
def bind(n):
    refs={};experiments={}
    def include(p):refs[p.relative_to(ROOT).as_posix()]=sha(p)
    include(ROOT/"BRIEF.md");include(ROOT/"REVIEW_STANDARD.md");include(ROOT/"reviews"/f"BATCH_{n}.md")
    for i in BATCH[n]:
        audit=ROOT/"reviews"/f"{i:02d}_AUDIT.json";check=json.loads(audit.read_bytes());folder=ROOT/check["directory"]
        assert check["id"]==i and sha(folder/"DELIVERY.json")==check["delivery_sha256"]
        for p in (audit,folder/"DELIVERY.json",folder/"REPORT.md"):include(p)
        rec=ROOT/"reviews"/f"{i:02d}_RECOUNT.json"
        if rec.is_file():include(rec)
        experiments[i]=dict(directory=folder.name,delivery=check["delivery_sha256"],verified_hashes=check["verified_declared_local_files"],distinct_dated_tables=check["parquet_with_date_stats"])
    if n==1:include(ROOT/"native_timing"/"DELIVERY.json")
    obj=dict(batch=n,ids=BATCH[n],files=refs,experiments=experiments)
    p=ROOT/"reviews"/f"BATCH_{n}_SEAL.json"
    if p.exists():
        prior=json.loads(p.read_bytes());prior.pop("closed_utc");assert prior==json.loads(json.dumps(obj))
    else:
        obj["closed_utc"]=datetime.now(timezone.utc).isoformat()
        with p.open("x",encoding="utf-8",newline="\n") as f:json.dump(obj,f,indent=2);f.write("\n")
    print(p.name,sha(p))
if __name__=="__main__":bind(int(sys.argv[1]))
