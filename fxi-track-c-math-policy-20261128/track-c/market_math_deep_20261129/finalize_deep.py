"""Finalize the coordinator handback after scientific review and the individual releases."""
from datetime import datetime,timezone
import json
from batch_seal import ROOT,BATCH,sha
from verify_deep import read,listing,verify
def main():
    for fn in ("REPORT.md","REPRODUCE.md","REVIEWS.md","RESULTS_20.csv"):assert (ROOT/fn).is_file(),fn
    exps={}
    for n,ids in BATCH.items():
        batch=read(ROOT/"reviews"/f"BATCH_{n}_SEAL.json");assert batch["ids"]==ids
        for i in ids:
            item=dict(batch["experiments"][str(i)])
            item["delivery_sha256"]=item.pop("delivery")
            exps[str(i)]=item
    paths=listing(ROOT,exclude=[v["directory"] for v in exps.values()]+["DELIVERY.json"])
    out=dict(study="Track C deeper 20-experiment machine-learning series",workers=5,model="gpt-6.2-sol",reasoning_effort="max",
        reserve_from="2022-01-01",traded_live=False,experiments=exps,files={n:sha(p) for n,p in sorted(paths.items())})
    mf=ROOT/"DELIVERY.json"
    if mf.exists():
        old=read(mf);old.pop("utc");assert old==out
    else:
        out["utc"]=datetime.now(timezone.utc).isoformat()
        pending=ROOT/".DELIVERY.pending.json"
        with pending.open("x",encoding="utf-8",newline="\n") as f:json.dump(out,f,indent=2);f.write("\n")
        verify(pending)
        pending.rename(mf)
    verify()
if __name__=="__main__":main()
