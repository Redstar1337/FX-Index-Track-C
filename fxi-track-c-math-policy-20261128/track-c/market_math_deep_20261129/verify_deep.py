"""Read-only verification of the complete Track C deep experimental series."""
from pathlib import Path
import csv,json,re,sys
from batch_seal import BATCH,ROOT,sha
SKIP={"__pycache__"}
def read(p):return json.loads(p.read_bytes())
def listing(root,exclude=()):
    skip=set(exclude)
    return {p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file()
       and not any(k.startswith(".") or k in SKIP for k in p.relative_to(root).parts)
       and p.relative_to(root).parts[0] not in skip}
def verify(mf=None):
    mf=ROOT/"DELIVERY.json" if mf is None else mf
    bound=sha(mf);master=read(mf)
    plan=read(ROOT/"ASSIGNMENTS.json")
    assert plan["model"]=="gpt-6.2-sol" and plan["reasoning_effort"]=="max" and plan["concurrent_experiment_workers"]==5
    assert {int(k) for k in master["experiments"]}==set(range(1,21))
    previous=ROOT.parent/"market_math_wave1_20261129"
    prior_manifest=previous/"DELIVERY.json"
    assert sha(prior_manifest)=="586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
    historical_files=read(prior_manifest)["files"]
    for n,pin in historical_files.items():assert sha(previous/n)==pin,n
    directories=[item["directory"] for item in master["experiments"].values()]
    own=listing(ROOT,exclude=directories+["DELIVERY.json"])
    assert set(own)==set(master["files"]),set(own)^set(master["files"])
    for n,p in own.items():assert sha(p)==master["files"][n],n
    files=len(own);nbytes=sum(p.stat().st_size for p in own.values())
    for batch,ids in BATCH.items():
        seal=read(ROOT/"reviews"/f"BATCH_{batch}_SEAL.json");assert seal["ids"]==ids
        for n,h in seal["files"].items():assert sha(ROOT/n)==h,n
        for i in ids:
            audit=read(ROOT/"reviews"/f"{i:02d}_AUDIT.json");meta=master["experiments"][str(i)]
            assert audit["id"]==i and audit["directory"]==meta["directory"] and audit["delivery_sha256"]==meta["delivery_sha256"]
            assert seal["experiments"][str(i)]["delivery"]==meta["delivery_sha256"]
            d=ROOT/audit["directory"];parts=listing(d)
            assert set(parts)==set(audit["local_artifacts"]),(i,set(parts)^set(audit["local_artifacts"]))
            for n,p in parts.items():
                assert sha(p)==audit["local_artifacts"][n],(i,n)
            assert sha(d/"DELIVERY.json")==meta["delivery_sha256"]
            files+=len(parts);nbytes+=sum(p.stat().st_size for p in parts.values())
    with (ROOT/"RESULTS_20.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    assert [int(z["id"]) for z in rows]==list(range(1,21))
    assignments={item["id"]:item for item in plan["experiments"]}
    for row in rows:
        id_=int(row["id"]);item=master["experiments"][row["id"]];registered=assignments[id_]
        assert row["report"]==item["directory"]+"/REPORT.md" and (ROOT/row["report"]).is_file()
        assert row["delivery_sha256"]==item["delivery_sha256"]
        assert int(row["batch"])==registered["batch"] and row["experiment"]==registered["proposal"]
        assert all(row[column].strip() for column in ("implemented","reviewed_disposition","evidence","limits"))
    for k in ("REPORT.md","REPRODUCE.md","REVIEWS.md",*(f"reviews/BATCH_{i}.md" for i in BATCH)):
        p=ROOT/k
        for target in re.findall(r"\]\(([^()]+)\)",p.read_text("utf-8")):
            if "://" not in target:
                dest=(p.parent/target).resolve()
                assert (mf if dest==ROOT/"DELIVERY.json" else dest).is_file(),(p,target)
    assert sha(mf)==bound
    print(json.dumps(dict(status="PASS",experiments=len(rows),verified_files=files,bytes=nbytes,
                          prior_files_verified=len(historical_files),sha256=bound)))
if __name__=="__main__":verify()
