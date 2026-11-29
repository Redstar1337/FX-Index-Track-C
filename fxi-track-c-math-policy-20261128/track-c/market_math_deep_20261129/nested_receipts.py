"""Check local hashes named in intermediate receipts and identify preserved versions."""
from collections import defaultdict
from pathlib import Path
import json,re,sys
from batch_seal import BATCH,ROOT,sha
HEX=re.compile(r"[0-9a-fA-F]{64}\Z")
def inspect(i):
    audit=json.loads((ROOT/"reviews"/f"{i:02d}_AUDIT.json").read_bytes());dir=ROOT/audit["directory"];actual=audit["local_artifacts"]
    byhash=defaultdict(list)
    for p,h in actual.items():byhash[h].append(p)
    checked=0;preserved=[];unexplained=[];receipts=0
    for rel in actual:
        f=dir/rel
        if f.suffix.lower()!=".json" or f.stat().st_size>8e6:continue
        val=json.loads(f.read_bytes());seen=set()
        def prove(k,v):
            nonlocal checked
            if not isinstance(k,str) or not isinstance(v,str) or not HEX.fullmatch(v):return
            target=Path(k)
            if target.is_absolute():
                if not target.is_relative_to(dir):return
                cand=[target]
            else:cand=[f.parent/target,dir/target]
            for c in cand:
                c=c.resolve()
                if not c.is_relative_to(dir.resolve()) or not c.is_file():continue
                p=c.relative_to(dir.resolve()).as_posix()
                if p not in actual:continue
                if (p,v) in seen:break
                seen.add((p,v));checked+=1
                if actual[p]!=v.lower():
                    item={"receipt":rel,"file":p,"stated":v,"actual":actual[p],"stored_copy":byhash.get(v.lower(),[])}
                    (preserved if item["stored_copy"] else unexplained).append(item)
                break
        def visit(x):
            if isinstance(x,list):
                for a in x:visit(a)
            if isinstance(x,dict):
                for k,v in x.items():
                    prove(k,v)
                    if isinstance(v,dict) and "sha256" in v:prove(k,v["sha256"])
                    if isinstance(v,(dict,list)):visit(v)
                path=next((x.get(n) for n in ("file","path","relative_path","name") if isinstance(x.get(n),str)),None)
                if path:prove(path,x.get("sha256"))
        visit(val)
        if seen:receipts+=1
    out=dict(id=i,receipts=receipts,historical_and_current_pins_checked=checked,preserved_revisions=preserved,unexplained=unexplained)
    return out
def run(n):
    out=[inspect(i) for i in BATCH[n]]
    outpath=ROOT/"reviews"/f"BATCH_{n}_NESTED.json";raw=(json.dumps(out,sort_keys=True,indent=2)+"\n").encode()
    if outpath.exists():assert raw==outpath.read_bytes()
    else:
        with outpath.open("xb") as f:f.write(raw)
    for p in out:print(p["id"],p["receipts"],p["historical_and_current_pins_checked"],len(p["preserved_revisions"]),len(p["unexplained"]))
if __name__=="__main__":
    for b in sys.argv[1:]:run(int(b))
