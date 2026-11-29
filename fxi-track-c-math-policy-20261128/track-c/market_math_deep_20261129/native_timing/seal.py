from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
names=sorted(x.name for x in root.iterdir() if x.is_file() and x.name!="DELIVERY.json")
res=json.loads((root/"RESULT.json").read_bytes());assert res["family_size_per_assignment"]==24 and res["calls_sha256"]=="9f2219c0f0f14d3f33a57b164faad85d70fbe14a0b367f324be8a1dd8ed74135"
out={"files":{n:sha(root/n) for n in names},"original_id":7,"phase":"secondary native-source readback","parent_lock":res["parent_lock_sha256"]}
raw=(json.dumps(out,sort_keys=True,indent=2)+"\n").encode();target=root/"DELIVERY.json"
if target.exists():assert target.read_bytes()==raw
else:
    with target.open("xb") as f:f.write(raw)
print(sha(target))
