"""Reconstruct two superseded pre-fit research files and prove their recorded hashes."""
from pathlib import Path
import json
from hashlib import sha256
ROOT=Path(__file__).resolve().parent
d=ROOT/"10_fibonacci";out=ROOT/"reviews"/"fib_prefit_sources"
def swap(raw,before,after):
    assert raw.count(before)==1,before
    return raw.replace(before,after)
def publish(path,raw):
    if path.exists():assert path.read_bytes()==raw
    else:
        with path.open("xb") as f:f.write(raw)
def main():
    frozen=(d/"fibonacci_data.py").read_bytes()
    v2=swap(frozen,b'day.open_minute+f.t.to_numpy("int64")',b'day.open_minute+f.t')
    v2=swap(v2,b'np.minimum(f.decision_minute+60, day.close_minute-1)+1',b'np.minimum(day.open_minute+f.t+60, day.close_minute-1)+1')
    newline=b"\r\n" if b"\r\n" in frozen else b"\n"
    old=b'        r[1:14] = (idx[0], idx[1], idx[2], confirmed, p0, a, b, direction, confirm_px, confirm_width,'
    new=b'        r[1:14] = (float(idx[0]), float(idx[1]), float(idx[2]), float(confirmed),'+newline+b'                   p0, a, b, float(direction), confirm_px, confirm_width,'
    v1=swap(v2,new,old)
    out.mkdir(parents=True,exist_ok=True);record={}
    for tag,data in (("FIRST",v1),("SECOND",v2)):
        manifest=json.loads((d/f"REGISTRATION_{tag}_ATTEMPT.json").read_bytes());want=sha256(data).hexdigest()
        if want not in json.dumps(manifest):raise ValueError((tag,want))
        p=out/f"fibonacci_data_{tag.lower()}.py";publish(p,data);record[p.relative_to(ROOT).as_posix()]=want
    publish(ROOT/"reviews"/"10_RESTORED.json",(json.dumps(dict(files=record,final_source_sha256=sha256(frozen).hexdigest(),verification="Both earlier source digests reproduced exactly; no fit or data replay"),indent=2)+"\n").encode())
    print(record)
if __name__=="__main__":main()
