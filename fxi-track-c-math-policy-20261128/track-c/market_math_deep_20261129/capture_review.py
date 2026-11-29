"""Preserve a finished read-only Opus results review and bind its source before cleanup."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(path,data):
    if path.exists():assert path.read_bytes()==data,path
    else:
        with path.open("xb") as f:f.write(data)
def capture(shard,job,label="FINAL"):
    if label not in ("FINAL","DELTA"):raise ValueError(label)
    folder=Path("E:/Python 3.12/tmp")/f"claude-opus-{shard}-runs"/job
    meta=json.loads((folder/"summary.json").read_bytes())
    assert meta["run_id"]==job and meta["exit_code"]==0 and not meta["run_error"] and meta["finished_at"]
    raw=folder/"result.txt";text=raw.read_bytes().decode("utf-8-sig")
    try:fixed=text.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError,UnicodeDecodeError):fixed=text
    assert len(fixed)>300
    dest=ROOT/"reviews"/f"OPUS_{label}.txt";save(dest,fixed.replace("\r\n","\n").encode())
    out=dict(run_id=job,model=meta["model"],effort=meta.get("effort"),finished=meta["finished_at"],exit_code=0,
        source_summary_sha256=sha(folder/"summary.json"),source_response_sha256=sha(raw),normalized_response_sha256=sha(dest))
    save(ROOT/"reviews"/f"OPUS_{label}.json",(json.dumps(out,indent=2)+"\n").encode())
    print(out)
if __name__=="__main__":capture(*sys.argv[1:])
