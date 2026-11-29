"""Capture a completed advisory response under Track C's evidence folder."""
from pathlib import Path
import sys
import leg_sources as s


def record(stage,shard,run,role):
    d=Path("E:/Python 3.12/tmp")/f"claude-opus-{shard}-runs"/run
    detail=s.load(d/"summary.json")
    assert detail["exit_code"]==0 and detail["terminal_reason"]=="completed" and detail["run_id"]==run
    raw=d/"result.txt";v=raw.read_text("utf-8-sig")
    try:v=v.encode("cp437").decode("utf-8")
    except UnicodeError:pass
    path=s.ROOT/("OPUS_"+stage+".txt")
    s.put(path,(v.rstrip()+"\n").encode())
    s.save(s.ROOT/(role+".json"),dict(stage=stage.lower(),run=run,shard=shard,model=detail["model"],
        state="completed",file=path.name,sha256=s.digest(path),raw_sha256=s.digest(raw),closed_utc=detail["finished_at"]))
    print(stage,run,s.digest(path))


if __name__=="__main__":record(*sys.argv[1:])
