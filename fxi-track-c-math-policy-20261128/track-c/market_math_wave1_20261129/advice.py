"""Bind canonical text and status returned by a completed advisory bridge job."""
import sys
from pathlib import Path
import common as c

def capture(shard,job,stage):
    folder=Path("E:/Python 3.12/tmp")/f"claude-opus-{shard}-runs"/job
    summary=c.load(folder/"summary.json");assert summary["exit_code"]==0 and not summary["run_error"] and summary["run_id"]==job
    raw=(folder/"result.txt").read_bytes();s=raw.decode("utf-8-sig")
    try:s=s.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError,UnicodeDecodeError):pass
    assert len(s)>400
    fn=f"OPUS_{stage}.txt";c.put(c.ROOT/fn,s.replace("\r\n","\n").encode("utf-8"))
    c.seal(f"OPUS_{stage}.json",[fn],run_id=job,model=summary["model"],effort=summary["effort"],exit=0,
           source_result_sha256=c.digest(folder/"result.txt"),source_summary_sha256=c.digest(folder/"summary.json"),finished=summary["finished_at"])
if __name__=="__main__":capture(*sys.argv[1:])
