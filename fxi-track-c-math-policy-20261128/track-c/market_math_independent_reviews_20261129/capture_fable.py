"""Verify the Fable route and common brief, and retain the completed response."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
JOB="20261129-132154-208fb180"
ORIGIN=Path("E:/Python 3.12/tmp/claude-fable-b-runs")/JOB


def sha(raw):return hashlib.sha256(raw).hexdigest()


def normalize(raw):
    value=raw.decode("utf-8-sig")
    try:
        repaired=value.encode("cp437").decode("utf-8")
    except (UnicodeError,ValueError):
        repaired=value
    return repaired.replace("\r\n","\n").strip()


def write_once(path,body):
    if path.exists():assert path.read_bytes()==body,path
    else:
        with path.open("xb") as f:f.write(body)


def main(supplement=False):
    job="20261129-133653-1e4fd5a5" if supplement else JOB
    origin=ORIGIN.parent/job
    base="FABLE_SUPPLEMENT" if supplement else "FABLE"
    name="SUPPLEMENTAL_BRIEF.md" if supplement else "COMMON_BRIEF.md"
    packet=json.loads((HERE/("SUPPLEMENTAL_PACKAGE.json" if supplement else "PACKAGE.json")).read_bytes())
    summary_raw=(origin/"summary.json").read_bytes()
    s=json.loads(summary_raw)
    assert s["run_id"]==job and s["exit_code"]==0 and s["finished_at"] and not s["run_error"]
    assert s["model"]=="claude-fable-5"
    prompt_raw=(origin/"prompt.txt").read_bytes()
    prompt=normalize(prompt_raw)
    brief=normalize((HERE/name).read_bytes())
    assert brief in prompt and prompt==normalize((HERE/(base+"_REQUEST.md")).read_bytes())
    for digest in (packet["zip_sha256"],packet["manifest_sha256"]):
        assert digest in prompt
    raw=(origin/"result.txt").read_bytes()
    text=normalize(raw)
    assert len(text)>500 and "USTech" in text
    destination=HERE/("FABLE_SUPPLEMENT.md" if supplement else "FABLE_INDEPENDENT.md")
    write_once(destination,(text+"\n").encode())
    proof={"run":job,"mode":s.get("mode"),"model":s["model"],"effort":s.get("effort"),"exit_code":0,"finished":s["finished_at"],
           "prompt_sha256":sha(prompt_raw),"normalized_prompt_verified":True,
           "source_sha256":sha(raw),"saved_response_sha256":sha(destination.read_bytes()),"source_summary_sha256":sha(summary_raw),
           "common_brief_sha256":sha((HERE/name).read_bytes()),"source_folder":str(origin)}
    write_once(HERE/(base+"_RECEIPT.json"),(json.dumps(proof,indent=2)+"\n").encode())
    print(proof)
if __name__=="__main__":main("--supplement" in sys.argv[1:])
