"""Bind the completed GPT Pro response to the two verified uploads and the common brief."""
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
PROFILE=Path("C:/Users/Ahmed/.chatgpt-bot-profile")
ANSWERS=Path("C:/Users/Ahmed/chatgpt-bridge/answers").resolve()


def sha(value):return hashlib.sha256(value).hexdigest()


def save(name,value):
    path=HERE/name
    if path.exists():assert path.read_bytes()==value,name
    else:
        with path.open("xb") as stream:stream.write(value)


def main(supplement=False):
    base="GPTPRO_SUPPLEMENT" if supplement else "GPTPRO"
    packet=json.loads((HERE/("SUPPLEMENTAL_PACKAGE.json" if supplement else "PACKAGE.json")).read_bytes())
    submission=json.loads((HERE/("SUPPLEMENT_SUBMISSION.json" if supplement else "GPTPRO_SUBMISSION.json")).read_bytes())
    request=(HERE/(base+"_REQUEST.md")).read_text("utf-8")
    if not supplement:assert sha(request.encode())==submission["prompt_sha256"]
    assert (HERE/("SUPPLEMENTAL_BRIEF.md" if supplement else "COMMON_BRIEF.md")).read_text("utf-8").strip() in request
    stderr=(HERE/(base+"_STDERR.txt")).read_text("utf-8-sig")
    recorded=re.findall(r"response recovery record: ([^\r\n]+)",stderr)
    assert len(recorded)==1
    recfile=Path(recorded[0]).resolve()
    assert recfile.is_relative_to((PROFILE/"recovery").resolve()) and recfile.name=="recovery.json"
    meta=json.loads(recfile.read_bytes())
    if meta.get("status")!="completed":
        print(meta.get("status"),meta.get("capture_wait_phase"))
        return 3
    bound=sha((submission["workspace"]+chr(31)+request).encode())
    assert meta["submission_fingerprint"]==bound and meta["workspace"]==submission["workspace"]
    proof=next(line for line in stderr.splitlines() if "proved selected immediately before send: gpt-6-astra -> 6 Pro" in line)
    assert proof.rstrip().endswith(("6 Pro / GPT-6 / Pro","6 Pro / Latest / Pro"))
    for i,fname in enumerate((Path(packet["file"]).name,Path(packet["file"]).with_suffix(".manifest.json").name),start=1):
        assert f"file ready ({i}/2): {fname}" in stderr
    assert "all requested attachment chips individually ready; final full-set recheck passed" in stderr
    assert meta["conversation_url"]=="https://chatgpt.com/c/"+meta["conversation_id"]
    source=Path(meta["answer_path"]).resolve()
    assert source.parent in (ANSWERS,recfile.parent) and source.is_file()
    raw=source.read_bytes()
    assert len(raw)==meta["answer_bytes"] and sha(raw)==meta["answer_sha256"] and len(raw)>650
    assert "USTech" in raw.decode("utf-8")
    style=meta["answer_format"]
    if supplement:assert meta["conversation_url"]==submission["conversation"]
    saved=("GPTPRO_SUPPLEMENT" if supplement else "GPTPRO_INDEPENDENT")+(".aria.txt" if style=="assistant_accessibility_tree" else ".md")
    save(saved,raw)
    out={"model":"gpt-6-astra","intelligence":"pro","workspace":meta["workspace"],"conversation_url":meta["conversation_url"],
         "completed_utc":meta["completed_at_utc"],"sent_utc":meta["send_attempted_at_utc"],"status":meta["status"],
         "proof_before_send":proof,"two_attachments_verified":True,"zip_sha256":packet["zip_sha256"],
         "sidecar_sha256":packet["manifest_sha256"],"common_brief_sha256":submission["common_brief_sha256"],
         "submission_fingerprint":bound,"answer_file":saved,"answer_bytes":len(raw),"answer_sha256":sha(raw),
         "capture_format":style,"capture_binding":meta.get("completion_binding"),
         "completion_evidence_sha256":meta.get("completion_evidence_sha256")}
    if meta.get("completion_evidence_path"):
        evidence=Path(meta["completion_evidence_path"]).resolve()
        assert evidence.parent==recfile.parent and sha(evidence.read_bytes())==out["completion_evidence_sha256"]
    save(base+"_RECEIPT.json",(json.dumps(out,indent=2)+"\n").encode())
    print(json.dumps({k:out[k] for k in ("status","answer_file","answer_bytes","answer_sha256","conversation_url")}))
    return 0

if __name__=="__main__":sys.exit(main("--supplement" in sys.argv[1:]))
