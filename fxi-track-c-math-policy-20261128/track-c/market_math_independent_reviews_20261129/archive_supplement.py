"""A file-only monitor for the already submitted supplemental reply. It cannot submit a model request."""
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from capture_gptpro import main as capture
from render_adviser_text import main as render

HERE=Path(__file__).resolve().parent
STATUS=HERE/"optional_followup"
PROFILE=Path("C:/Users/Ahmed/.chatgpt-bot-profile")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def publish(path,data):
    temp=path.with_name("."+path.name+".writing")
    temp.write_bytes(data)
    os.replace(temp,path)


def snapshot():
    stderr=(HERE/"GPTPRO_SUPPLEMENT_STDERR.txt").read_text("utf-8-sig")
    entries=re.findall(r"response recovery record: ([^\r\n]+)",stderr)
    assert len(entries)==1
    p=Path(entries[0]).resolve()
    assert p.is_relative_to((PROFILE/"recovery").resolve()) and p.name=="recovery.json"
    rec=json.loads(p.read_bytes())
    expected=json.loads((HERE/"GPTPRO_RECEIPT.json").read_bytes())
    prompt=(HERE/"GPTPRO_SUPPLEMENT_REQUEST.md").read_text("utf-8")
    fp=hashlib.sha256((expected["workspace"]+chr(31)+prompt).encode()).hexdigest()
    assert rec["workspace"]==expected["workspace"] and rec["conversation_url"]==expected["conversation_url"]
    assert rec["submission_fingerprint"]==fp
    return rec


def note(meta,outcome,body):
    meta_out={"updated_utc":datetime.now(timezone.utc).isoformat(),"supplement_status":outcome,
              "original_review_completed":True,"workspace":meta["workspace"],"conversation":meta["conversation_url"],
              "send_attempted_utc":meta["send_attempted_at_utc"],"record_status":meta["status"],
              "capture_phase":meta.get("capture_wait_phase"),"heartbeat_utc":meta.get("heartbeat_at_utc"),
              "supplement_answer_bytes":meta.get("answer_bytes"),"supplement_answer_sha256":meta.get("answer_sha256"),
              "model_sends_by_monitor":0}
    STATUS.mkdir(exist_ok=True)
    publish(STATUS/"STATUS.json",(json.dumps(meta_out,indent=2)+"\n").encode())
    publish(STATUS/"STATUS.md",("# GPT Pro supplemental reply\n\n"+body+"\n\nThe original independent review is complete. "
            "[Original GPT Pro review](../GPTPRO_READABLE.md) · [Original comparison](../COMPARISON.md) · "
            "[Same GPT Pro conversation]("+meta["conversation_url"]+")\n\nRecord checked at "+meta_out["updated_utc"]+".\n").encode())
    return outcome


def check():
    meta=snapshot()
    if meta["status"]=="completed":
        assert capture(True)==0
        render("GPTPRO_SUPPLEMENT")
        return note(meta,"verified","The bridge saved the follow-up and its exact content was verified against the recorded SHA-256. "
                    "[Read the follow-up](../GPTPRO_SUPPLEMENT_READABLE.md) · [Capture receipt](../GPTPRO_SUPPLEMENT_RECEIPT.json)")
    if meta["status"] not in ("awaiting_response","prepared"):
        return note(meta,"unverified","The bridge ended its capture without a verified supplemental answer. "
                    "The recorded state was `"+str(meta["status"])+"`. No duplicate prompt was sent.")
    return note(meta,"awaiting","The supplemental evidence was uploaded and the bridge recorded its send attempt. "
                "A verified answer has not been saved. This file is updated by a read-only monitor while the original bridge capture is pending.")


def main():
    if "--watch" not in sys.argv:
        print(check())
        return
    STATUS.mkdir(exist_ok=True)
    with (STATUS/"WATCHER.json").open("x",encoding="utf-8") as out:
        json.dump({"pid":os.getpid(),"started_utc":datetime.now(timezone.utc).isoformat(),"external_sends":0,
                   "mode":"observe existing response file only"},out,indent=2)
    started=datetime.fromisoformat(snapshot()["send_attempted_at_utc"].replace("Z","+00:00"))
    stop=started+timedelta(minutes=94)
    while datetime.now(timezone.utc)<stop:
        try:
            if check()!="awaiting":return
        except (PermissionError,OSError,json.JSONDecodeError):
            pass
        time.sleep(20)
    meta=snapshot()
    if meta["status"]=="completed":check()
    else:note(meta,"unverified","No completed supplementary response was available by the end of the original capture window. "
              "The first-round recommendation remains available above. The monitor made no model or browser requests.")

if __name__=="__main__":main()
