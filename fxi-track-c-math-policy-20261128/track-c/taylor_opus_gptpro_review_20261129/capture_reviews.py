"""Bind the returned text to the checked common packet, model routes and individual requests."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
import json
import re
import sys

HERE=Path(__file__).resolve().parent
PROFILE=Path("C:/Users/Ahmed/.chatgpt-bot-profile")
ANSWERS=Path("C:/Users/Ahmed/chatgpt-bridge/answers")
CLEAN=HERE.parent/"market_math_independent_reviews_20261129/render_adviser_text.py"


def dig(b):
    return sha256(b).hexdigest()


def put(name,b):
    p=HERE/name
    if p.exists():
        assert p.read_bytes()==b,p
        return
    with p.open("xb") as f:f.write(b)


def doc(name,obj):
    put(name,(json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode())


def norm(s):
    return s.replace("\r\n","\n").strip()


def display_legacy(s):
    def fix(m):
        old=m.group(0)
        if not any(c in old for c in "Γ├┬╬âÃ"):
            return old
        for enc in ("cp437","cp1252"):
            try:
                maybe=old.encode(enc).decode("utf-8")
            except (UnicodeEncodeError,UnicodeDecodeError):
                continue
            if len(maybe)<len(old):return maybe
        return old
    return re.sub(r"[^\x00-\x7f]+",fix,s)


def capture_opus(folder):
    directory=Path(folder).resolve()
    assert directory.parent.name in ("claude-opus-a-runs","claude-opus-b-runs")
    raw=(directory/"result.txt").read_bytes()
    caps=json.loads((directory/"summary.json").read_bytes())
    prompt=(directory/"prompt.txt").read_bytes()
    packet=json.loads((HERE/"PACKAGE.json").read_bytes())
    assert norm((HERE/"COMMON_BRIEF.md").read_text("utf-8")) in norm(prompt.decode("utf-8-sig"))
    assert packet["zip_sha256"] in prompt.decode("utf-8-sig")
    assert packet["manifest_sha256"] in prompt.decode("utf-8-sig")
    assert len(raw)>600
    put("OPUS_RAW.txt",raw)
    text=raw.decode("utf-8-sig")
    readable=display_legacy(text)
    put("OPUS.md",("# Opus review\n\n"+readable.strip()+"\n").encode())
    doc("OPUS_RECEIPT.json",{"run_id":directory.name,"mode":"read-only agent","requested_model":"claude-opus-5",
        "effort":"xhigh","bridge_summary_sha256":dig((directory/"summary.json").read_bytes()),
        "prompt_file_sha256":dig(prompt),"common_brief_sha256":packet["common_brief_sha256"],"zip_sha256":packet["zip_sha256"],
        "manifest_sha256":packet["manifest_sha256"],"answer_sha256":dig(raw),"answer_bytes":len(raw),
        "answer_file":"OPUS_RAW.txt","readable_file":"OPUS.md","display_encoding_normalized":text!=readable,
        "summary_fields":{k:caps[k] for k in ("status","model","exit_code","stop_reason","is_error") if k in caps}})
    print("Opus answer",len(raw),dig(raw))


def capture_pro():
    sub=json.loads((HERE/"GPTPRO_SUBMISSION.json").read_bytes())
    packet=json.loads((HERE/"PACKAGE.json").read_bytes())
    raw_prompt=(HERE/"GPTPRO_REQUEST.md").read_bytes()
    assert dig(raw_prompt)==sub["prompt_sha256"]
    assert norm((HERE/"COMMON_BRIEF.md").read_text("utf-8")) in norm(raw_prompt.decode())
    log=(HERE/"GPTPRO_STDERR.txt").read_text("utf-8-sig")
    paths=re.findall(r"response recovery record: ([^\r\n]+)",log)
    assert len(paths)==1
    path=Path(paths[0]).resolve()
    assert path.is_relative_to((PROFILE/"recovery").resolve())
    meta=json.loads(path.read_bytes())
    if meta.get("status")!="completed":
        print(meta.get("status"),meta.get("capture_wait_phase"));return 3
    proof=next(s for s in log.splitlines() if "proved selected immediately before send: gpt-6-astra -> 6 Pro" in s)
    assert proof.rstrip().endswith(("6 Pro / GPT-6 / Pro","6 Pro / Latest / Pro"))
    for j,key in enumerate(["zip","manifest"],1):
        assert f"file ready ({j}/2): {Path(packet[key]).name}" in log
    assert "all requested attachment chips individually ready; final full-set recheck passed" in log
    assert meta["workspace"]==sub["workspace"]
    assert meta["submission_fingerprint"]==dig((sub["workspace"]+chr(31)+raw_prompt.decode()).encode())
    assert meta["conversation_url"]=="https://chatgpt.com/c/"+meta["conversation_id"]
    src=Path(meta["answer_path"]).resolve()
    assert src.parent in (ANSWERS.resolve(),path.parent)
    raw=src.read_bytes()
    assert dig(raw)==meta["answer_sha256"] and len(raw)==meta["answer_bytes"] and len(raw)>650
    if meta.get("completion_evidence_path"):
        e=Path(meta["completion_evidence_path"]).resolve()
        assert e.parent==path.parent and dig(e.read_bytes())==meta["completion_evidence_sha256"]
    put("GPTPRO_RAW.txt",raw)
    fmt=meta["answer_format"]
    body=raw.decode("utf-8-sig")
    if fmt=="assistant_accessibility_tree":
        spec=spec_from_file_location("review_capture_renderer",CLEAN)
        mod=module_from_spec(spec);spec.loader.exec_module(mod)
        printable=mod.render(body)
        assert len(printable)>min(900,len(body)*.35)
    else:
        printable=body
    put("GPTPRO.md",("# GPT Pro review\n\n"+printable.strip()+"\n").encode())
    doc("GPTPRO_RECEIPT.json",{"model":"gpt-6-astra","intelligence":"pro","status":meta["status"],
        "workspace":meta["workspace"],"proof_before_send":proof,"both_attachments_ready":True,
        "common_brief_sha256":packet["common_brief_sha256"],"zip_sha256":packet["zip_sha256"],
        "manifest_sha256":packet["manifest_sha256"],"submission_fingerprint":meta["submission_fingerprint"],
        "sent_utc":meta["send_attempted_at_utc"],"completed_utc":meta["completed_at_utc"],
        "conversation_url":meta["conversation_url"],"answer_format":fmt,"answer_sha256":dig(raw),"answer_bytes":len(raw),
        "answer_file":"GPTPRO_RAW.txt","readable_file":"GPTPRO.md","completion_binding":meta.get("completion_binding"),
        "completion_evidence_sha256":meta.get("completion_evidence_sha256")})
    print("GPT Pro answer",len(raw),fmt,dig(raw))
    return 0


if __name__=="__main__":
    if sys.argv[1]=="opus":capture_opus(sys.argv[2])
    else:raise SystemExit(capture_pro())
