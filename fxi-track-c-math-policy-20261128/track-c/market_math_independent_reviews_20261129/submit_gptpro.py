"""One submission of the checked study archive using the configured Pro bridge."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
WORKSPACE = "fxi-track-c-20-independent-20261129"
PYTHON = Path("C:/Users/Ahmed/chatgpt-bridge/.venv/Scripts/python.exe")
BRIDGE = PYTHON.parents[2]/"bridge.py"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    cfg=json.loads((HERE/"PACKAGE.json").read_bytes())
    archive=Path(cfg["file"])
    sidecar=archive.with_suffix(".manifest.json")
    assert sha(archive)==cfg["zip_sha256"] and sha(sidecar)==cfg["manifest_sha256"]
    substantive=(HERE/"COMMON_BRIEF.md").read_text("utf-8").strip()
    question=("Fresh independent review for Ahmed. Both attachments are the same evidence given to the independent reviewer. "
              "Use the targeted ZIP and the separately attached external inventory. "
              f"ZIP SHA-256 {sha(archive)}. Manifest SHA-256 {sha(sidecar)}. "
              "Start with README_GPTPRO_CONTEXT.md, COMMON_BRIEF.md, CURRENT/RESULTS_20.csv and CURRENT/REVIEWS.md. "
              "Interpret the follow-up scores as described in the included reports. If you cannot actually read either attachment, say which one.\n\n"
              +substantive)
    proof={"started_utc":datetime.now(timezone.utc).isoformat(),"workspace":WORKSPACE,"new":True,
           "mode":"gpt-6-astra/pro","zip_sha256":sha(archive),"manifest_sha256":sha(sidecar),
           "common_brief_sha256":sha(HERE/"COMMON_BRIEF.md"),"prompt_sha256":hashlib.sha256(question.encode()).hexdigest()}
    with (HERE/"GPTPRO_SUBMISSION.json").open("x",encoding="utf-8") as f:json.dump(proof,f,indent=2)
    with (HERE/"GPTPRO_REQUEST.md").open("x",encoding="utf-8",newline="\n") as f:f.write(question)
    env=os.environ.copy()
    for key in ("CHATGPT_CDP_URL","CHATGPT_USER_DATA_DIR","CHATGPT_PROFILE_NAME"):env.pop(key,None)
    env["CHATGPT_PROFILE_DIR"]=r"C:\Users\Ahmed\.chatgpt-bot-profile"
    env["PYTHONIOENCODING"]="utf-8"
    args=[str(PYTHON),"-u",str(BRIDGE),"--ws",WORKSPACE,"--new","--model","gpt-6-astra",
          "--intelligence","pro","--zip",str(archive),"--manifest",str(sidecar),
          "--bridge-wait-seconds","60","--upload-timeout-minutes","45","--response-timeout-minutes","90",
          "--keep-open",question]
    with (HERE/"GPTPRO_STDOUT.txt").open("xb") as out, (HERE/"GPTPRO_STDERR.txt").open("xb") as err:
        result=subprocess.run(args,env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    print("Bridge exit",result.returncode)
    return result.returncode
if __name__=="__main__":
    sys.exit(main())
