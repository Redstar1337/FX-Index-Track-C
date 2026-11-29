"""Send a single verified independent GPT Pro request via the configured bridge."""
from pathlib import Path
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
import subprocess

HERE=Path(__file__).resolve().parent
BRIDGE=Path("C:/Users/Ahmed/chatgpt-bridge/bridge.py")
PY=BRIDGE.parent/".venv/Scripts/python.exe"
WS="fxi-track-c-taylor-revisit-20261129"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    cfg=json.loads((HERE/"PACKAGE.json").read_bytes())
    package,manifest=Path(cfg["zip"]),Path(cfg["manifest"])
    assert digest(package)==cfg["zip_sha256"] and digest(manifest)==cfg["manifest_sha256"]
    brief=(HERE/"COMMON_BRIEF.md").read_text(encoding="utf-8").strip()
    msg=("Fresh independent research review requested by Ahmed. The targeted evidence ZIP and a separately uploaded identical external manifest are the same materials supplied to the other reviewer. "
         f"ZIP SHA-256 {cfg['zip_sha256']}. External manifest SHA-256 {cfg['manifest_sha256']}. "
         "Please inspect the two attachments and selected primary results in place, state if either is unreadable, and give your own judgment.\n\n"+brief)
    with (HERE/"GPTPRO_REQUEST.md").open("x",encoding="utf-8",newline="\n") as f:f.write(msg)
    sub={"utc":datetime.now(timezone.utc).isoformat(),"workspace":WS,"fresh":True,"model":"gpt-6-astra","intelligence":"pro",
         "prompt_sha256":sha256(msg.encode()).hexdigest(),"common_brief_sha256":cfg["common_brief_sha256"],
         "zip_sha256":cfg["zip_sha256"],"manifest_sha256":cfg["manifest_sha256"]}
    with (HERE/"GPTPRO_SUBMISSION.json").open("x",encoding="utf-8",newline="\n") as f:json.dump(sub,f,indent=2)
    env=os.environ.copy()
    for k in ("CHATGPT_CDP_URL","CHATGPT_USER_DATA_DIR","CHATGPT_PROFILE_NAME"):
        env.pop(k,None)
    env["CHATGPT_PROFILE_DIR"]=r"C:\Users\Ahmed\.chatgpt-bot-profile"
    env["PYTHONIOENCODING"]="utf-8"
    argv=[str(PY),"-u",str(BRIDGE),"--ws",WS,"--new","--model","gpt-6-astra","--intelligence","pro",
          "--zip",str(package),"--manifest",str(manifest),"--bridge-wait-seconds","60","--upload-timeout-minutes","45",
          "--response-timeout-minutes","90","--keep-open",msg]
    with (HERE/"GPTPRO_STDOUT.txt").open("xb") as out,(HERE/"GPTPRO_STDERR.txt").open("xb") as err:
        res=subprocess.run(argv,env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    print("GPT Pro bridge exited",res.returncode,flush=True)
    return res.returncode


if __name__=="__main__":
    raise SystemExit(main())
