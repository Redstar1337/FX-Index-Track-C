"""One data-only follow-up in the same verified Pro conversation."""
from submit_gptpro import HERE,WORKSPACE,PYTHON,BRIDGE,sha
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import subprocess
import sys

def main():
    packet=json.loads((HERE/"SUPPLEMENTAL_PACKAGE.json").read_bytes())
    old=json.loads((HERE/"GPTPRO_RECEIPT.json").read_bytes())
    profile=Path("C:/Users/Ahmed/.chatgpt-bot-profile")
    state=json.loads((profile/f"bridge_state_{WORKSPACE}.json").read_bytes())
    assert state["model_slug"]==old["model"] and state["intelligence"]==old["intelligence"] and state["selection_verified"] is True
    assert "https://chatgpt.com/c/"+state["conversation_id"]==old["conversation_url"]
    bundle=Path(packet["file"])
    manifest=bundle.with_suffix(".manifest.json")
    assert sha(bundle)==packet["zip_sha256"] and sha(manifest)==packet["manifest_sha256"]
    brief=(HERE/"SUPPLEMENTAL_BRIEF.md").read_text("utf-8").strip()
    prompt=("Please continue your original independent Track C review in this chat. I am adding only supplemental empirical results. "
            "The targeted ZIP and its separate inventory contain the relevant aggregate tables and method. "
            f"ZIP SHA-256 {sha(bundle)}, external manifest SHA-256 {sha(manifest)}. "
            "Read selected members in place; if a tool times out, use the included figures below.\n\n"+brief)
    with (HERE/"GPTPRO_SUPPLEMENT_REQUEST.md").open("x",encoding="utf-8",newline="\n") as f:f.write(prompt)
    with (HERE/"SUPPLEMENT_SUBMISSION.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump({"utc":datetime.now(timezone.utc).isoformat(),"workspace":WORKSPACE,"conversation":old["conversation_url"],
                   "track_c_postcheck_sha256":sha(HERE/"TRACK_C_AFTER_ATTRIBUTION.md"),
                   "common_brief_sha256":sha(HERE/"SUPPLEMENTAL_BRIEF.md"),
                   "zip_sha256":sha(bundle),"manifest_sha256":sha(manifest)},f,indent=2)
    env=os.environ.copy()
    for key in ("CHATGPT_CDP_URL","CHATGPT_USER_DATA_DIR","CHATGPT_PROFILE_NAME"):env.pop(key,None)
    env["CHATGPT_PROFILE_DIR"]=str(profile)
    env["PYTHONIOENCODING"]="utf-8"
    argv=[str(PYTHON),"-u",str(BRIDGE),"--ws",WORKSPACE,"--model","gpt-6-astra","--intelligence","pro","--zip",str(bundle),
          "--manifest",str(manifest),"--upload-timeout-minutes","45","--response-timeout-minutes","90","--keep-open",prompt]
    with (HERE/"GPTPRO_SUPPLEMENT_STDOUT.txt").open("xb") as out,(HERE/"GPTPRO_SUPPLEMENT_STDERR.txt").open("xb") as err:
        result=subprocess.run(argv,env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    print("Bridge exit",result.returncode)
    return result.returncode

if __name__=="__main__":sys.exit(main())
