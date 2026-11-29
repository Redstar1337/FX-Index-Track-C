"""Send this follow-up once to the existing verified GPT Pro research chat."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BRIDGE = Path("C:/Users/Ahmed/chatgpt-bridge")
WORKSPACE = "fxi-track-c-taylor-revisit-20261129"
CHAT_ID = "6b0c63cf-6448-83ed-9787-717ef646fae1"


def main():
    info = json.loads((HERE / "PACKAGE.json").read_bytes())
    for key in ("zip", "manifest"):
        assert sha256(Path(info[key]).read_bytes()).hexdigest() == info[key + "_sha256"]
    argv = [str(BRIDGE / ".venv/Scripts/python.exe"), "-u", str(BRIDGE / "bridge.py"), "--ws", WORKSPACE]
    env = os.environ.copy()
    for key in ("CHATGPT_CDP_URL", "CHATGPT_USER_DATA_DIR", "CHATGPT_PROFILE_NAME"):
        env.pop(key, None)
    env["CHATGPT_PROFILE_DIR"] = "C:/Users/Ahmed/.chatgpt-bot-profile"
    env["PYTHONIOENCODING"] = "utf-8"
    assert subprocess.check_output(argv + ["--show-id"], env=env, text=True).strip() == CHAT_ID
    brief = (HERE / "COMMON_BRIEF.md").read_text(encoding="utf-8").strip()
    prompt = ("Continue this Track C discussion. Both previously proposed follow-ups have now run and been independently verified. "
              "The new targeted ZIP contains their results and historical alternatives, and the identical external manifest is attached separately. "
              "Use the newer evidence to update the research decision. You have not been given the other reviewer's opinion. "
              "Please inspect the named reports and give your own answer. "
              f"ZIP SHA-256 {info['zip_sha256']}. Manifest SHA-256 {info['manifest_sha256']}.\n\n" + brief)
    with (HERE / "GPTPRO_REQUEST.md").open("xb") as f:
        f.write(prompt.encode())
    record = dict(utc=datetime.now(timezone.utc).isoformat(), workspace=WORKSPACE, chat_id=CHAT_ID,
                  model="gpt-6-astra", intelligence="pro", fresh=False, prompt_sha256=sha256(prompt.encode()).hexdigest(),
                  common_brief_sha256=info["common_brief_sha256"], zip_sha256=info["zip_sha256"], manifest_sha256=info["manifest_sha256"])
    with (HERE / "GPTPRO_SUBMISSION.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    argv += ["--model", "gpt-6-astra", "--intelligence", "pro", "--zip", info["zip"], "--manifest", info["manifest"],
             "--bridge-wait-seconds", "60", "--upload-timeout-minutes", "45", "--response-timeout-minutes", "90", "--keep-open", prompt]
    with (HERE / "GPTPRO_STDOUT.txt").open("xb") as out, (HERE / "GPTPRO_STDERR.txt").open("xb") as err:
        res = subprocess.run(argv, env=env, stdout=out, stderr=err, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
