"""Record the status of the optional second Pro reply when handing back the three completed reviews."""
from datetime import datetime,timezone
import json
from pathlib import Path
from archive_supplement import HERE,snapshot,sha

def main():
    pro=json.loads((HERE/"GPTPRO_RECEIPT.json").read_bytes())
    sub=json.loads((HERE/"SUPPLEMENTAL_PACKAGE.json").read_bytes())
    log=(HERE/"GPTPRO_SUPPLEMENT_STDERR.txt").read_text("utf-8-sig")
    rec=snapshot()
    proofs=[line for line in log.splitlines() if "proved selected immediately before send: gpt-6-astra -> 6 Pro" in line]
    assert len(proofs)==1 and rec["conversation_url"]==pro["conversation_url"]
    name=Path(sub["file"]).name
    manifest=Path(sub["file"]).with_suffix(".manifest.json").name
    ready=all(text in log for text in (f"file ready (1/2): {name}",f"file ready (2/2): {manifest}",
                                      "all requested attachment chips individually ready; final full-set recheck passed"))
    assert ready
    receipt=HERE/"GPTPRO_SUPPLEMENT_RECEIPT.json"
    has_answer=rec["status"]=="completed" and receipt.exists()
    if has_answer:assert json.loads(receipt.read_bytes())["answer_sha256"]==rec["answer_sha256"]
    outcome={"frozen_utc":datetime.now(timezone.utc).isoformat(),"first_round_verified":pro["status"]=="completed",
             "first_round_answer_sha256":pro["answer_sha256"],"verified_gptpro_supplement":has_answer,
             "status":rec["status"],"capture_phase":rec.get("capture_wait_phase"),"conversation":pro["conversation_url"],
             "supplement_zip":sub["zip_sha256"],"two_ready_attachments":ready,"proved_route":proofs[0],
             "send_attempted_utc":rec["send_attempted_at_utc"],"new_fingerprint":rec["submission_fingerprint"],
             "capture_status_path":"optional_followup/STATUS.md","resubmissions":0}
    target=HERE/"FOLLOWUP_AT_HANDBACK.json"
    if target.exists():
        print(target.read_text("utf-8"));return
    with target.open("x",encoding="utf-8",newline="\n") as file:json.dump(outcome,file,indent=2);file.write("\n")
    print(outcome["status"],has_answer,sha(target))
if __name__=="__main__":main()
