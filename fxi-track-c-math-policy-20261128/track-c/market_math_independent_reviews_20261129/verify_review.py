"""Validate the common packet, independent receipts, addendum and final comparison."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import zipfile

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"market_math_deep_20261129"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(name):
    return json.loads((HERE/name).read_bytes())


def timevalue(stamp):
    return datetime.fromisoformat(stamp.replace("Z","+00:00"))


def verified_files(followup_received):
    # A later answer and the bridge's live streams are a separate append-only supplement.
    late=set() if followup_received else {"GPTPRO_SUPPLEMENT_STDOUT.txt","GPTPRO_SUPPLEMENT_STDERR.txt",
        "GPTPRO_SUPPLEMENT.aria.txt","GPTPRO_SUPPLEMENT.md","GPTPRO_SUPPLEMENT_RECEIPT.json","GPTPRO_SUPPLEMENT_READABLE.md"}
    return {p.relative_to(HERE).as_posix():p for p in HERE.rglob("*")
            if p.is_file() and p!=HERE/"DELIVERY.json" and p.name not in late and "optional_followup" not in p.relative_to(HERE).parts
            and not any(v.startswith(".") or v=="__pycache__" for v in p.relative_to(HERE).parts)}


def verify():
    pack=read("PACKAGE.json")
    archive=Path(pack["file"])
    assert sha(archive)==pack["zip_sha256"] and sha(archive.with_suffix(".manifest.json"))==pack["manifest_sha256"]
    assert sha(SOURCE/"DELIVERY.json")==pack["source_sha256"]
    external=archive.with_suffix(".manifest.json").read_bytes()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==pack["entry_count"] and z.read("MANIFEST.json")==external
        names=set(z.namelist())
        assert len(names)==pack["entry_count"]
        for m in json.loads(external)["members"]:
            raw=z.read(m["path"])
            assert len(raw)==m["bytes"] and hashlib.sha256(raw).hexdigest()==m["sha256"],m["path"]
        assert len([n for n in names if re.fullmatch(r"CURRENT/\d{2}_\w+/PROTOCOL.md",n)])==20
        assert len([n for n in names if re.fullmatch(r"CURRENT/\d{2}_\w+/REPORT.md",n)])==20
        assert z.read("COMMON_BRIEF.md")== (HERE/"COMMON_BRIEF.md").read_bytes()
        assert not any("TRACK_C_INDEPENDENT" in s or "GPTPRO_INDEPENDENT" in s or "FABLE_INDEPENDENT" in s for s in names)
    first=read("INDEPENDENCE.json")
    for name,h in first["files"].items():assert sha(HERE/name)==h,name
    assert first["fresh_external_results_opened"]==0
    fable,pro=read("FABLE_RECEIPT.json"),read("GPTPRO_RECEIPT.json")
    assert first["fable_run"]==fable["run"] and first["gptpro_workspace"]==pro["workspace"]
    assert fable["model"]=="claude-fable-5" and fable["exit_code"]==0
    assert pro["status"]=="completed" and pro["model"]=="gpt-6-astra" and pro["intelligence"]=="pro"
    assert pro["zip_sha256"]==pack["zip_sha256"] and pro["sidecar_sha256"]==pack["manifest_sha256"] and pro["two_attachments_verified"]
    assert pro["common_brief_sha256"]==fable["common_brief_sha256"]==sha(HERE/"COMMON_BRIEF.md")
    assert sha(HERE/pro["answer_file"])==pro["answer_sha256"] and sha(HERE/"FABLE_INDEPENDENT.md")==fable["saved_response_sha256"]
    assert timevalue(first["utc"])<min(timevalue(fable["finished"]),timevalue(pro["completed_utc"]))
    audit=read("ATTRIBUTION_VERIFIED.json")
    assert audit["fits"]==audit["orders"]==audit["new_labels"]==0 and audit["family_comparisons"]==80
    assert sha(HERE/"ATTRIBUTION_INTERVALS.csv")==audit["intervals_sha256"]
    assert sha(HERE/"ATTRIBUTION_ABSOLUTE.csv")==audit["levels_sha256"]
    for name in ("ATTRIBUTION_READBACK_DESIGN.md","ATTRIBUTION_CONTROL_ADDENDUM.md","INDEPENDENCE.json"):
        assert sha(HERE/name)==audit["existing_files"][name]
    assert sha(HERE/"attribute_saved_scores.py")==audit["script_sha256"]
    supplement=read("SUPPLEMENTAL_PACKAGE.json")
    appendix=Path(supplement["file"])
    sm=appendix.with_suffix(".manifest.json").read_bytes()
    assert sha(appendix)==supplement["zip_sha256"] and hashlib.sha256(sm).hexdigest()==supplement["manifest_sha256"]
    with zipfile.ZipFile(appendix) as z:
        assert z.testzip() is None and len(z.namelist())==supplement["entry_count"] and z.read("MANIFEST.json")==sm
        assert z.read("SUPPLEMENTAL_BRIEF.md")== (HERE/"SUPPLEMENTAL_BRIEF.md").read_bytes()
        for item in json.loads(sm)["members"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest()==item["sha256"]
        for name in z.namelist():
            assert not any(s in name for s in ("FABLE_","GPTPRO_INDEPENDENT","TRACK_C_INDEPENDENT","TRACK_C_AFTER"))
    follow=read("SUPPLEMENT_SUBMISSION.json")
    follow_fable=read("FABLE_SUPPLEMENT_RECEIPT.json")
    handback_state=read("FOLLOWUP_AT_HANDBACK.json")
    received=handback_state["verified_gptpro_supplement"]
    if received:
        follow_pro=read("GPTPRO_SUPPLEMENT_RECEIPT.json")
        assert follow_pro["workspace"]==pro["workspace"] and follow_pro["conversation_url"]==pro["conversation_url"]
        assert follow_pro["status"]=="completed" and follow_pro["intelligence"]=="pro" and follow_pro["model"]==pro["model"]
        assert follow_pro["common_brief_sha256"]==sha(HERE/"SUPPLEMENTAL_BRIEF.md")
        assert follow_pro["zip_sha256"]==supplement["zip_sha256"] and follow_pro["sidecar_sha256"]==supplement["manifest_sha256"]
        assert sha(HERE/follow_pro["answer_file"])==follow_pro["answer_sha256"]
        assert timevalue(follow["utc"])<timevalue(follow_pro["completed_utc"])
    else:
        assert handback_state["first_round_verified"] and handback_state["status"] in ("awaiting_response","ambiguous_send","unverified")
        assert handback_state["conversation"]==pro["conversation_url"] and (HERE/"optional_followup"/"STATUS.md").is_file()
        assert handback_state["supplement_zip"]==supplement["zip_sha256"] and handback_state["two_ready_attachments"]
    assert follow_fable["model"]==fable["model"] and follow_fable["exit_code"]==0 and follow_fable["run"]!=fable["run"]
    assert follow_fable["common_brief_sha256"]==sha(HERE/"SUPPLEMENTAL_BRIEF.md")
    assert sha(HERE/"FABLE_SUPPLEMENT.md")==follow_fable["saved_response_sha256"]
    assert sha(HERE/"TRACK_C_AFTER_ATTRIBUTION.md")==follow["track_c_postcheck_sha256"]
    assert timevalue(follow["utc"])<timevalue(follow_fable["finished"])
    hybrid=read("HYBRID_VERIFIED.json")
    assert hybrid["gptpro_answer_sha256"]==pro["answer_sha256"] and hybrid["contrasts"]==48
    assert hybrid["new_fits"]==hybrid["new_labels"]==0 and hybrid["result_sha256"]==sha(HERE/"HYBRID_INTERVALS.csv")
    matrix=(HERE/"DECISIONS_20.md").read_text("utf-8")
    rows=re.findall(r"^\| (\d\d) \|",matrix,flags=re.M)
    assert list(map(int,rows))==list(range(1,21))
    for name in ("COMPARISON.md","DECISIONS_20.md","ATTRIBUTION_READBACK.md"):
        s=(HERE/name).read_text("utf-8")
        for link in re.findall(r"\]\(([^()]+)\)",s):
            target=link.strip("<>")
            if "://" not in target:assert (HERE/target).is_file(),(name,target)
    return pack,first,fable,pro,supplement,received


def main(seal):
    pack,first,fable,pro,supplement,received=verify()
    files=verified_files(received)
    record={"study":"Three independent reviews of twenty Track C market experiments",
            "source_master":pack["source_sha256"],"common_zip":pack["zip_sha256"],"manifest":pack["manifest_sha256"],
            "supplementary_zip":supplement["zip_sha256"],"supplementary_manifest":supplement["manifest_sha256"],
            "submissions_per_adviser":2,"verified_replies_at_handback":{"GPT_Pro":1+int(received),"Fable":2},
            "three_original_independent_reviews_complete":True,
            "supplement_status_record":"optional_followup/STATUS.md is separate from the immutable handback",
            "unsent_preflight":"The separate unsent_supplement_preflight draft was kept locally. The reviewers received the neutral-source appendix bound by supplementary_zip.",
            "numbered_experiments":20,"submitted_entries":pack["entry_count"],"archive_bytes":pack["bytes"],
            "track_c_sealed_utc":first["utc"],"fable_completed_utc":fable["finished"],"gptpro_completed_utc":pro["completed_utc"],
            "current_opinions_shared_before_seal":False,"research_fits_new":0,"new_target_labels":0,"new_orders":0,
            "files":{k:sha(p) for k,p in sorted(files.items())}}
    path=HERE/"DELIVERY.json"
    if seal and not path.exists():
        with path.open("x",encoding="utf-8",newline="\n") as out:
            json.dump(record,out,indent=2)
            out.write("\n")
    assert read("DELIVERY.json")==record
    print(json.dumps({"status":"PASS","studies":20,"sealed_files":len(files),"zip_entries":pack["entry_count"],"receipt_sha256":sha(path)}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seal",action="store_true")
    main(ap.parse_args().seal)
