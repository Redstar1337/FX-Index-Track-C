"""A targeted appendix containing only the common question, code and arithmetic results."""
import ast
import io
import json
from pathlib import Path
import zipfile
from build_review_packet import HERE,EXPORT,stable,HASH,SECRET,put_file

NAMES = ["SUPPLEMENTAL_BRIEF.md","ATTRIBUTION_READBACK.md","ATTRIBUTION_READBACK_DESIGN.md",
         "ATTRIBUTION_CONTROL_ADDENDUM.md","ATTRIBUTION_INTERVALS.csv","ATTRIBUTION_ABSOLUTE.csv",
         "ATTRIBUTION_VERIFIED.json","attribute_saved_scores.py","HYBRID_INTERVALS.csv"]
def main():
    archive=EXPORT.with_name("gptpro_targeted_fxi_track_c_20_direction_attribution_20261129.zip")
    readme=("Track C supplemental evidence. Read SUPPLEMENTAL_BRIEF.md first. The original sealed master "
            "is 75435827524ff91227a0f34a7b68104787eb277c75c33a303ba1273674ade498. "
            "This appendix contains aggregate arithmetic on the previously issued forecasts. "
            "Both reviewers receive the same appendix. It excludes the reviewers’ recommendations, individual predictions, "
            "market records and trading data. The code gives the calculation and original local input paths.\n").encode()
    members={"README_GPTPRO_CONTEXT.md":readme,**{n:stable(HERE/n) for n in NAMES}}
    method=("For each already issued forecast, retain the additive model's middle probability and total outside "
            "probability. Split its outside probability using the earlier-selected single head's conditional up probability. "
            "Compare additive and hybrid with three-way Brier and log loss, equally weighted by session. "
            "Give unresolved issued rows their least and greatest compatible difference. Check resolved log-loss differences "
            "against the previously derived conditional-sign contribution across all clocks. Use one family of 48 pooled "
            "contrasts over the same four views and two solver states. No new labels or fits. The accompanying exported "
            "source omits the two reviewer-receipt checks and their output reference so the authors of the request remain blind.\n")
    source=stable(HERE/"hybrid_direction_check.py").decode()
    start=source.index("    pro=json.loads")
    end=source.index("    first=json.loads",start)
    source=source[:start]+source[end:]
    source=source.replace(',"gptpro_answer_sha256":pro["answer_sha256"]',"")
    source=source.replace('HERE/"HYBRID_CHECK_DESIGN.md"','HERE/"HYBRID_METHOD.md"')
    assert "GPTPRO" not in source and "gptpro" not in source
    members["HYBRID_METHOD.md"]=method.encode()
    members["hybrid_direction_check.py"]=source.encode()
    proof=json.loads(stable(HERE/"HYBRID_VERIFIED.json"))
    public_proof={k:proof[k] for k in ("result_sha256","contrasts","new_fits","new_labels")}
    public_proof["audited_local_source_sha256"]=proof["code_sha256"]
    members["HYBRID_SCORE_RECEIPT.json"]=(json.dumps(public_proof,indent=2)+"\n").encode()
    for n,b in members.items():
        assert not SECRET.search(b)
        if n.endswith(".py"):ast.parse(b.decode("utf-8"))
        if n.endswith(".json"):json.loads(b)
    # The design and verification refer to a source review by digest. No answer text enters this packet.
    meta={"study":"Track C saved-score attribution appendix","first_zip_sha256":json.loads((HERE/"PACKAGE.json").read_bytes())["zip_sha256"],
          "members":[{"path":n,"sha256":HASH(b),"bytes":len(b)} for n,b in members.items()]}
    manifest=(json.dumps(meta,indent=2)+"\n").encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for n,b in [*list(members.items())[:2],("MANIFEST.json",manifest),*list(members.items())[2:]]:
            zi=zipfile.ZipInfo(n,(2026,11,29,0,0,0))
            zi.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(zi,b)
    zipdata=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(zipdata)) as z:
        assert z.testzip() is None and z.read("MANIFEST.json")==manifest
        assert all(z.read(n)==b for n,b in members.items())
    put_file(archive,zipdata)
    put_file(archive.with_suffix(".manifest.json"),manifest)
    put_file(archive.with_suffix(".sha256.txt"),(HASH(zipdata)+"  "+archive.name+"\n").encode())
    receipt={"file":str(archive),"zip_sha256":HASH(zipdata),"manifest_sha256":HASH(manifest),"entry_count":len(members)+1,
             "bytes":len(zipdata),"common_brief_sha256":HASH(members["SUPPLEMENTAL_BRIEF.md"])}
    put_file(HERE/"SUPPLEMENTAL_PACKAGE.json",(json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps(receipt))
if __name__=="__main__":main()
