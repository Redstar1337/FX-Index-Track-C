"""Build the common, source-bound reviewer packet from local Track C evidence."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import ast
import io
import json
import re
import zipfile

HERE=Path(__file__).resolve().parent
LANE=HERE.parent
SOURCE=LANE/"market_math_deep_20261129"
OUT=Path("E:/Python 3.12/gptpro_targeted_fxi_track_c_taylor_revisit_20261129.zip")
DATA={
    "taylor": (LANE/"ustech_5m_discrete_taylor_nomination_20261129","1523e43b8e0dbbf880d7c2f0d7a294372dede313113ccc25b45eabde510eabff",
        "REPORT.md PROTOCOL.md CANDIDATES.csv FOLD_CONTRASTS.csv OOF_CELLS.csv SPARSE_COEFFICIENTS.csv NOMINATIONS.json MODELS.json "
        "PROBABILITY_LEVELS.csv PAIRED_INTERVALS.csv RELIABILITY.csv FEATURE_SUPPORT.csv CASH_LEVELS.csv CASH_INTERVALS.csv "
        "VERIFICATION.json CALIBRATION_READBACK.json learn.py source.py common.py labels.py grade.py"),
    "context/reward_risk":(LANE/"ustech_5m_reward_risk_search_20261129","ff2afd67f444ee6ae9961ac405e24bcd5ef6b568df31e0601b75305931127ac1",
        "REPORT.md GEOMETRY_SEARCH_2019.csv reach/SCORES.csv reach/INTERVALS.csv"),
    "context/move_confirmation":(LANE/"ustech_5m_move_confirmation_2022_2023_run_20261129","2f1e6bdf86e62f79933458a904f4637fa1c66a83802f41f68eab77b2a13d2236",
        "REPORT.md INTERVALS.csv"),
    "context/grouping":(LANE/"ustech_5m_grouped_alerts_20261129","32a33ab44f5b4c010bb48b6681b1b12eeb5428f9efe1cb01a02baa1552cd8028",
        "REPORT.md TIMING_LEVELS.csv"),
    "context/deep":(SOURCE,"75435827524ff91227a0f34a7b68104787eb277c75c33a303ba1273674ade498","RESULTS_20.csv"),
}
SECRET=re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|(?<![A-Za-z0-9])(?:sk-proj-|ghp_|github_pat_|xox[bp]-)[A-Za-z0-9_-]{18,}|AKIA[A-Z0-9]{16}")


def stable(path):
    value=path.read_bytes()
    assert value==path.read_bytes(),path
    return value


def digest(value):
    return sha256(value).hexdigest()


def put(path,value):
    with path.open("xb") as f:
        f.write(value)


def build():
    ds=DATA.copy()
    parent=stable(SOURCE/"DELIVERY.json")
    assert digest(parent)==DATA["context/deep"][1]
    for n in ["7","15","17"]:
        meta=json.loads(parent)["experiments"][n]
        name=meta["directory"]
        ds["context/"+name]=(SOURCE/name,meta["delivery_sha256"],"REPORT.md PROTOCOL.md"+(" score.py" if n=="7" else ""))
    members={}
    origins={}
    source_digests={}
    for name in ["README_GPTPRO_CONTEXT.md","COMMON_BRIEF.md"]:
        members[name]=stable(HERE/name);origins[name]="review"
    for dest,(d,expected,names) in ds.items():
        raw=stable(d/"DELIVERY.json")
        assert digest(raw)==expected,(d,expected,digest(raw))
        source_digests[dest]=expected
        filemap=json.loads(raw)["files"]
        for name in names.split():
            path=d/name
            v=stable(path)
            assert digest(v)==filemap[name] and path.suffix in [".csv",".md",".py",".json"] and len(v)<250_000,path
            assert not SECRET.search(v),path
            if path.suffix==".py":ast.parse(v)
            if path.suffix==".json":json.loads(v)
            key=dest+"/"+name
            members[key]=v;origins[key]=path.relative_to(LANE).as_posix()
    inv={"name":"Track C independent recommendations after the Taylor test","format":1,
         "research_git":"10e4cf1c032222a519db8f633043fbed235f8baf","source_deliveries":source_digests,
         "members":[{"path":k,"source":origins[k],"bytes":len(v),"sha256":digest(v)} for k,v in members.items()]}
    manifest=(json.dumps(inv,ensure_ascii=False,indent=2)+"\n").encode()
    buff=io.BytesIO()
    with zipfile.ZipFile(buff,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for n,v in [*list(members.items())[:2],("MANIFEST.json",manifest),*list(members.items())[2:]]:
            zi=zipfile.ZipInfo(n,date_time=(2026,11,29,0,0,0))
            zi.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(zi,v)
    zipped=buff.getvalue()
    with zipfile.ZipFile(io.BytesIO(zipped)) as z:
        assert z.testzip() is None and z.read("MANIFEST.json")==manifest
        assert len(z.namelist())==len(members)+1 and len(set(z.namelist()))==len(z.namelist())
        for k,v in members.items():
            assert z.read(k)==v and '..' not in Path(k).parts and not Path(k).is_absolute()
        longest=max(map(len,z.namelist()));assert longest<180
    side=OUT.with_suffix(".manifest.json")
    checkfile=OUT.with_suffix(".sha256.txt")
    assert not any(p.exists() for p in [OUT,side,checkfile])
    put(OUT,zipped);put(side,manifest);put(checkfile,(digest(zipped)+"  "+OUT.name+"\n").encode())
    rec={"utc":datetime.now(timezone.utc).isoformat(),"zip":str(OUT),"manifest":str(side),"zip_sha256":digest(zipped),
        "manifest_sha256":digest(manifest),"members_including_manifest":len(members)+1,"compressed_bytes":len(zipped),
        "max_archive_path":longest,"common_brief_sha256":digest(members["COMMON_BRIEF.md"]),
        "source_deliveries":source_digests,"price_data_supplied":False}
    put(HERE/"PACKAGE.json",(json.dumps(rec,indent=2)+"\n").encode())
    print(json.dumps({k:rec[k] for k in ["zip_sha256","manifest_sha256","members_including_manifest","compressed_bytes","max_archive_path"]}))


if __name__=="__main__":
    build()
