"""Package the twenty immutable study reports and their aggregate support for external review."""
import ast
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
SOURCE = LANE / "market_math_deep_20261129"
EXPORT = Path("E:/Python 3.12/gptpro_targeted_fxi_track_c_20_deep_review_20261129.zip")
MASTER = "75435827524ff91227a0f34a7b68104787eb277c75c33a303ba1273674ade498"
CODE_HEAD = "10e4cf1c032222a519db8f633043fbed235f8baf"
HASH = lambda value: hashlib.sha256(value).hexdigest()
TABLES = {
    1:"ENTRY_BOOKS HELD_BOOKS MATCHED_CONTRASTS ENTRY_FORECASTS HELD_FORECASTS",
    2:"PAIRED PRIOR_MATCH SCORECARD SHARED_PAIRED SHARED_SUPPORT SUPPORT DAILY_SENSITIVITY",
    3:"COVERAGE PAIRED PRIOR_USTECH SCORECARD US_MATCH WEEKLY_SUPPORT",
    4:"CALIBRATION CONTRASTS PRIMARY_INTERVALS SCORECARD SUPPORT TERMINAL TIMING",
    5:"CALIBRATION CONTRASTS EXTENSIONS PRIMARY_INTERVALS SCORECARD SUPPORT TRAINING",
    6:"CALIBRATION_SUMMARY COHERENCE COVERAGE DAILY_SCORES PAIRED_NATIVE PAIRED_PHYSICAL SCORES",
    7:"CALIBRATION_SUMMARY COVERAGE ECONOMICS PAIRED_ECONOMICS PAIRED_TIMING SCORECARD",
    8:"COMPARISONS COVERAGE FIT_SUPPORT OBSERVED_RESPONSE PRIOR_POWER SCORES THRESHOLDS",
    9:"BOOK_SCORES CLOCK_SUPPORT FORECAST_SCORES MATCHED_CONTRASTS WATCH_COVERAGE",
    10:"ACTIONS CALIBRATION CONTRASTS DISPOSITION ECONOMIC_INTERVALS FEATURE_SUPPORT GRID_VISITS PRIMARY_INTERVALS SCORECARD SUPPORT",
    11:"COVERAGE ECONOMICS FIT_COVERAGE LEFT36_SCORES PAIRED PAIRED_BOOK SCORES",
    12:"BOOST_PAIRED BOOST_RANKS BOOST_SCORECARD CALIBRATION CLOCK_OVERLAP MONTHLY_SUPPORT ORIGIN_OVERLAP PAIRED RANDOM_LIBRARY RANDOM_RANKS SCORECARD",
    13:"AGE_SUPPORT CROSS_ORIGIN_TIME FIT_SUPPORT ORIGIN_COVERAGE PAIRED_LOG_LOSS PLACEBO_SCORES RANKS SCORES",
    14:"AGE_SCORES CALIBRATION CLOCK_MATCH COVERAGE DEADLINE_PAIRED DEADLINE_RANKS INTERVAL_WEIGHTS PAIRED RANKS SCORECARD SUPPORT_BY_AGE",
    15:"ACTIVATIONS CALIBRATION COVERAGE ECONOMICS FORECAST_SCORES PAIRED_ECONOMICS PAIRED_FORECAST RELIABILITY",
    16:"COVERAGE DIRECT_BASELINES PAIRED_BRIER PAIRED_LOG_LOSS_AND_IDENTITY REHEARSAL_SELECTION SCORES SYNCHRONOUS_COVERAGE TARGET_IDENTITY TRAINING",
    17:"BOOK_LEVELS COMMON_TIMESTAMP COVERAGE FIRST_STAGE_CUTOFFS FORECAST_SCORES PAIRED_BRIER PAIRED_CANDIDATES PAIRED_ECONOMICS SOLVER_SENSITIVITY TRANSFER",
    18:"CARRY_COVERAGE CARRY_REGIMES CARRY_SCORE FORECAST_SCORE GAP_CALIBRATION LABEL_COVERAGE PAIRED_CONTRASTS SEAM_SUPPORT",
    19:"CONTRASTS FORECAST_METRICS ROUTE_BOOKS SUPPORT_AND_ATTRIBUTION",
    20:"CALIBRATION CONTRASTS DISPOSITION ECONOMIC_INTERVALS ECONOMICS PRIMARY_INTERVALS SCORECARD SUPPORT FIT_USA500",
}
TOP = """RESULTS_20.csv REPORT.md REVIEWS.md ASSIGNMENTS.json BRIEF.md REVIEW_STANDARD.md
REPRODUCE.md SOURCE_MAP.md COORDINATION.md FINAL_BATCH_INPUTS.md EW_SOURCE_USE.md PROJECT_FEATURE_AUDIT.json
NATIVE_SOURCE_AUDIT.json REVIEW_FINDINGS.png TIMING_AND_EXITS.png check_batch_one.py check_batch_two.py
check_batch_three.py check_batch_four.py post_review_recount.py verify_deep.py project_features.py
context_features.py native_sources.py review_held_stack.py review_event_rates.py reviews/OPUS_FINAL.txt
reviews/OPUS_DELTA.txt reviews/MATH_NUMERIC.json reviews/POST_REVIEW_CHECKS.json""".split()
CONTEXT = {
    "market_math_wave1_20261129": ["REPORT.md", "REVIEWED_20.csv", "GCC_COVERAGE.csv"],
    "market_math_research_agenda_shopster_20261129": ["EXPERIMENTS_01_20.csv", "ATTRIBUTION.md", "EQUITY_EXTENSION.md", "SHOPSTER_ADDITIONS.md"],
    "adr_leg_experiment_20261129_r2": ["REPORT.md"],
    "stochastic_math": ["REPORT.md", "RESEARCH_LIST.md"],
    "zeta_sat_transfer": ["REPORT.md"],
}
SUPPLEMENTS = ["physical_capacity_review","event_calendar_review","stack_solver_review","native_timing"]
SECRET = re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|(?<![A-Za-z0-9])(?:sk-proj-|ghp_|github_pat_|xox[bp]-)[A-Za-z0-9_-]{18,}|AKIA[A-Z0-9]{16}")


def stable(path):
    a = path.read_bytes()
    if path.read_bytes() != a:
        raise ValueError(f"Source changed during preparation: {path}")
    return a


def put_file(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Output already exists with different bytes: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def run():
    master_file = SOURCE/"DELIVERY.json"
    master_bytes = stable(master_file)
    assert HASH(master_bytes) == MASTER
    master = json.loads(master_bytes)
    members, origins = {}, {}
    def add(name, data, expected, origin):
        if HASH(data) != expected or name in members:
            raise ValueError(name)
        if not (0 < len(data) < 8*1024*1024) or SECRET.search(data):
            raise ValueError(f"Disclosure screen: {name}")
        if name.endswith(".py"):
            ast.parse(data.decode("utf-8-sig"), filename=name)
        if name.endswith(".json"):
            json.loads(data)
        members[name] = data
        origins[name] = origin
    def current(name):
        add("CURRENT/"+name, stable(SOURCE/name), master["files"][name], "Final Track C master file inventory")
    def historical_files(dname, filenames):
        folder = LANE/dname
        mf = json.loads(stable(folder/"DELIVERY.json"))
        pins = mf.get("files",mf.get("files_sha256",{}))
        for name in filenames:
            entry = pins[name]
            expected = entry["sha256"] if isinstance(entry,dict) else entry
            add(f"CONTEXT/{dname}/{name}",stable(folder/name),expected,f"Prior Track C package {dname}")
    for text_file in ("README_GPTPRO_CONTEXT.md","COMMON_BRIEF.md"):
        data = stable(HERE/text_file)
        add(text_file,data,HASH(data),"New common reviewer material")
    add("CURRENT/DELIVERY.json",master_bytes,MASTER,"Original verified master receipt")
    for name in TOP: current(name)
    for i in range(1,5): current(f"reviews/BATCH_{i}.md")
    for name in sorted(master["files"]):
        if re.fullmatch(r"reviews/\d{2}_(?:RECOUNT|POST_RECOUNT)\.json",name):
            current(name)
    for i in range(1,21):
        item = master["experiments"][str(i)]
        dirname = item["directory"]
        p = SOURCE/dirname
        audit_path = f"reviews/{i:02}_AUDIT.json"
        raw = stable(SOURCE/audit_path)
        assert HASH(raw) == master["files"][audit_path]
        pins = json.loads(raw)["local_artifacts"]
        assert pins["DELIVERY.json"] == item["delivery_sha256"]
        names = ["PROTOCOL.md","REPORT.md","DELIVERY.json"]
        names += [field+".csv" for field in TABLES[i].split()]
        names += sorted(q.name for q in p.glob("*.py"))
        for name in names:
            add(f"CURRENT/{dirname}/{name}",stable(p/name),pins[name],f"Original study {i:02} verified file inventory")
    for dirname in SUPPLEMENTS:
        for name in sorted(master["files"]):
            path = Path(name)
            if path.parent.as_posix() == dirname and (path.suffix in {".md",".csv",".py"} or path.name=="DELIVERY.json"):
                current(name)
    for dirname,names in CONTEXT.items():
        historical_files(dirname,names)
    inventory = [{"path":n,"sha256":HASH(value),"bytes":len(value),"source":origins[n]}
                 for n,value in members.items()]
    manifest = {"name":"Track C · all twenty deeper experiments and review checks","format":1,
                "source_delivery_sha256":MASTER,"source_repo_head":CODE_HEAD,"experiments":list(range(1,21)),
                "supplemental_directories":SUPPLEMENTS,"members":inventory,
                "exclusions":"Raw price/quote tapes, individual watch/transaction ledgers and array/model binaries are omitted. No current independent opinions included."}
    sidecar = (json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as pack:
        for name, value in [*list(members.items())[:2],("MANIFEST.json",sidecar),*list(members.items())[2:]]:
            info=zipfile.ZipInfo(name,date_time=(2026,11,29,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            pack.writestr(info,value)
    zipped=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(zipped)) as check:
        assert check.testzip() is None and check.read("MANIFEST.json")==sidecar
        assert len(check.namelist())==len(members)+1
        for m in inventory:assert HASH(check.read(m["path"]))==m["sha256"]
        longest=max(map(len,check.namelist()))
        assert longest < 180
    package_sha=HASH(zipped)
    put_file(EXPORT,zipped)
    put_file(EXPORT.with_suffix(".manifest.json"),sidecar)
    put_file(EXPORT.with_suffix(".sha256.txt"),(package_sha+"  "+EXPORT.name+"\n").encode())
    receipt = {"file":str(EXPORT),"zip_sha256":package_sha,"manifest_sha256":HASH(sidecar),
               "source_sha256":MASTER,"entry_count":len(members)+1,"bytes":len(zipped),"uncompressed_evidence_bytes":sum(map(len,members.values())),
               "largest_path":longest,"numbered_studies":len(TABLES),"protocols":20,"reports":20,"supplements":SUPPLEMENTS,
               "source_repo_head":CODE_HEAD,"investment_or_market_runs":0}
    put_file(HERE/"PACKAGE.json",(json.dumps(receipt,indent=2)+"\n").encode())
    print(json.dumps(receipt))

if __name__=="__main__":
    run()
