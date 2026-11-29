"""Coordinator-side independent verification of finalized worker evidence. Does not retrain."""
from pathlib import Path
import argparse,csv,hashlib,json,re
from datetime import date,datetime,timedelta,timezone
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
SHA=re.compile(r"[a-fA-F0-9]{64}\Z")
CHECK_NAMES={"year","eval_year","score_year","test_year","decision_year","session_year","date_id",
 "decision_minute","decision_utc_minute","entry_utc_minute","session_date","session","utc_close","decision_ms","target_date","trade_date"}

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def datestr(k,v):
    if k in {"year","eval_year","score_year","test_year","decision_year","session_year"}:
        if isinstance(v,(float,int)) and 1950<v<2100:return f"{int(v):04d}"
    if isinstance(v,(date,datetime)):return v.isoformat()[:10]
    if isinstance(v,bytes):v=v.decode("utf-8","replace")
    if isinstance(v,str) and re.match(r"^20\d\d-\d\d-\d\d",v):return v[:10]
    if isinstance(v,(int,float)):
        n=int(v)
        if k=="date_id" and 10000<n<35000:return (date(1970,1,1)+timedelta(days=n)).isoformat()
        if k in {"session","session_date","trade_date","target_date"} and 20000101<=n<21000101:
            return datetime.strptime(str(n),"%Y%m%d").date().isoformat()
        if k in {"decision_minute","decision_utc_minute","entry_utc_minute","utc_close"} and 15778080<n<68374080:
            return datetime.fromtimestamp(n*60,tz=timezone.utc).date().isoformat()
        if k=="decision_ms" and 1e12<n<3e12:return datetime.fromtimestamp(n/1000,tz=timezone.utc).date().isoformat()
    return None

def dates_on_disk(folder):
    audited=[];unindexed=[]
    for p in sorted(folder.rglob("*.parquet")):
        q=pq.ParquetFile(p);candidates={n:i for i,n in enumerate(q.schema.names) if n in CHECK_NAMES};span={}
        for name,i in candidates.items():
            ends=[]
            for j in range(q.num_row_groups):
                stats=q.metadata.row_group(j).column(i).statistics
                if stats and stats.has_min_max:
                    d=datestr(name,stats.max)
                    if d:ends.append(d)
            if ends:
                last=max(ends)
                if last[:4]>="2022":raise ValueError(f"Post-cut date in {p}: {name} {last}")
                span[name]=last
        if span:audited.append(dict(file=str(p.relative_to(folder)),rows=q.metadata.num_rows,last=span))
        else:unindexed.append(str(p.relative_to(folder)))
    return audited,unindexed

def pins_in(folder,m):
    pins={};errors=[]
    def bind(key,val):
        if not isinstance(key,str) or not isinstance(val,str) or not SHA.fullmatch(val):return
        p=Path(key)
        if p.is_absolute():
            if not p.is_relative_to(folder):return
        else:p=folder/p
        if p.is_file():
            canonical=p.resolve()
            if canonical.is_relative_to(folder.resolve()):
                rel=canonical.relative_to(folder.resolve()).as_posix()
                if rel in pins and pins[rel].lower()!=val.lower():errors.append(rel)
                pins[rel]=val.lower()
    def walk(z):
        if isinstance(z,dict):
            for k,v in z.items():
                bind(k,v)
                if isinstance(v,dict) and isinstance(v.get("sha256"),str):bind(k,v["sha256"])
                if isinstance(v,(dict,list)):walk(v)
            path=next((z.get(k) for k in ("file","path","name","relative_path") if isinstance(z.get(k),str)),None)
            if path:bind(path,z.get("sha256") or z.get("hash") or z.get("digest"))
        elif isinstance(z,list):
            for item in z:walk(item)
    walk(m)
    if errors:raise ValueError(errors)
    return pins

def audit(idx):
    found=list(ROOT.glob(f"{int(idx):02d}_*"));assert len(found)==1,found
    folder=found[0];delivery=folder/"DELIVERY.json";source_hash=digest(delivery)
    mf=json.loads(delivery.read_bytes());pins=pins_in(folder,mf)
    if not pins:raise ValueError(f"No locally resolvable digests in {delivery}")
    actual={p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and not any(part.startswith(".") for part in p.relative_to(folder).parts)}
    mismatches=[key for key,h in pins.items() if actual.get(key)!=h]
    if mismatches:raise ValueError((str(folder),mismatches))
    for mandatory in ("PROTOCOL.md","REPORT.md","DELIVERY.json"):
        if mandatory not in actual:raise ValueError((str(folder),mandatory))
    dates,unindexed=dates_on_disk(folder)
    assert digest(delivery)==source_hash
    out=dict(id=int(idx),directory=folder.name,delivery_sha256=source_hash,verified_declared_local_files=len(pins),
      observed_files=len(actual),observed_bytes=sum((folder/k).stat().st_size for k in actual),scope="Hash-verified local artifacts and parquet footer clock checks. Scientific decisions are in the adjacent review.",
      parquet_with_date_stats=len(dates),parquet_with_uninterpreted_date_axis=unindexed,date_checks=dates,local_artifacts=actual)
    dest=ROOT/"reviews"/f"{int(idx):02d}_AUDIT.json";dest.parent.mkdir(exist_ok=True)
    raw=(json.dumps(out,indent=2,sort_keys=True)+"\n").encode()
    if dest.exists():assert dest.read_bytes()==raw,"completed artifacts subsequently changed"
    else:
        with dest.open("xb") as f:f.write(raw)
    print(f"{idx}: {len(pins)} verified manifest hashes, {len(actual)} observed files, {len(dates)} dated tables; {source_hash}")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("ids",nargs="+",type=int)
    for i in ap.parse_args().ids:audit(i)
