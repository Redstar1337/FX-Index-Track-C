"""Create-only evidence and checks for the USTech geometry study."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"inputs/PREFIX.parquet"
TARGETS=(.05,.10,.15,.20,.25,.30,.40)
STOPS=(.05,.10,.20,"struct")
EXPIRIES=(30,60)


def geometry(i):
    i=int(i)
    if not 0<=i<56:
        raise ValueError(i)
    return TARGETS[i//8],STOPS[(i//2)%4],EXPIRIES[i%2]


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check(path,h):
    if sha(path)!=h:
        raise ValueError(f"Source digest mismatch: {path}")


def read(path):
    return json.loads(Path(path).read_bytes())


def json_out(path,data):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def csv_out(path,data):
    with Path(path).open("x",encoding="utf-8",newline="") as f:
        data.to_csv(f,index=False,float_format="%.17g",lineterminator="\n")


def parquet_out(path,data):
    with Path(path).open("xb") as f:
        data.to_parquet(f,index=False,compression="zstd")


def seal(name,paths,**more):
    files={Path(p).relative_to(ROOT).as_posix():sha(p) for p in paths}
    json_out(ROOT/name,{"utc":datetime.now(timezone.utc).isoformat(),"files":files,**more})


def verify(path):
    p=Path(path)
    if not p.is_absolute():
        p=ROOT/p
    obj=read(p)
    for k,h in obj["files"].items():
        k=Path(k)
        if k.is_absolute():
            raise ValueError("Absolute output index in a study receipt")
        candidates=[candidate for candidate in [p.parent/k,ROOT/k] if candidate.is_file()]
        if not candidates:
            raise FileNotFoundError(k)
        if len(set(x.resolve() for x in candidates))!=1:
            raise ValueError(f"Ambiguous binding: {k}")
        check(candidates[0],h)
    return obj
