"""Read the named data catalogs, CSV headers and Parquet schemas. Read no trade rows."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pyarrow.parquet as pq


PATTERNS = ["*.dbn", "*.dbn.zst", "*.pcap", "*.pcap.zst", "*.pcapng", "*.scid",
            "NQ*.Last*", "glbx-mdp3*", "nq*trades*", "NQ*trades*", "*.ntd"]


def inventory(root):
    if not root.is_dir():
        return {"directory_available": False}
    flags = [arg for pattern in PATTERNS for arg in ("-g", pattern)]
    run = subprocess.run(["rg","--files","--hidden","--no-ignore",str(root),*flags],
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if run.returncode not in (0,1) or run.stderr:
        raise RuntimeError(f"Could not inventory {root.name}: {run.stderr.decode(errors='replace')[:180]}")
    names = [Path(line).relative_to(root).as_posix() for line in run.stdout.decode("utf8").splitlines()]
    # A name match requires examination under the date boundary before it can qualify.
    return {"directory_available":True, "matching_names":len(names), "matched_basenames":[Path(n).name for n in names]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fx-root",type=Path,default=Path("H:/FX-Index-Research"))
    parser.add_argument("--evidence-root",type=Path,default=Path("H:/FX-Index-Research-evidence"))
    parser.add_argument("--platform-db",type=Path,default=Path.home()/"Documents/NinjaTrader 8/db")
    parser.add_argument("--confluence-data",type=Path,default=Path("E:/Confluence/data"))
    parser.add_argument("--downloads",type=Path,default=Path.home()/"Downloads")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    native=args.evidence_root/"fast-trend-sweep-20261126/milestones/native-nq-zero-lag-replay-20261126"
    check=[]
    for name in ("SOURCE_NQ","CHECK_NQ","CHECK_MNQ"):
        meta=native/(name+".json");raw=meta.read_bytes()
        assert raw==meta.read_bytes()
        m=json.loads(raw)
        source=native/m["filename"]
        if source.suffix==".parquet":
            columns=pq.ParquetFile(source).schema.names
            assert columns==["ts","symbol","open","high","low","close","volume"]
        else:
            with source.open("rb") as stream:
                columns=stream.readline(256).decode("utf-8-sig").strip().split(",")
            assert columns==["Date","Time","Open","High","Low","Close","Volume"]
        check.append({"catalog":meta.name,"catalog_sha256":sha256(raw).hexdigest(),"source_artifact":source.name,
                      "original_source":m["repo"],"original_version":m["commit"],
                      "prior_source_digest":m["sha256"],"observed_bytes":source.stat().st_size,
                      "columns":columns,"schema_read_only":True})
        assert source.stat().st_size==m["bytes"]
    cfd=args.fx_root/"data/derived/shopster/cfd-paired-m1-development-20261122/bars-NQ.parquet"
    cfd_columns=pq.ParquetFile(cfd).schema.names
    assert set(cfd_columns)=={"minute_ms",*(side+"_"+key for side in ("bid","ask")
                                            for key in ("open","high","low","close","volume"))}
    cache_dirs={}
    for name in ("tick","replay"):
        path=args.platform_db/name
        cache_dirs[name]={"exists":path.is_dir(),"entries":len(list(path.iterdir())) if path.is_dir() else None}
    inventories={key:inventory(path) for key,path in {
        "FX project data":args.fx_root/"data", "platform database":args.platform_db,
        "chart application data":args.confluence_data, "project owner download area":args.downloads}.items()}
    result={"checked_utc":datetime.now(timezone.utc).isoformat(),"native_catalogs":check,
            "ustech_cfd_columns":cfd_columns,"platform_cache":cache_dirs,
            "candidate_filename_patterns":PATTERNS,"candidate_filename_census":inventories,
            "local_qualified_nq_aggressor_transaction_sources":0,
            "limitations":"Scoped to the named project sources and common event-file names. Other holdings and provider entitlements were not established.",
            "new_market_price_or_event_rows_read":0,"provider_purchases":0}
    if any(v.get("matching_names",0)>0 for v in inventories.values()) or any(v["entries"] for v in cache_dirs.values()):
        raise ValueError("Additional candidate material requires review before a feasibility verdict.")
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print("Checked three registered native tapes and four candidate-file locations.")


if __name__ == "__main__":
    main()
