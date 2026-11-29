"""Bind the historical inputs and export the two approved EW Git blobs."""

from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parent
LANE = ROOT.parent
MAIN = Path("H:/FX-Index-Research")
EVIDENCE = LANE.parent.parent
EW = Path("E:/Ewaves")
EW_REV = "f8013913a5e61c3895dd79706a03f0c01aa1365d"
FX_REV = "10e4cf1c032222a519db8f633043fbed235f8baf"
CALENDAR = EVIDENCE / "fxi-track-b-cash-close-20261128/track-b/CALENDAR_ROSTER.csv"
RAW = MAIN / "data/derived/shopster"
SYMBOLS = {"EURUSD":"EURUSD", "GBPUSD":"GBPUSD", "USA500":"ES", "USTech":"NQ"}
FX = {"EURUSD","GBPUSD"}
FRAMES = (5,15)
YEARS = (2018,2019,2020,2021)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def put(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Existing evidence differs at {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def save(path, value):
    put(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def dated(path, value):
    if path.exists():
        old=load(path)
        old.pop("sealed_utc")
        if old != value:
            raise ValueError(f"Different receipt for {path}")
    else:
        save(path, {**value,"sealed_utc":datetime.now(timezone.utc).isoformat()})


def source_paths(market):
    token = SYMBOLS[market]
    base = RAW / ("shopster-paired-m1-development-20261122" if market in FX else "cfd-paired-m1-development-20261122")
    return base/f"bars-{token}.parquet", base/f"manifest-{token}.json"


def main():
    assert subprocess.check_output(["git","-C",str(MAIN),"rev-parse","HEAD"],text=True).strip()==FX_REV
    assert digest(LANE/"DELIVERY.json")=="e96f4f87a744a18b5d46c9a5574cccb8bd60a4394d56db7069365a2996113407"
    assert digest(CALENDAR)=="521f4f90fc8b2036b5a57113617057bbe732e4cb12bc5cbc2f6446001c64c273"
    assert load(CALENDAR.with_name("02_CALENDAR_SEAL.json"))["calendar_roster_sha256"]==digest(CALENDAR)
    ew_sources = {}
    base = "Tradingview/pine_forks/ahmed_methodology_20261025/"
    for leaf in ("engine/pivot_inventory.py","candle_wave_engine_v2_20261118/leg_fib.py"):
        file = base+leaf
        git_args = ["git","-C",str(EW)]
        binary = subprocess.check_output([*git_args,"show",f"{EW_REV}:{file}"])
        local = ROOT/"ew_source"/Path(file).name
        put(local,binary)
        ew_sources[file] = {"borrowed_as":local.relative_to(ROOT).as_posix(), "sha256":sha256(binary).hexdigest(),
                            "git_blob":subprocess.check_output([*git_args,"rev-parse",f"{EW_REV}:{file}"],text=True).strip()}
    archives={}
    for market in SYMBOLS:
        path, manifest = source_paths(market)
        m=load(manifest)
        assert path.stat().st_size==m["archive"]["size_bytes"] and digest(path)==m["archive"]["sha256"]
        archives[market]={"archive":str(path),"sha256":m["archive"]["sha256"],"manifest":str(manifest),
                          "manifest_sha256":digest(manifest)}
    m=load(source_paths("USA500")[1])
    snap=MAIN/"data/raw/jforex-cache"/m["source_symbol"]/"SNAPSHOT.json"
    assert digest(snap)==m["snapshot_sha256"]
    pri=LANE/"quote_precision"
    fitseal=load(pri/"FORECAST_SEAL.json")
    for name, code in fitseal["files"].items():
        assert digest(pri/name)==code
    source={"framework":FX_REV,"calendar_roster_sha256":digest(CALENDAR),"calendar_location":str(CALENDAR),
            "archives":archives,"usa500_tail_snapshot_sha256":digest(snap),"prior_delivery":digest(LANE/"DELIVERY.json"),
            "prior_forecast_seal":digest(pri/"FORECAST_SEAL.json"),"prior_model_code":digest(pri/"first_comparison.py"),
            "ew_thread":"01a11b83-3bb7-7f23-8fb1-098ebc400656","ew_reply_turn":"01a2231a-90a6-75c2-8a71-1dbc0988d4de",
            "ew_permission":"EW explicitly approved reuse of its Fibonacci arithmetic for Ahmed's historical 5m/15m research.",
            "ew_repository":"Redstar1337/Ewaves","ew_commit":EW_REV,"ew_sources":ew_sources,
            "ew_full_count_scope":"Linked engine automatic counts require the pinned siblings, profile and common four-scenario basis. This test uses the two listed primitives with Track C's anchor rule."}
    save(ROOT/"SOURCES.json",source)
    dated(ROOT/"REGISTRATION.json",{"specification_sha256":{name:digest(ROOT/name) for name in ("PROTOCOL.md","EW_SPEC.md","SOURCES.json")},
                                  "cells":8,"arms":7,"annual_arm_predictions":224,"primary_economic_tests":64,
                                  "new_panel_outcome_joins":0})
    print("Registered eight cells, seven arms and two approved EW sources.")


if __name__=="__main__":
    main()
