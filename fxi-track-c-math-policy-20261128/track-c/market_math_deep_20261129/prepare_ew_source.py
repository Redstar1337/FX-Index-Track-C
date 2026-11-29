"""Export only the pinned implementation dependency list for the borrowed native EW research engine."""
from pathlib import Path
import subprocess
import hashlib
import json
import sys
from datetime import datetime,timedelta,timezone
import project_features as p
HERE=Path(__file__).resolve().parent
CODE=HERE/"shared_ew_source"
REV="f8013913a5e61c3895dd79706a03f0c01aa1365d"
BASE="Tradingview/pine_forks/ahmed_methodology_20261025/"
REPO=Path("E:/Ewaves")
def blob(name):
    return subprocess.check_output(["git","-C",str(REPO),"show",REV+":"+BASE+name])
def put(path,b):
    if path.exists():
        if path.read_bytes()!=b:raise ValueError(f"Existing copy differs {path}")
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:f.write(b)
def main():
    source_list="candle_wave_engine_v1_20261118/evidence/GOOGL_PLAN.json"
    pins=json.loads(blob(source_list))["implementation_sha256"]
    names=sorted(set(pins)|{"candle_wave_engine_v2_20261118/linked_engine.py","candle_wave_engine_v2_20261118/leg_fib.py"})
    files={}
    for name in names:
        assert (name.endswith(".py") or name=="fib_extension_defaults_v1_20261118/DEFAULT_RATIOS.json") and not Path(name).is_absolute() and ".." not in Path(name).parts
        raw=blob(name);digest=hashlib.sha256(raw).hexdigest();put(CODE/name,raw);files[name]=digest
    sys.dont_write_bytecode=True;sys.path.insert(0,str(CODE/"candle_wave_engine_v2_20261118"))
    import linked_engine
    rows=[];origin=datetime(2014,1,2,15,tzinfo=timezone.utc)
    for i in range(24):
        o=110+(i%7)*2+int(i>13);cl=o+[-1,1,0,2,-2][i%5]
        rows.append([(origin+timedelta(minutes=5*i)).isoformat(),str(o),str(max(o,cl)+1+i%3),str(min(o,cl)-1),str(cl)])
    result=linked_engine.evaluate(rows)
    assert result["cutoff_index"]==len(rows)-1 and result["cutoff_time"]==rows[-1][0]
    import_paths=sorted({Path(mod.__file__).resolve().relative_to(CODE).as_posix() for mod in list(sys.modules.values()) if getattr(mod,"__file__",None) and Path(mod.__file__).resolve().is_relative_to(CODE)})
    proof=dict(git_rev=REV,source_path=BASE,dependency_name_list=source_list,files=files,import_paths=import_paths,
      fixture="24 synthetic candles",cutoff=result["cutoff_index"],keys=list(result),earlier_publication_hash_differences=[k for k,v in pins.items() if files[k]!=v])
    put(HERE/"EW_NATIVE_SOURCE.json",(json.dumps(proof,indent=2,sort_keys=True)+"\n").encode())
    print(len(files),len(import_paths),proof["keys"])
if __name__=="__main__":main()
