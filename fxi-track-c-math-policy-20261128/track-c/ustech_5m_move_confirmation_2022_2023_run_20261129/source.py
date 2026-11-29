"""Read one date-bounded USTech snapshot and preserve both historic support conventions."""
from datetime import date, datetime, timezone, timedelta
from hashlib import sha256
import json
import subprocess
import sys
from types import SimpleNamespace
from basis import (ROOT, LANE, B_SOURCE, REPO, MODEL, PRE, RAW, SNAPSHOT_HASH, FROZEN_HASH,
                   read, check, digest, verify)
sys.path.insert(0, str(B_SOURCE))
from fx_index import cfd_quotes as cf
from fx_index import track_b_features as native
from fx_index.track_b_sources import complete_bars
import numpy as np
import pandas as pd

sys.path[:0] = [str(MODEL), str(PRE)]
import build_combinations as original
import freeze
import joblib
import sklearn

FIRST = date(2020,10,1)
CUT = date(2024,1,1)
PARITY_END = date(2021,12,21)
SUBJECT = "USTech"
FEATURES = list(dict.fromkeys(name for group in original.COMPONENTS.values() for name in group))
METHODS = ["additive","price_vol","simple"]


def bindings():
    verify("ROSTER_LOCK.json")
    check(PRE/"FROZEN_SETTINGS.json", FROZEN_HASH)
    frozen = read(PRE/"FROZEN_SETTINGS.json")
    needs = [MODEL / "MODELS.joblib", MODEL / "build_combinations.py", MODEL / "fit_combinations.py",
             MODEL / "PREFIX_USTech.parquet", freeze.SOLVER / "NUMERICAL_HEADS.joblib",
             freeze.SOLVER / "FORECASTS.parquet"]
    for path in needs:
        check(path, frozen["inputs"][path.relative_to(LANE).as_posix()])
    assert sklearn.__version__ == frozen["software"]["sklearn"]
    repo_tip = "10e4cf1c032222a519db8f633043fbed235f8baf"
    runner_tip = "482443ddc5774150d9b35dc48a8c557ed8c19cdc"
    src = {}
    for repo, tip, names in [(REPO, repo_tip, ["cfd_quotes"]),
                             (B_SOURCE, runner_tip, ["cfd_quotes","track_b_sources","track_b_features",
                                                    "track_b_calendar","fast_trend_sweep","shopster_stochastic_completion"])]:
        for stem in names:
            key = f"fx_index/{stem}.py"
            reference = subprocess.check_output(["git","-C",str(repo),"show",f"{tip}:{key}"])
            loaded = (repo/key).read_bytes()
            assert loaded.replace(b"\r\n",b"\n")==reference.replace(b"\r\n",b"\n"), key
            src[f"{repo.name}/{key}"] = sha256(loaded).hexdigest()
    assert (REPO/"fx_index/cfd_quotes.py").read_bytes().replace(b"\r\n",b"\n") == (
           B_SOURCE/"fx_index/cfd_quotes.py").read_bytes().replace(b"\r\n",b"\n")
    src.update({str(path):digest(path) for path in [original.WAVE/"common.py", original.PRIOR/"build_primes.py"]})
    return frozen, src


def days_between(start, end):
    if not (FIRST <= start < end <= CUT):
        raise ValueError((start,end))
    return [start+timedelta(days=i) for i in range((end-start).days)]


def source_days(days, mode):
    if mode=="parity":
        lo,hi=FIRST,PARITY_END
    elif mode=="issue":
        verify("PARITY_LOCK.json")
        lo,hi=date(2021,10,1), date(2023,12,30)
    elif mode=="settle":
        verify("FORECAST_LOCK.json")
        lo,hi=date(2022,1,1),CUT
    else:
        raise ValueError(mode)
    if not days or min(days)<lo or max(days)>=hi or days!=sorted(set(days)):
        raise ValueError("Date boundary or ordering failure")
    manifest = (RAW/"SNAPSHOT.json").read_bytes()
    assert sha256(manifest).hexdigest()==SNAPSHOT_HASH
    snapshot = json.loads(manifest)
    assert snapshot["symbol"]=="USATECHIDXUSD" and snapshot["type"]=="index CFD"
    mapping = {v["path"]:v for v in snapshot["files"]}
    assert len(mapping)==len(snapshot["files"])
    pieces, audit = [], []
    for day in days:
        paths = [f"{day.year:04d}/{day.month-1:02d}/{day.day:02d}/{side.upper()}_candles_min_1.bi5" for side in cf.SIDES]
        record = {s:mapping.get(p) for s,p in zip(cf.SIDES, paths, strict=True)}
        line = {"date":day.isoformat(),"bid_sha256":None,"ask_sha256":None,"kept":0,"source":"missing_side_file"}
        for s,row in record.items():
            if row:
                line[f"{s}_sha256"] = row["sha256"]
        if all(record.values()):
            bid,ask = [cf._read_side(RAW,record[s]) for s in cf.SIDES]
            pair = (bid["volume"]>0) & (ask["volume"]>0)
            keep = pair & (ask["open"]>=bid["open"]) & (ask["close"]>=bid["close"])
            line.update(kept=int(keep.sum()),source="both_files")
            if keep.any():
                midnight = int(datetime.combine(day,datetime.min.time(),timezone.utc).timestamp()//60)
                columns = {"t":midnight+bid["seconds"][keep].astype("int64")//60}
                for s,quotes in zip(cf.SIDES,[bid,ask],strict=True):
                    for field in cf.PRICES:
                        columns[f"{s}_{field}"] = quotes[field][keep].astype("float64")/1000
                pieces.append(pd.DataFrame(columns))
        audit.append(line)
    check(RAW/"SNAPSHOT.json", SNAPSHOT_HASH)
    data = pd.concat(pieces,ignore_index=True).set_index("t",verify_integrity=True)
    assert data.index.is_monotonic_increasing
    return data, pd.DataFrame(audit)


def clock_quotes(prices, t, where):
    pair = prices.reindex(t)
    # track C admits only strict positive opening spreads on a valid paired minute.
    good = pair.ask_open.gt(pair.bid_open).to_numpy()
    q = pair[[f"bid_{where}",f"ask_{where}"]].to_numpy()
    q[~good] = np.nan
    return q,good


def book_fields(prices):
    # Track B used every complete 5m Bid bar in the native, all-hours CFD tape.
    # Equal opening spreads survived in its normalizer. Track C applies its own
    # stronger opening-spread rule independently in clock_quotes.
    tape = SimpleNamespace(clock=prices.index.to_numpy(dtype=np.int64),
                           prices={col:prices[col].to_numpy() for col in prices.columns})
    bars = complete_bars(tape,5)
    adjacent,age,tr,unit,_,_,_,_,shop,_ = native.raw_blocks(bars,5)
    fields = dict(shop)
    p = bars.close
    for n in (1,3,5):
        fields[f"return_{n}_bps"] = np.where(age>n,1e4*np.log(p/native.lag(p,n)),np.nan)
    fields["tr20_bps"] = native.divide(1e4*unit,p)
    fields["close_from_open_tr20"] = native.divide(p-bars.open,unit)
    hi = np.where(age>=12,native.rolling(bars.high,12,"max"),np.nan)
    lo = np.where(age>=12,native.rolling(bars.low,12,"min"),np.nan)
    fields["range12_tr20"] = native.divide(hi-lo,unit)
    return pd.DataFrame({k:np.asarray(fields[k],dtype=np.float32) for k in original.PROJECT},index=bars.decision)


def local_features(prices, roster, first_emit, last_emit, *, stop_at=None):
    previous_ranges, boundary, result = [], (np.nan,np.nan), []
    # The clock adapter changes only the list of chart frames considered.
    former_frames = original.FRAMES
    original.FRAMES = (5,)
    try:
        for row in roster[roster.clock_supported].itertuples(index=False):
            if row.session>last_emit:
                break
            timestamps = np.arange(row.ny_start, row.ny_start+390)
            q,_ = clock_quotes(prices,timestamps,"close")
            if stop_at is not None and row.ny_start <= stop_at < row.ny_end:
                q[timestamps>=stop_at,:] = np.nan
            if row.session < first_emit:
                x,_,_,now = original.daily_state(q,previous_ranges[-20:])
                marks = x[4::5]
                boundary = (np.nanmax(marks),np.nanmin(marks)) if np.isfinite(now) else (np.nan,np.nan)
            else:
                rows,now,boundary = original.clock_rows(SUBJECT,row,q,previous_ranges[-20:],boundary)
                result.extend(rows)
            previous_ranges.append(now)
    finally:
        original.FRAMES = former_frames
    result = pd.DataFrame(result)
    if stop_at is not None:
        result = result[result.t<=stop_at].copy()
    assert not result.t.duplicated().any() and (result.last_source_start_minute == result.t-1).all()
    assert (result["fill"]==result.t+1).all() and (result["exit"]==result.t+31).all() and (result.mature==result.t+32).all()
    return result.reset_index(drop=True)


def assemble(prices, roster, first, last, *, stop_at=None):
    if stop_at is not None:
        prices=prices.loc[prices.index<stop_at]
    local = local_features(prices,roster,first,last,stop_at=stop_at)
    book = book_fields(prices)
    local["archived_clock_seen"] = local.t.isin(book.index)
    return local.join(book,on="t",validate="one_to_one")


def models():
    fitted = joblib.load(MODEL/"MODELS.joblib")["stocked"]
    converged = joblib.load(freeze.SOLVER/"NUMERICAL_HEADS.joblib")["stocked"]["additive"][1]
    assert fitted["best_single"]=="price_vol"
    return fitted,converged


def forecast(prefix, frozen, fitted, converged):
    return freeze.score_known_prefix(prefix,fitted,converged,frozen["simple_reference"])
