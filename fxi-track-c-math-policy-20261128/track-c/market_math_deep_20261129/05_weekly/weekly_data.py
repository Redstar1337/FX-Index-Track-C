"""Bind the weekly range sources, closed checkpoint features, and phased outcomes."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
LIMIT = threadpool_limits(limits=1)
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LANE = PARENT.parent
EV = LANE.parent.parent
WAVE = LANE / "market_math_wave1_20261129"
OWNER = EV / "fxi-track-c-feature-handoff-20261129"
US = Path("D:/US/coordination/us-hma-2020-unfunded-20261127-019f6b7b-v1/STAGED")
REGISTRY = LANE / "market_math_research_agenda_shopster_20261129" / "EXPeriments_01_20.csv"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(PARENT))
import common as wave
import native_sources as native

PROTOCOL_SHA = "77d3401e09ace3aead3c6143ffa86b3a75c8003a870c6b6cd468ea29aa02ab2b"
WAVE_SHA = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
OWNER_SHA = "a5a2d7d214a4555708993c0e5d9a8d70f76928d9fed227cb0af34bd3fb882b5b"
REGISTRY_SHA = "15fc6d2cf2008058ecce6e450f20ed865b99eb88ab86f7e19dbb0a3e9945adad"
READY_SHA = "6f883f2021dca99bfa8d2d10bc9d276b089f2aeab38b94b327229d8a8565ae08"
NATIVE_AUDIT_SHA = "22bd16f6ea490a2106bfc219eba9c94e7869e48538d2a157a7c52ddd9b8e436f"
START, LAST, CAL_END = "2013-01-01", "2021-12-20", "2021-12-31"
MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
EQ = {"AAPL": "AAPL.OQ", "MSFT": "MSFT.OQ", "HBI": "HBI.N^L25"}
NATIVE = ("ES", "NQ")
KEY = ["series", "week", "checkpoint", "horizon"]
HORIZONS = {"W": 0, "H1": 1, "H3": 3, "H5": 5}
CLOCKS = {"1h": 60, "4h": 240, "1D": 0}
PINS = {"GBP_BID": "d6d9a6b1485ee5b6c4a9be36bec5d85009dcc89d44d550498ac178e6d29a5d67"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def minute(date):
    return int(pd.Timestamp(date).value // 60_000_000_000)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pin(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Source or stage changed: {path}")
    return path


def write(name, frame):
    path = ROOT / name
    if path.exists():
        raise FileExistsError(path)
    temp = ROOT / (name + ".partial")
    if name.endswith(".csv"):
        frame.to_csv(temp, index=False)
    else:
        frame.to_parquet(temp, compression="zstd", index=False)
    temp.rename(path)


def read_frame(path, **kwargs):
    return pd.read_parquet(path, use_threads=False, **kwargs)


def seal(name, paths, **extra):
    obj = {"files": {str(n): digest(ROOT / n) for n in paths}, **extra, "utc": utc()}
    with (ROOT / name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def verify(name):
    obj = read(ROOT / name)
    for path, sha in obj["files"].items():
        pin(ROOT / path, sha)
    return obj


def register():
    paths = [
        pin(ROOT / "PROTOCOL.md", PROTOCOL_SHA), ROOT / "weekly_data.py",
        pin(WAVE / "DELIVERY.json", WAVE_SHA), pin(OWNER / "DELIVERY.json", OWNER_SHA), pin(REGISTRY, REGISTRY_SHA),
        pin(wave.OLD / "DELIVERY.json", wave.BASE_SHA), pin(PARENT / "NATIVE_SOURCE_AUDIT.json", NATIVE_AUDIT_SHA),
        pin(PARENT / "native_sources.py", read(PARENT / "NATIVE_SOURCE_AUDIT.json")["implementation_sha256"]),
        pin(US / "READY.json", READY_SHA), PARENT / "BRIEF.md",
    ]
    seal("REGISTRATION.json", [p.name if p.parent == ROOT else p for p in paths],
         first_decision=START, last_decision=LAST, reserve="2022-01-01", new_labels=0)


def scheduled(m):
    paths = wave.source.source_files(m)
    path = paths[2] if m in wave.source.FX else paths[0]
    pin(path, read(wave.OLD / "SOURCES.json")[str(path)])
    mode = "calendar_status" if m in wave.source.FX else "state"
    clocks = ["session", "open_minute", "close_minute"]
    calendar = read_frame(path, columns=clocks+[mode], filters=[("session", "<=", CAL_END)])
    accepted = calendar[mode].ne("documented_closed") if m in wave.source.FX else calendar[mode].eq("scheduled")
    calendar = calendar[accepted][clocks].sort_values("session").reset_index(drop=True)
    ref = wave.days(m).set_index("session")
    relevant = calendar.session.le(LAST)
    check = ref.loc[calendar.loc[relevant, "session"]].reset_index()
    pd.testing.assert_frame_equal(check[clocks], calendar.loc[relevant, clocks].reset_index(drop=True), check_dtype=False)
    calendar["admitted"] = calendar.session.map(ref.admitted).eq(True)
    calendar["inside"] = calendar.session.between(START, LAST)
    return calendar, path


def primary_widths(m, path):
    raw = read_frame(path, filters=[("session", "<=", LAST)]).set_index("session")
    if m in wave.source.FX:
        use_hour = raw.verified_h1_range.notna()
        hi = raw.day_high.where(~use_hour, raw.bid_h1_high)
        lo = raw.day_low.where(~use_hour, raw.bid_h1_low)
        width = raw.reconciled_range
    else:
        use_hour = raw.candidate_h1_m1_range_unqualified.notna() & (m == "USTech")
        hi = raw.m1_bid_high_ticks.where(~use_hour, raw.candidate_bid_high_ticks)/1000
        lo = raw.m1_bid_low_ticks.where(~use_hour, raw.candidate_bid_low_ticks)/1000
        width = raw.cash_range_h1_m1_qualified
    np.testing.assert_allclose((hi-lo).where(width.notna()), width, atol=1e-10)
    return hi.where(width.notna()), lo.where(width.notna())


def bid_only():
    path = wave.source.source_files("GBPUSD")[3]
    raw = read_frame(pin(path, PINS["GBP_BID"]), filters=[("session", "<=", LAST)]).set_index("session")
    return tuple(raw[f"bid_h1_{part}"].where(raw.bid_h1_supported,
                 raw[f"bid_m1_{part}"].where(raw.bid_m1_supported)) for part in ("high", "low"))


def native_guard(day):
    t = pd.Timestamp(day)
    if t.month not in (3, 6, 9, 12):
        return False
    first = t.replace(day=1)
    expiry = first + pd.Timedelta(days=(4-first.weekday())%7 + 14)
    return expiry-pd.Timedelta(days=10) <= t <= expiry


def minute_blocks(days, index, valid, high, low, close, unit, native_full=False):
    """Reduce observed slots only, independently of the clock selection."""
    result = {}
    for tag, count in CLOCKS.items():
        result[f"{tag}_hi"] = np.full(len(days), np.nan)
        result[f"{tag}_lo"] = np.full(len(days), np.nan)
        result[f"{tag}_close"] = np.full(len(days), np.nan)
    result["valid_full_minutes"] = np.full(len(days), np.nan)
    for i, d in enumerate(days.itertuples(index=False)):
        if not d.inside:
            continue
        minutes = d.close_minute-d.open_minute
        if not np.isfinite(minutes) or minutes <= 0:
            continue
        minutes = int(minutes)
        span = minutes if native_full else min(minutes, 240)
        clock = np.arange(d.open_minute, d.open_minute+span, dtype=np.int64)*unit
        pos = index.get_indexer(clock)
        j = pos.clip(min=0)
        ok = (pos >= 0) & valid[j]
        for tag, count in (("1h", 60), ("4h", 240), ("1D", minutes if native_full else 0)):
            if count and span >= count and ok[:count].all():
                sel = j[:count]
                result[f"{tag}_hi"][i] = high[sel].max()
                result[f"{tag}_lo"][i] = low[sel].min()
                result[f"{tag}_close"][i] = close[sel[-1]]
        if native_full:
            result["valid_full_minutes"][i] = ok.sum()
        else:
            final = index.get_indexer([(d.close_minute-1)*unit])[0]
            if final >= 0 and valid[final]:
                result["1D_close"][i] = close[final]
    return pd.DataFrame(result)


def with_history(d, name, allow_measured_without_entry=False):
    d = d.copy()
    d["series"] = name
    date = pd.to_datetime(d.session)
    d["week"] = (date-pd.to_timedelta(date.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    d["weekday"] = date.dt.weekday
    d["size_minutes"] = d.close_minute-d.open_minute
    d["size_minutes"] = d.size_minutes.where(d.size_minutes.gt(0))
    valid = d.daily_hi.notna() & d.daily_lo.notna() & d.inside
    d["gradeable_day"] = valid & (d.admitted | allow_measured_without_entry)
    for edge in ("hi", "lo"):
        d[f"grade_{edge}"] = d[f"daily_{edge}"].where(d.gradeable_day)
    d["daily_width"] = (d.daily_hi-d.daily_lo).where(valid)
    hist = d.daily_width.shift()
    for n in (5, 14, 20):
        d[f"adr{n}"] = hist.rolling(n).mean()
    d["daily_sd20"] = hist.rolling(20).std(ddof=0)
    d["previous_range"] = hist
    wk = d.groupby("week").agg(width_hi=("grade_hi", "max"), width_lo=("grade_lo", "min"),
                               complete=("gradeable_day", "all"), maturity=("close_minute", "max"))
    wk = wk.reindex(pd.date_range(wk.index.min(), wk.index.max(), freq="W-MON").strftime("%Y-%m-%d"))
    full = (wk.index >= START) & (pd.to_datetime(wk.index) + pd.Timedelta(days=4) <= pd.Timestamp(CAL_END))
    w = (wk.width_hi-wk.width_lo).where(wk.complete.eq(True)&full)
    wk["previous_week"] = w.shift()
    for n in (10, 14, 20):
        wk[f"awr{n}"] = w.shift().rolling(n).mean()
    wk["weekly_p80"] = w.shift().rolling(20).quantile(.80)
    wk["awr_asof"] = wk.maturity.shift().where(wk.awr14.notna())
    for col in ("previous_week", "awr10", "awr14", "awr20", "weekly_p80", "awr_asof"):
        d[col] = d.week.map(wk[col])
    assert ((d.awr_asof < d.open_minute) | d.awr_asof.isna()).all()
    return d


def source_tables():
    receipt = {}
    result = []
    owner_name = "SESSION_RULERS.parquet"
    own_lock = read(OWNER/"DELIVERY.json")["files"][owner_name]
    checked = read_frame(pin(OWNER/owner_name, own_lock))
    for market in MARKETS:
        cal, raw = scheduled(market)
        hi, lo = primary_widths(market, raw)
        tape = wave.source.Tape(market)
        assert tape.receipt["latest_decoded_normalized_minute"] < "2022-01-01"
        bars = minute_blocks(cal, tape.index, tape.valid, tape.x["bid_high"], tape.x["bid_low"],
                            tape.x["bid_close"], 60_000)
        receipt[market] = {"tape": tape.receipt, "daily_source": digest(raw)}
        del tape
        base = pd.concat((cal, bars), axis=1)
        base["daily_hi"], base["daily_lo"] = cal.session.map(hi), cal.session.map(lo)
        base["roll"] = False
        views = [(market, "track_c_primary", base, False)]
        if market == "GBPUSD":
            b_hi, b_lo = bid_only()
            bid = base.assign(daily_hi=cal.session.map(b_hi).where(cal.admitted),
                              daily_lo=cal.session.map(b_lo).where(cal.admitted))
            views.append(("GBPUSD_bid", "gbp_bid_only_sensitivity", bid, False))
        if market == "USTech":
            views.append(("USTech_cash", "cash_range_source_only", base, True))
        for name, tag, data, allow in views:
            frame = with_history(data, name, allow)
            ref = checked[(checked.market == market) & (checked.view == tag)].set_index("session")
            before = frame.set_index("session").loc[ref.index]
            for fld in ("adr14", "awr14"):
                np.testing.assert_allclose(before[fld], ref[fld], atol=1e-10)
            result.append(frame)
        print("prepared", market, len(cal), flush=True)

    cash, _ = scheduled("USA500")
    for symbol in NATIVE:
        data, how = native.bars(symbol)
        assert how == read(PARENT/"NATIVE_SOURCE_AUDIT.json")[symbol]
        arr = minute_blocks(cash, data.index, np.ones(len(data), dtype=bool),
                            data.high.to_numpy(), data.low.to_numpy(), data.close.to_numpy(), 1, native_full=True)
        frame = pd.concat((cash, arr), axis=1)
        frame["admitted"] = frame.inside
        frame["roll"] = frame.session.map(native_guard)
        frame["daily_hi"], frame["daily_lo"] = frame["1D_hi"], frame["1D_lo"]
        result.append(with_history(frame, symbol))
        receipt[symbol] = how
        print("prepared", symbol, len(frame), flush=True)
        del data

    ready = read(pin(US/"READY.json", READY_SHA))["inputs"]
    for name, instrument in EQ.items():
        path = US / (name + "_ANCESTRY.json")
        sha = ready[instrument]["ancestry"]["sha256"]
        a = pd.DataFrame(read(pin(path, sha)), columns=["session", "o", "h", "l", "c", "v"]).set_index("session").astype(float)
        assert a.index.max() == "2020-12-31" and a.index.is_unique
        allowed = (a.l > 0) & (a.l <= a[["o", "c"]].min(axis=1)) & (a.h >= a[["o", "c"]].max(axis=1)) & (a.v > 0)
        a = np.log(a[["h", "l", "c"]].where(allowed))
        frame = cash.assign(inside=cash.session.le("2020-12-31"), roll=False)
        frame["admitted"] = frame.inside
        frame["daily_hi"] = frame.session.map(a.h)
        frame["daily_lo"] = frame.session.map(a.l)
        frame["1D_close"] = frame.session.map(a.c)
        for ck in ("1h", "4h"):
            frame[[f"{ck}_hi", f"{ck}_lo", f"{ck}_close"]] = np.nan
        frame["valid_full_minutes"] = np.nan
        result.append(with_history(frame, name))
        receipt[name] = {"sha256": sha, "instrument": instrument, "last_source": a.index.max()}
        print("prepared", name, len(frame), flush=True)
    return pd.concat(result, ignore_index=True), receipt


def build_checkpoints(d):
    rows = []
    for market, series in d.groupby("series", sort=False):
        series = series.reset_index(drop=True)
        clocks = ("1D",) if market in EQ else tuple(CLOCKS)
        cutoff = "2020-12-31" if market in EQ else LAST
        ordered = list(series.to_dict(orient="records"))
        for week, g in series.groupby("week", sort=True):
            if week[:4] < "2013" or week > cutoff:
                continue
            first, end = int(g.index[0]), int(g.index[-1])
            for ordinal in (2, 3):
                idx = first+ordinal-1
                ds = ordered[idx] if idx <= end else None
                for clock in clocks:
                    elapsed = (ds["size_minutes"] if clock == "1D" else CLOCKS[clock]) if ds else np.nan
                    hi, lo, px = (ds[f"daily_{edge}"] if clock == "1D" and edge != "close"
                                  else ds[f"{clock}_{edge}"] for edge in ("hi", "lo", "close")) if ds else (np.nan,)*3
                    history = ordered[first:idx] if ds else []
                    prior_complete = bool(history) and all(x["gradeable_day"] for x in history)
                    w_hi = max([hi] + [x["grade_hi"] for x in history]) if prior_complete else np.nan
                    w_lo = min([lo] + [x["grade_lo"] for x in history]) if prior_complete else np.nan
                    adr = ds["adr14"] if ds else np.nan
                    valid_clock = bool(ds and np.isfinite(elapsed) and elapsed > 0 and elapsed <= ds["size_minutes"])
                    reason = next((name for name, condition in (
                        ("no_scheduled_checkpoint", ds is None), ("out_of_analysis_cut", ds and not ds["inside"]),
                        ("blocked_decision_calendar", ds and not ds["admitted"]),
                        ("short_session_clock", not valid_clock),
                        ("native_guard_prefix", ds and any(x["roll"] for x in history+[ds])),
                        ("missing_prefix", not np.isfinite([hi, lo]).all() or not prior_complete),
                        ("missing_adr14", not np.isfinite(adr) or adr <= 0),
                    ) if condition), "issued")
                    issuer = reason == "issued"
                    wrs = ["awr10", "awr14", "awr20", "weekly_p80"]
                    matched = bool(issuer and all(np.isfinite(ds[k]) and ds[k] > 0 for k in wrs))
                    loc = lambda h, l: (px-l)/(h-l) if h > l and np.isfinite(px) else np.nan
                    lead = dict(
                        series=market, week=week, checkpoint=f"S{ordinal}_{clock}", frame=clock, ordinal=ordinal,
                        session=ds["session"] if ds else "", day_index=idx if ds else -1,
                        decision_minute=ds["open_minute"]+elapsed if valid_clock else np.nan,
                        adr14=adr, awr14=ds["awr14"] if ds else np.nan, w_hi=w_hi, w_lo=w_lo, prefix_hi=hi, prefix_lo=lo,
                        awr_asof=ds["awr_asof"] if ds else np.nan, matched=matched,
                    )
                    if issuer:
                        lead.update(
                            weekday=ds["weekday"], elapsed_share=elapsed/ds["size_minutes"],
                            current_span=(hi-lo)/adr, span=(w_hi-w_lo)/adr, current_location=loc(hi, lo),
                            week_location=loc(w_hi, w_lo), previous_daily=ds["previous_range"]/adr,
                            adr5=ds["adr5"]/adr, adr20=ds["adr20"]/adr, daily_sd=ds["daily_sd20"]/adr,
                            range_regime=ds["adr5"]/ds["adr20"] if ds["adr20"] > 0 else np.nan,
                            previous_week=ds["previous_week"]/adr,
                        )
                        for k in wrs:
                            ruler = ds[k]
                            lead[f"consumed_{k}"] = (w_hi-w_lo)/ruler if ruler > 0 else np.nan
                            lead[f"scale_{k}"] = ruler/adr
                    for horizon, size in HORIZONS.items():
                        stop_idx = end if horizon == "W" else idx+size
                        stop_idx = stop_idx if ds and stop_idx < len(series) else -1
                        stop_day = ordered[stop_idx] if stop_idx >= 0 else None
                        future = ordered[idx+1:stop_idx+1] if stop_day else []
                        why = "native_guard_target" if issuer and any(z["roll"] for z in future) else reason
                        rows.append(dict(
                            **lead, horizon=horizon, stop_index=stop_idx,
                            mature_minute=stop_day["close_minute"] if stop_day else np.nan,
                            available=(why == "issued"), issue_status=why,
                            remaining_sessions=(stop_idx-idx) if stop_day else np.nan,
                            equivalent_left=((1-elapsed/ds["size_minutes"]) +
                                             sum(z["size_minutes"]/(1440 if market.startswith(("EUR", "GBP")) else 390)
                                                 for z in future)) if valid_clock and stop_day else np.nan,
                        ))
    x = pd.DataFrame(rows)
    assert not x.duplicated(KEY).any()
    k = x.available & x.awr14.notna()
    assert x.loc[k, "awr_asof"].lt(x.loc[k, "decision_minute"]).all()
    return x


def outcomes(d, x, phase):
    groups = {m: f.reset_index(drop=True).to_dict(orient="records") for m, f in d.groupby("series", sort=False)}
    rows = []
    for z in x.itertuples(index=False):
        ylo = hi = lo = np.nan
        state = z.issue_status
        n_missing = 0
        if z.available:
            days = groups[z.series]
            incl = list(days[z.day_index+int(z.frame == "1D"):z.stop_index+1]) if z.stop_index >= 0 else []
            if z.frame != "1D" and incl and incl[0]["gradeable_day"]:
                current = incl[0]
                if current["grade_hi"]+1e-9 < z.prefix_hi or current["grade_lo"]-1e-9 > z.prefix_lo:
                    incl[0] = dict(current, gradeable_day=False)
            good = [a for a in incl if a["gradeable_day"]]
            n_missing = len(incl)-len(good)
            hi = max([z.w_hi] + [a["grade_hi"] for a in good])-z.w_hi
            lo = z.w_lo-min([z.w_lo] + [a["grade_lo"] for a in good])
            ylo = (hi+lo)/z.adr14
            state = "missing_horizon" if z.stop_index < 0 else "censored" if n_missing else "complete"
        rows.append({
            **{k: getattr(z, k) for k in KEY}, "state": state, "missing_sessions": n_missing,
            "extension_up": hi/z.adr14 if np.isfinite(hi) else np.nan,
            "extension_down": lo/z.adr14 if np.isfinite(lo) else np.nan,
            "y_lo": ylo, "y_hi": ylo if state == "complete" else np.inf if np.isfinite(ylo) else np.nan,
            "barrier": (1 if max(hi, lo)/z.adr14 >= .50 else 0 if state == "complete" else -1)
            if np.isfinite(ylo) else -1,
        })
    return pd.DataFrame(rows)


def stage_inputs():
    verify("REGISTRATION.json")
    day, source = source_tables()
    x = build_checkpoints(day)
    write("DAYS.parquet", day)
    write("CHECKPOINTS.parquet", x)
    seal("INPUTS.json", ["REGISTRATION.json", "DAYS.parquet", "CHECKPOINTS.parquet"], sources=source,
         roster_rows=len(x), observed_forward_outcome_rows=0)


def stage_outcomes(phase):
    verify("INPUTS.json")
    if phase == "forward":
        verify("FORECAST_LOCK.json")
    day = read_frame(ROOT/"DAYS.parquet")
    x = read_frame(ROOT/"CHECKPOINTS.parquet")
    want = x.week.ge("2018-01-01")
    x = x[want if phase == "forward" else ~want]
    y = outcomes(day, x, phase)
    name = f"OUTCOMES_{phase}.parquet"
    write(name, y)
    seal(f"OUTCOMES_{phase}.json", [name], rows=len(y), observed=int(y.state.eq("complete").sum()))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["register"]:
            register()
        case ["inputs"]:
            stage_inputs()
        case ["outcomes", phase] if phase in ("prior", "forward"):
            stage_outcomes(phase)
        case _:
            raise ValueError("Use register, inputs or outcomes prior|forward")
