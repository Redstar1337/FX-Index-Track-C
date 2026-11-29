"""Pre-cut identities, exact scheduled quote boundaries and completed features."""
from pathlib import Path
from functools import lru_cache
import os
import sys

sys.dont_write_bytecode = True
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"

ROOT = Path(__file__).resolve().parent
DEEP = ROOT.parent
WAVE = DEEP.parent / "market_math_wave1_20261129"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(DEEP))
import project_features as project
import common as c
import numpy as np
import pandas as pd

WAVE_SHA = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
TAPE_SHA = "84b41a18f46e287835114b9ebeead56ded0c321f136cf8c8bd224625f6bbac3b"
US = Path("D:/US/coordination/us-hma-2020-unfunded-20261127-019f6b7b-v1/STAGED")
WIT = Path("D:/US/coordination/us-hma-2020-source-reconciliation-repeat-20261127-019f6b7b-v2/LIVE/WITNESS.json")
FED = c.EV / "fxi-owner-replay-and-fed-calendar-20261128" / "track-b"
EQUITIES = {"AAPL": ("AAPL.OQ", "8590932301"), "MSFT": ("MSFT.OQ", "8590921450"), "HBI": ("HBI.N^L25", "8589950755")}
HORIZONS = (1, 3, 5)
CLOCKS = (60, 240)
DAY_ZERO = 0
LAST = int(np.datetime64("2021-12-20", "D").astype(int))
PROJECT = [
    "return_1_bps", "return_3_bps", "return_12_bps", "return_24_bps", "tr20_bps",
    "range3_tr20", "range12_tr20", "range12_adverse_edge", "range12_favorable_edge",
    "prior_session_position_unclipped", *project.MOMENTUM, "macd_slope", "rads_slope",
]
BASE = ["r1", "r5", "r20", "vol20", "range5", "range20", "lag_gap", "weekday"]
EXTRA = [
    "vol5", "range1", "day_position", "gap5", "gap20", "gap_var20", "down20", "up20",
    "calendar_nights_since_previous_session", "session_minutes",
]
EQUITY_EXTRA = ["volume_ratio", "intraday"]
LOCAL = ["partial_return", "observed_spread", "ret15", "ret60", "ret240", "rv60",
         "partial_range", "partial_position", "adr_bps", "partial_coverage"]
FEATURES_EQ = BASE + EXTRA + EQUITY_EXTRA
FEATURES_PRICE = BASE + LOCAL[:2]
FEATURES_MARKET = BASE + EXTRA + LOCAL + ["project_clock_age", "project_exact"] + PROJECT


def pin(path, sha):
    assert c.digest(path) == sha, path
    return path


@lru_cache(maxsize=1)
def bindings():
    w = c.load(pin(WAVE / "DELIVERY.json", WAVE_SHA))["files"]
    prior = c.load(pin(c.OLD / "DELIVERY.json", c.BASE_SHA))["files"]
    tape_root = c.LANE / "multi_market_ew"
    tape = c.load(pin(tape_root / "DELIVERY.json", TAPE_SHA))["files_sha256"]
    ready = c.load(pin(US / "READY.json", "6f883f2021dca99bfa8d2d10bc9d276b089f2aeab38b94b327229d8a8565ae08"))["inputs"]
    witness = pin(WIT, "23698387a98d565844dd6112652896911d462b28ded8e071f3d8f973af40721d")
    fed = c.load(pin(FED / "DELIVERY.json", "4e95a84b6bbb8241e884c6cd18d477b14eac89ed68d66341428115295324445d"))
    artifacts = [
        DEEP / "BRIEF.md", DEEP / "SOURCE_MAP.md", DEEP / "project_features.py",
        WAVE / "DELIVERY.json", c.OLD / "DELIVERY.json", tape_root / "DELIVERY.json",
        US / "READY.json", witness, FED / "DELIVERY.json",
        pin(FED / "CALENDAR_AND_EXCEPTIONS.csv", fed["artifact_sha256"]["CALENDAR_AND_EXCEPTIONS.csv"]),
        pin(project.ARCHIVE / "DELIVERY.json", project.ARCHIVE_PIN),
    ]
    artifacts += [pin(WAVE / n, w[n]) for n in ("common.py", "PROTOCOL.md", "REVIEWED_20.csv", "SOURCE_LIMITS.json")]
    artifacts += [pin(c.OLD / n, prior[n]) for n in ("leg_sources.py", "leg_models.py", "SOURCES.json",
                  *[f"SESSIONS_{market}.parquet" for market in c.source.MARKETS])]
    artifacts += [pin(tape_root / n, tape[n]) for n in ("panel_market.py", "bind_inputs.py", "SOURCES.json")]
    for name, (ric, _) in EQUITIES.items():
        artifacts += [pin(US / f"{name}_ANCESTRY.json", ready[ric]["ancestry"]["sha256"]),
                      pin(US / f"{name}_MODEL.json", ready[ric]["model"]["sha256"])]
    return {"sources": {str(path): c.digest(path) for path in artifacts}, "reserve_begin": "2022-01-01",
            "feature_axis": {"equity_simple": BASE, "equity_rich": FEATURES_EQ,
                             "reference_simple": FEATURES_PRICE, "reference_rich": FEATURES_MARKET}}


def save(name, value):
    c.save(ROOT / name, value)


def write(name, table):
    (c.save_csv if name.endswith(".csv") else c.save_frame)(ROOT / name, table)


def seal(name, keys, **data):
    obj = {"files": {key: c.digest(ROOT / key) for key in keys}, **data}
    path = ROOT / name
    if path.exists():
        old = c.load(path)
        old.pop("utc")
        assert old == obj, name
    else:
        save(name, {**obj, "utc": c.utc()})


def verified(name):
    obj = c.load(ROOT / name)
    for key, digest in obj["files"].items():
        pin(ROOT / key, digest)
    return obj


@lru_cache(maxsize=1)
def fed_dates():
    f = pd.read_csv(FED / "CALENDAR_AND_EXCEPTIONS.csv", usecols=["date", "schedule_state_at_gate"])
    return set(f.loc[f.schedule_state_at_gate.eq("preannounced_afternoon_statement"), "date"])


def schedule(market):
    x = c.days(market)
    closed = x.calendar_status.isin(["documented_closed", "exchange_cash_closed"])
    p = x.loc[~closed].sort_values("date_id").reset_index(drop=True)
    assert p.date_id.is_monotonic_increasing and p.date_id.is_unique
    p["sid"] = np.arange(len(p), dtype=np.int32)
    p["year"] = p.year.astype("int16")
    p["weekday"] = pd.to_datetime(p.session).dt.weekday
    p["fomc"] = p.session.isin(fed_dates())
    p["session_minutes"] = p.close_minute-p.open_minute
    p["calendar_nights_since_previous_session"] = p.date_id.diff()
    p["market"] = market
    return p


def features_daily(table):
    x = table.copy()
    close = np.log(x["close_px"])
    open_ = np.log(x["open_px"])
    ranges = 1e4*np.log(x.day_high/x.day_low)
    one = 1e4*close.diff()
    gap = 1e4*(open_-close.shift())
    for n in (1, 5, 20):
        x[f"r{n}"] = one.rolling(n).sum()
        x[f"range{n}"] = ranges.rolling(n).mean()
    x["vol5"], x["vol20"] = one.rolling(5).std(ddof=0), one.rolling(20).std(ddof=0)
    x["down20"] = (one.clip(upper=0)**2).rolling(20).mean()**.5
    x["up20"] = (one.clip(lower=0)**2).rolling(20).mean()**.5
    x["lag_gap"] = gap
    x["gap5"], x["gap20"], x["gap_var20"] = gap.rolling(5).mean(), gap.rolling(20).mean(), gap.rolling(20).std(ddof=0)
    x["day_position"] = (x.close_px-x.day_low)/(x.day_high-x.day_low).replace(0., np.nan)
    x["intraday"] = 1e4*(close-open_)
    return x


def equity():
    cal = schedule("USA500")
    witness = c.load(WIT)
    use = cal[["sid", "session", "date_id", "year", "weekday", "fomc",
               "session_minutes", "calendar_nights_since_previous_session"]].copy()
    assert use.loc[use.year.eq(2020), "session"].tolist() == witness["year"]
    result, proof = {}, {}
    for asset, (ric, perm) in EQUITIES.items():
        ancestry = US / f"{asset}_ANCESTRY.json"
        model = c.load(US / f"{asset}_MODEL.json")
        assert (ric, perm) == (model["instrument"]["source_identifier"], model["instrument"]["permanent_id"])
        assert model["ancestry_sha256"] == c.digest(ancestry) and model["prior_source_sha256"] == c.digest(WIT)
        slim = pd.DataFrame(c.load(ancestry), columns=["session", "open_px", "day_high", "day_low",
                                                      "close_px", "volume"]).set_index("session").astype(float)
        assert slim.index.is_unique and slim.index.max() == "2020-12-31"
        verify = witness["by_security"][perm]
        raw, adj = np.asarray(verify["raw_2020"], float), np.asarray(verify["adjusted_2020"], float)
        np.testing.assert_allclose(slim.loc[witness["year"]].to_numpy(), adj, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(np.log(raw[:,1]/raw[:,2]), np.log(adj[:,1]/adj[:,2]), rtol=1e-9, atol=1e-10)
        q = use.join(slim, on="session", validate="one_to_one")
        ok = (q.day_low>0)&(q.day_high>=q[["open_px","close_px"]].max(axis=1))&(q.day_low<=q[["open_px","close_px"]].min(axis=1))&(q.volume>0)
        q[list(slim.columns)] = q[list(slim.columns)].where(ok, np.nan)
        day = features_daily(q)
        day["volume_ratio"] = day.volume / day.volume.rolling(20).mean()
        day["market"], day["clock"], day["admitted"] = asset, 0, True
        day["spot"] = day.close_px
        day["tail_low"], day["tail_high"] = np.nan, np.nan
        result[asset] = day
        proof[asset] = {"source_ric": ric, "permanent_id": perm, "adjusted_2020_identity_rows": len(adj),
                        "latest_physically_available": slim.index.max(), "retained_session_rows": int(ok.sum()),
                        "scheduled_2021_without_source": int(day.year.eq(2021).sum())}
    return result, proof


def pair(q, row, columns=(0, 4)):
    if 0 <= row < len(q):
        return q[row, list(columns)]
    return np.full(2, np.nan)


def extrema(quotes, start):
    if start < 0 or start >= len(quotes) or not np.isfinite(quotes[start:]).all():
        return np.nan, np.nan
    middle = quotes[start:-1]
    last = quotes[-1, 0]
    low = min(last, middle[:,2].min()) if len(middle) else last
    high = max(last, middle[:,1].max()) if len(middle) else last
    return low, high


def prefix(quotes, offset, adr):
    out = {name: np.nan for name in LOCAL}
    out["spot"] = np.nan
    if not 1 <= offset < len(quotes):
        return out
    before = quotes[:offset]
    bid, ask = pair(before, offset-1, (3, 7))
    out["spot"] = mid = (bid+ask)/2
    out["observed_spread"] = 1e4*(ask-bid)/mid
    mids = (before[:,3]+before[:,7])/2
    out["partial_coverage"] = float(np.isfinite(mids).mean())
    session_open = pair(before, 0).mean()
    out["partial_return"] = 1e4*np.log(mid/session_open)
    out["adr_bps"] = 1e4*adr/mid
    if np.isfinite(before).all():
        low, high = before[:,2].min(), before[:,1].max()
        out["partial_range"] = 1e4*np.log(high/low)
        out["partial_position"] = (bid-low)/(high-low) if high > low else .5
    for length in (15, 60, 240):
        window = mids[-length-1:]
        if len(window) == length+1 and np.isfinite(window).all():
            out[f"ret{length}"] = 1e4*np.log(window[-1]/window[0])
            if length == 60:
                steps = 1e4*np.diff(np.log(window))
                out["rv60"] = np.sqrt(np.dot(steps, steps))
    return out


def attach_archive(table, market):
    x = table.copy()
    last = x.decision_utc.to_numpy(np.int64)
    aligned = (last//15)*15
    use = (aligned >= project.LOW) & (aligned < project.HIGH) & x.spot.notna().to_numpy()
    values, found = project.lookup(market, 15, aligned[use], 1, PROJECT)
    x[PROJECT] = np.nan
    x.loc[use, PROJECT] = values.to_numpy().astype(float)
    x["project_exact"] = 0.
    x.loc[use, "project_exact"] = found.astype(float)
    x["project_clock_age"] = np.where(x.project_exact.eq(1), last-aligned, np.nan)
    assert x.project_clock_age.dropna().between(0,14).all()
    return x


def reference(market):
    days = schedule(market)
    tape = c.source.Tape(market)
    assert tape.receipt["latest_decoded_normalized_minute"] < "2022-01-01"
    day_bits, base_bits, review_bits = [], [], []
    traces = []
    for day in days.itertuples(index=False):
        if day.admitted:
            quotes, _ = c.source.market_day(tape, day.open_minute, day.close_minute)
        else:
            quotes = np.full((max(0, day.session_minutes), 8), np.nan)
        open_bid, open_ask = pair(quotes, 0)
        close_bid, close_ask = pair(quotes, len(quotes)-1)
        low, high = extrema(quotes, 0)
        day_bits.append({"open_bid": open_bid, "open_ask": open_ask, "close_bid": close_bid,
                         "close_ask": close_ask, "open_px": (open_bid+open_ask)/2,
                         "close_px": (close_bid+close_ask)/2, "day_low": low, "day_high": high})
        review = day.session_minutes-2
        review_bits.append({"decision_utc": day.open_minute+review, **prefix(quotes, review, day.adr)})
        for clock in CLOCKS:
            offset = day.session_minutes-clock
            data = prefix(quotes, offset, day.adr)
            bid, ask = pair(quotes, offset+1) if offset >= 1 else np.full(2, np.nan)
            tail_low, tail_high = extrema(quotes, offset) if offset >= 1 else (np.nan, np.nan)
            base_bits.append({"sid": day.sid, "clock": clock, "decision_utc": day.open_minute+offset,
                              "has_clock": offset >= 1, "entry_bid": bid, "entry_ask": ask,
                              "tail_low": tail_low, "tail_high": tail_high, **data})
            if day.year == 2018 and clock == 60 and len(traces) < 4 and np.isfinite([bid,ask,close_bid,close_ask]).all():
                masked = quotes.copy()
                masked[offset:] = np.nan
                check = prefix(masked, offset, day.adr)
                np.testing.assert_allclose(list(check.values()), list(data.values()), rtol=0, atol=0, equal_nan=True)
                clock_utc = day.open_minute+offset
                direct_bid, direct_ask, seen, event = tape.opens(np.array([clock_utc+1,day.flatten_minute])*60_000)
                assert seen.all()
                np.testing.assert_allclose(direct_bid, [bid,close_bid], rtol=0, atol=0)
                np.testing.assert_allclose(direct_ask, [ask,close_ask], rtol=0, atol=0)
                traces.append({"session": day.session, "decision_utc_minute": int(clock_utc), "prefix_equal": True,
                               "t_plus_one_bid_ask": [float(bid),float(ask)], "terminal_bid_ask": [float(close_bid),float(close_ask)],
                               "fx_source_open_ms": [int(i) if np.isfinite(i) else None for i in event]})
    dates = pd.concat([days, pd.DataFrame(day_bits)], axis=1)
    completed = features_daily(dates)
    prior = completed[BASE+EXTRA].shift()
    own = {"weekday", "session_minutes", "calendar_nights_since_previous_session"}
    keep = completed.drop(columns=list(set(BASE+EXTRA)-own)).copy()
    for field in set(BASE+EXTRA)-own:
        keep[field] = prior[field]
    common = list(dict.fromkeys(["sid","market","session","date_id","year","admitted","calendar_status","fomc",
                                "open_minute","close_minute","flatten_minute", *BASE, *EXTRA]))
    origins = pd.DataFrame(base_bits).merge(keep[common], on="sid", validate="many_to_one")
    origins["lag_gap"] = 1e4*np.log(dates.open_px/dates.close_px.shift()).to_numpy()[origins.sid]
    review = pd.concat([keep[common], pd.DataFrame(review_bits)], axis=1)
    review["lag_gap"] = 1e4*np.log(dates.open_px/dates.close_px.shift())
    x = attach_archive(origins,market)
    r = attach_archive(review,market)
    return x, dates, r, {"safe_tape": tape.receipt, "direct_open_and_prefix_traces": traces,
                          "project_15m_partition": project.tape(market,15)[3],
                          "unadmitted_scheduled_sessions": int((~dates.admitted).sum())}
