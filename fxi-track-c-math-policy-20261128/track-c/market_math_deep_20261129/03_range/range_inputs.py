"""Immutable inputs and causal forecast matrices for experiment 03."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import sys
from pathlib import Path
from datetime import datetime, timezone

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
LANE = ROOT.parent.parent
WAVE = LANE / "market_math_wave1_20261129"
ZETA = LANE / "zeta_sat_transfer"
GCC = Path("D:/gcc-task-evidence/gcc-track-c-range-2007-2021-20261129-release-01")
GCC_PIN = "e01dcbe3db14d5a3bd7ef1a9e10fcde9c78d52729f77e2bf2c3a675a96f3e7d7"
sys.path.insert(0, str(ROOT.parent / "02_memory"))
import memory_data as old
sys.path.insert(0, str(WAVE))
from rulers import build as venue_rulers
from daily import USPATH, WIT, POINTER
sys.path.insert(0, str(ROOT.parent))
import project_features as project
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

d, digest, load, save = old.minute, old.digest, old.load, old.save_json
MARKETS = old.MARKETS
STOCKS = {"AAPL": "AAPL.OQ", "MSFT": "MSFT.OQ", "HBI": "HBI.N^L25"}
TRACKS = ("excursion15", "span15", "sigma15", "daily", "weekly")
Q = np.array([.10, .50, .80, .90])
LAST = old.LAST
CLOCK = ("slot1", "slot2", "slot3", "weekday_sin", "weekday_cos")
LOCAL = (*CLOCK, "prev1", "prev5", "prev20", "ew_scale", "trail_count", "b", "vshort", "vmid", "vlong")
CONTEXT = ("lag_daily1", "lag_daily5", "lag_daily20", "lag_week1", "lag_week4", "adr14_bps", "awr14_bps",
           "elapsed_since_open", "range_sofar")
PATH = ("spread_rel", "activity", "location", "mom1", "mom3", "mom12", "close_position", "opening_body",
        "macd", "macd_change", "rads_level", "rads_gap", "ema174_distance",
        "p_tr20_bps", "p_source_spread_bps", "p_return_1_bps", "p_return_3_bps", "p_close_from_open_tr20",
        "p_range3_tr20", "p_move_from_session_open", "p_prior_session_position_unclipped")
FIELDS = (*project.MOMENTUM, *(k[2:] for k in PATH if k.startswith("p_")))
QUANTILES = ("p10", "p50", "p80", "p90")
IDENTITY = ("market", "frame", "target", "decision", "maturity", "day", "year", "slot",
            "support", "project_exact", "trail_count", "regime")


def seal(name, paths, **extras):
    save(ROOT / name, {"files": {p.name: digest(p) for p in paths}, **extras,
                       "utc": datetime.now(timezone.utc).isoformat()})


def verify(name):
    obj = load(ROOT / name)
    assert all(digest(ROOT / k) == v for k, v in obj["files"].items()), name
    return obj


def parquet(path, df):
    if path.exists():
        raise FileExistsError(path)
    df.to_parquet(path, index=False, compression="zstd")


def paths():
    market_files = [
        ZETA / f"{pre}_{m}{suffix}"
        for m in MARKETS
        for pre, suffix in (("INPUTS", ".parquet"), ("INPUT_SEAL", ".json"), ("FORWARD", ".parquet"),
                            ("FORWARD_SEAL", ".json"), ("PRIOR_V2", ".parquet"), ("PRIOR_V2_SEAL", ".json"),
                            ("PRED", "_5.npz"), ("PRED", "_15.npz"))
    ]
    return [
        *market_files, ZETA / "DELIVERY.json", ZETA / "FORWARD_SEAL.json",
        *[WAVE / name for name in ("DELIVERY.json", "rulers.py", "common.py", "daily.py", "GCC_RECEIPT.json",
                                   "DAILY_IDENTICAL_DATES.csv", "DAILY_pilot_DAY_SCORES.parquet",
                                   "DAILY_pilot_CALLS.parquet", "review_checks.py",
                                   "DAILY_pilot_SOURCE.json", "DAILY_pilot_forward_CONTRASTS.csv",
                                   "DAILY_IDENTICAL_CONTRASTS.csv")],
        ROOT.parent / "02_memory" / "memory_data.py", ROOT.parent / "project_features.py",
        ROOT.parent / "SOURCE_MAP.md", old.OLD / "SOURCES.json",
        old.EVIDENCE / "fxi-track-c-feature-handoff-20261129" / "DELIVERY.json",
        project.ARCHIVE / "DELIVERY.json", POINTER, USPATH / "READY.json", WIT,
        *(USPATH / f"{m}_{field}.json" for m in STOCKS for field in ("ANCESTRY", "MODEL")),
        GCC / "MANIFEST.json", GCC / "CALENDAR.json", GCC / "ROSTER.json", GCC / "DAILY_RANGES.parquet",
    ]


def source_pins(register=False):
    actual = {str(p): digest(p) for p in paths()}
    zeta_hashes = load(ZETA / "DELIVERY.json")["files_sha256"]
    wave_hashes = load(WAVE / "DELIVERY.json")["files"]
    for path, manifest in [(p, zeta_hashes) for p in paths() if p.parent == ZETA and p.name != "DELIVERY.json"]:
        assert actual[str(path)] == manifest[path.name], path
    for path, manifest in [(p, wave_hashes) for p in paths() if p.parent == WAVE and p.name != "DELIVERY.json"]:
        assert actual[str(path)] == manifest[path.name], path
    gcc_reply = load(WAVE / "GCC_RECEIPT.json")
    assert actual[str(GCC / "MANIFEST.json")] == GCC_PIN == gcc_reply["manifest_sha256"]
    assert actual[str(project.ARCHIVE / "DELIVERY.json")] == project.ARCHIVE_PIN
    if register and not (ROOT / "SOURCE_PINS.json").exists():
        save(ROOT / "SOURCE_PINS.json", actual)
    else:
        assert actual == load(ROOT / "SOURCE_PINS.json")


def gcc_audit():
    files = load(GCC / "MANIFEST.json")["files"]
    for name, cert in files.items():
        p = GCC / name
        assert p.stat().st_size == cert["bytes"] and digest(p) == cert["sha256"]
    keys = ["local_date", "next_session_date", "adjacency_status"]
    panel = pq.read_table(GCC / "DAILY_RANGES.parquet", columns=keys, use_threads=False).to_pandas()
    panel["local_date"] = pd.to_datetime(panel.local_date)
    panel["next_session_date"] = pd.to_datetime(panel.next_session_date)
    assert panel.local_date.max() < pd.Timestamp("2022-01-01")
    links = panel[panel.next_session_date.notna()]
    assert len(links) == 15 and links.adjacency_status.eq("SUPPORTED").all()
    assert links.local_date.eq("2012-10-24").all() and links.next_session_date.eq("2012-10-29").all()
    assert (~links.local_date.between("2013-01-01", LAST)).all()
    assert load(WAVE / "GCC_RECEIPT.json")["primary_eligible_next_pairs"] == 0
    save(ROOT / "GCC_METADATA.json", {
        "release_manifest_sha256": GCC_PIN, "columns_decoded": keys, "member_ranges_decoded": 0,
        "release_rows": len(panel), "release_max": str(panel.local_date.max().date()), "certified_links_total": len(links),
        "single_certified_transition": ["2012-10-24", "2012-10-29"], "fit_rehearsal_development_pairs": 0,
    })


def calendar(market):
    tab = venue_rulers(market)
    assert tab.session.is_monotonic_increasing and tab.session.is_unique
    return tab


def stock_sources(xnys):
    pins = load(USPATH / "READY.json")["inputs"]
    witness = load(WIT)
    assert digest(WIT) == "23698387a98d565844dd6112652896911d462b28ded8e071f3d8f973af40721d"
    assert digest(POINTER) == "b929c98aad4bca09219ce9a208dfbc4d1f2fdcd59753d829c48c3f9fa7bcb885"
    end = xnys[xnys.session.le("2020-12-31")].copy().reset_index(drop=True)
    assert end.session[end.session.str.startswith("2020")].tolist() == witness["year"]
    datasets, proof = {}, {}
    original = load(WAVE / "DAILY_pilot_SOURCE.json")
    for market, ric in STOCKS.items():
        path, model = (USPATH / f"{market}_{kind}.json" for kind in ("ANCESTRY", "MODEL"))
        assert digest(path) == pins[ric]["ancestry"]["sha256"] == original[market]["sha256"]
        assert digest(model) == pins[ric]["model"]["sha256"]
        ident = load(model)["instrument"]
        assert ident["source_identifier"] == ric and ident["permanent_id"] == original[market]["identity"]
        a = pd.DataFrame(load(path), columns=("session", "open", "high", "low", "close", "volume")).set_index("session").astype(float)
        assert a.index.is_unique and a.index.max() == "2020-12-31"
        w = witness["by_security"][ident["permanent_id"]]
        raw, adj = np.asarray(w["raw_2020"], float), np.asarray(w["adjusted_2020"], float)
        np.testing.assert_allclose(a.loc[witness["year"]], adj, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(np.log(raw[:, 1] / raw[:, 2]), np.log(adj[:, 1] / adj[:, 2]), rtol=1e-9, atol=1e-10)
        aligned = a.reindex(end.session).reset_index(drop=True)
        ok = (aligned.low > 0) & (aligned.low <= aligned[["open", "close"]].min(axis=1)) & (
            aligned.high >= aligned[["open", "close"]].max(axis=1)) & aligned.volume.gt(0)
        cfg = end[["session", "date_id", "year", "open_minute", "close_minute"]].copy()
        cfg["admitted"] = True
        assert (cfg.close_minute > 0).all()
        for col in ("open", "high", "low", "close"):
            cfg[col] = aligned[col].where(ok)
        cfg["adr14"] = (cfg.high - cfg.low).shift().rolling(14).mean()
        cfg["awr14"] = np.nan
        datasets[market] = cfg
        proof[market] = {"identity": ident["permanent_id"], "source_identifier": ric, "ancestry_sha256": digest(path),
                         "valid_dates": int(ok.sum()), "witness_2020_rows": len(adj), "source_end": a.index.max()}
    return datasets, proof


def value(tape, slots, field, side=None):
    ix = tape.index.get_indexer(np.asarray(slots).ravel() * old.MILLIS)
    pos = ix.clip(0)
    ok = (ix >= 0) & tape.valid[pos]
    if side:
        values = tape.x[f"{side}_{field}"][pos]
    else:
        values = (np.rint(tape.x[f"bid_{field}"][pos] * tape.unit)
                  + np.rint(tape.x[f"ask_{field}"][pos] * tape.unit)) / (2 * tape.unit)
    return np.where(ok, values, np.nan).reshape(np.shape(slots))


def session_prices(tape, days):
    z = days[["session", "date_id", "year", "open_minute", "close_minute", "admitted",
              "high", "low", "adr14", "awr14"]].copy()
    z[["high", "low"]] = z[["high", "low"]].where(z.admitted)
    z["close"] = np.where(z.admitted, value(tape, z.close_minute.to_numpy() - 1, "close", "bid"), np.nan)
    z["open"] = np.where(z.admitted, value(tape, z.open_minute.to_numpy(), "open", "bid"), np.nan)
    return z


def log_range(hi, lo):
    return 10000. * np.log(hi / lo)


def historical_shape(g, span):
    close = g.close.to_numpy()
    previous = np.r_[np.nan, close[:-1]]
    connected = np.isfinite(close) & np.isfinite(previous)
    mc, ema, _ = old.simple_indicators(close, connected)
    rd = old._rads(np.nan_to_num(close), connected)
    normal = pd.Series(span).rolling(20, min_periods=5).mean().to_numpy()
    denom = np.where(normal > 0, normal, np.nan) * close
    anchor = g.high - g.low
    return pd.DataFrame({
        "close_position": ((g.close - g.low) / anchor.where(anchor > 0) - .5).to_numpy(),
        "opening_body": log_range(g.close, g.open).to_numpy(),
        "macd": mc * 10000. / denom, "macd_change": np.r_[np.nan, np.diff(mc)] * 10000. / denom,
        "rads_level": (rd[:, 0] - 50.) / 100., "rads_gap": (rd[:, 0] - rd[:, 1]) / 100.,
        "ema174_distance": (close - ema) * 10000. / denom,
    })


def bands(past):
    support = np.isfinite(past).sum(axis=1)
    valid = support >= 5
    tab = np.full((len(past), 4), np.nan)
    tab[valid] = np.nanquantile(past[valid], Q, axis=1).T
    w = np.exp(-np.log(2) / 5. * np.arange(past.shape[1], dtype=float))
    denom = np.isfinite(past) @ w
    ewm = np.divide(np.nan_to_num(past) @ w, denom, where=valid, out=np.full(len(past), np.nan))
    return tab, ewm, support


def columns_history(past):
    empirical, ewm, support = bands(past)
    x = pd.DataFrame(empirical, columns=[f"raw_{name}" for name in QUANTILES])
    x["trail_count"], x["ew_scale"] = support, ewm
    x["prev1"] = past[:, 0]
    for n in (5, 20):
        z = past[:, :n]
        count = np.isfinite(z).sum(axis=1)
        x[f"prev{n}"] = np.divide(np.nansum(z, axis=1), count,
                                 where=count >= (3 if n == 5 else 5), out=np.full(len(z), np.nan))
    x["strict20"] = support == 20
    return x


def completed_weeks(g):
    date = pd.to_datetime(g.session)
    monday = date - pd.to_timedelta(date.dt.weekday, unit="D")
    g = g.assign(monday=monday)
    w = g.assign(good=g.admitted & g.high.notna() & g.low.notna()).groupby("monday").agg(
        high=("high", "max"), low=("low", "min"), valid=("good", "all"), day=("date_id", "last"),
        close_minute=("close_minute", "last"), opening=("open", lambda x: x.iloc[0]),
        closing=("close", lambda x: x.iloc[-1]),
        first_date=("session", "first"), last_date=("session", "last"),
    )
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="7D"))
    full = (w.index >= pd.Timestamp("2013-01-01")) & (w.index + pd.Timedelta(days=4) <= date.max())
    w["span"] = log_range(w.high, w.low).where(w.valid.eq(True) & full)
    w["full_clock"] = full & w.close_minute.gt(0)
    return g, w


def longer_features(g):
    g, weeks = completed_weeks(g)
    span = log_range(g.high, g.low)
    ctx = pd.DataFrame(index=g.index)
    for k in (1, 5, 20):
        ctx[f"lag_daily{k}"] = span.shift().rolling(k).mean()
    for k in (1, 4):
        ctx[f"lag_week{k}"] = g.monday.map(weeks.span.shift().rolling(k).mean())
    ctx["adr14_bps"] = log_range(g["low"] + g.adr14, g["low"])
    ctx["awr14_bps"] = log_range(g["low"] + g.awr14, g["low"])
    return g, span, weeks, ctx


def annotate(rows, market, frame, task, day, decision, maturity, slot, support, exact):
    rows["market"], rows["frame"], rows["target"] = market, str(frame), task
    rows["day"] = np.asarray(day, dtype="int32")
    rows["year"] = pd.to_datetime(rows.day, unit="D").dt.year
    rows["decision"], rows["maturity"] = np.asarray(decision, dtype="int64"), np.asarray(maturity, dtype="int64")
    rows["slot"], rows["support"], rows["project_exact"] = slot, support, exact
    week = (rows.day + 3) % 7
    rows["weekday_sin"], rows["weekday_cos"] = np.sin(2*np.pi*week/7), np.cos(2*np.pi*week/7)
    for k in (1, 2, 3):
        rows[f"slot{k}"] = rows.slot.eq(k).astype(float)
    for name in (*LOCAL, *CONTEXT, *PATH):
        if name not in rows:
            rows[name] = np.nan
    rows["phase"] = np.select(
        [(rows.year <= 2016) & rows.maturity.lt(old.FIT_CUT),
         rows.year.eq(2017) & rows.maturity.lt(old.CAL_CUT),
         rows.year.ge(2018) & rows.maturity.lt(old.END)], ["fit", "cal", "out"], default="purge",
    )
    assert (rows.maturity > rows.decision).all() and (rows.maturity < old.END).all()
    return rows


def native_longer(g, market):
    g, span, w, x = longer_features(g)
    raw_path = historical_shape(g, span).add_suffix("")
    exact = raw_path[["macd", "rads_gap"]].notna().all(axis=1)
    d0 = columns_history(np.column_stack([span.shift(k) for k in range(20)]))
    daily = pd.concat((d0, x.reset_index(drop=True), raw_path), axis=1)
    f = annotate(daily.iloc[:-1].copy(), market, "1D", "daily", g.date_id.iloc[:-1], g.close_minute.iloc[:-1],
                 g.close_minute.iloc[1:], pd.to_datetime(g.session).dt.weekday.iloc[:-1].to_numpy(),
                 d0.trail_count.iloc[:-1].ge(5).to_numpy() & span.iloc[:-1].notna().to_numpy(), exact.iloc[:-1].to_numpy())
    f["label_index"] = np.arange(1, len(g))
    w0 = columns_history(np.column_stack([w.span.shift(k) for k in range(20)]))
    w0["lag_week1"] = w.span.shift().to_numpy()
    w0["lag_week4"] = w.span.shift().rolling(4).mean().to_numpy()
    week_end_day = pd.Index(w.day)
    chosen = w.close_minute.shift(-1).gt(0) & w.full_clock & w.full_clock.shift(-1, fill_value=False)
    choose = chosen.to_numpy()
    q = w0.loc[choose].copy().reset_index(drop=True)
    calendar_indices = pd.Index(g.date_id).get_indexer(week_end_day[choose])
    assert (calendar_indices >= 0).all()
    for name in ("lag_daily1", "lag_daily5", "lag_daily20", "adr14_bps", "awr14_bps"):
        q[name] = x[name].to_numpy()[calendar_indices]
    for cname in raw_path:
        q[cname] = raw_path[cname].to_numpy()[calendar_indices]
    q["opening_body"] = log_range(w.closing[choose], w.opening[choose]).to_numpy()
    q["close_position"] = ((w.closing[choose] - w.low[choose]) / (w.high[choose] - w.low[choose]).replace(0., np.nan) - .5).to_numpy()
    wrows = annotate(q, market, "1W", "weekly", w.day.to_numpy()[choose], w.close_minute.to_numpy()[choose],
                     w.close_minute.shift(-1).to_numpy()[choose], np.zeros(choose.sum(), dtype=int),
                     q.trail_count.ge(5).to_numpy() & w.span.notna().to_numpy()[choose], exact.iloc[calendar_indices].to_numpy())
    wrows["label_index"] = np.flatnonzero(choose) + 1
    return {"daily": (f, span.to_numpy()), "weekly": (wrows, w.span.to_numpy())}


def mideffects(values):
    base = values[..., :1]
    moves = log_range(values, base)
    return np.stack((np.abs(moves).max(-1), moves.max(-1) - moves.min(-1),
                     np.sqrt((np.diff(moves, axis=-1)**2).sum(-1))), axis=-1)


def intraday_panels(tape, days):
    market = tape.market
    want = ["decision_ms", "year", "slot", "eligible", "frame", "supported", "joint", "m0",
            "b", "vshort", "vmid", "vlong", "spread_rel", "activity", "location", "mom1", "mom3", "mom12"]
    roster = pq.read_table(ZETA / f"INPUTS_{market}.parquet", columns=want, use_threads=False).to_pandas()
    p0 = roster.loc[roster.frame.eq(5) & roster.eligible].reset_index(drop=True)
    t = p0.decision_ms.to_numpy() // old.MILLIS
    lookup = days.close_minute.to_numpy().searchsorted(t, side="left")
    valid_day = ((lookup < len(days)) & (days.open_minute.to_numpy()[lookup.clip(0, len(days) - 1)] < t)
                 & days.admitted.to_numpy()[lookup.clip(0, len(days) - 1)])
    lookup = lookup.clip(0, len(days) - 1)
    opening = days.open_minute.to_numpy()[lookup]
    stamp = t[:, None, None] - 1 - 15*np.arange(1, 21)[None, :, None] + np.arange(16)[None, None, :]
    minute_prices = value(tape, stamp, "close")
    old_ranges = mideffects(minute_prices)
    old_ranges[~(valid_day[:, None] & (stamp[:, :, 0] >= opening[:, None]))] = np.nan
    prior_audit = []
    _, _, _, long = longer_features(days)
    intraday_long = long.iloc[lookup].reset_index(drop=True)
    intraday_long.loc[~valid_day] = np.nan
    # Daily-source low and its outputs are not available until this session ends.
    previous_low = days.low.shift().to_numpy()[lookup]
    intraday_long["adr14_bps"] = np.where(valid_day, log_range(previous_low + days.adr14.to_numpy()[lookup], previous_low), np.nan)
    intraday_long["awr14_bps"] = np.where(valid_day, log_range(previous_low + days.awr14.to_numpy()[lookup], previous_low), np.nan)
    elapsed = t - opening
    intraday_long["elapsed_since_open"] = np.where(valid_day, np.log1p(np.maximum(elapsed, 0)), np.nan)
    intraday_long["range_sofar"] = np.nan
    # Same high-low basis for this feature's prefix and its causal audit.
    for j in range(len(t)):
        if valid_day[j] and 0 < elapsed[j] <= 1500:
            prefix_stamps = np.arange(opening[j], t[j])
            prefix = value(tape, prefix_stamps, "close")
            if np.isfinite(prefix).all():
                intraday_long.loc[j, "range_sofar"] = log_range(prefix.max(), prefix.min())
    heads = {}
    for frame in (5, 15):
        adopted = roster.loc[roster.frame.eq(frame) & roster.eligible].reset_index(drop=True)
        np.testing.assert_array_equal(adopted.decision_ms, p0.decision_ms)
        archive, found = project.lookup(market, frame, t, 1, fields=FIELDS)
        archive.rename(columns={n: "p_" + n for n in FIELDS if n not in project.MOMENTUM}, inplace=True)
        axes = project.tape(market, frame)[3]
        tracer = np.flatnonzero(found & adopted.supported.to_numpy() & (adopted.year == 2018).to_numpy())[0]
        again, found_one = project.lookup(market, frame, t[tracer:tracer + 1], 1, fields=FIELDS)
        assert found_one[0] and stamp[tracer].max() == t[tracer] - 1
        np.testing.assert_array_equal(again.iloc[0].to_numpy(), archive.iloc[tracer].to_numpy())
        past_only = mideffects(value(tape, stamp[tracer], "close"))
        use_window = valid_day[tracer] & (stamp[tracer, :, 0] >= opening[tracer])
        past_only[~use_window] = np.nan
        np.testing.assert_allclose(past_only, old_ranges[tracer], equal_nan=True)
        prior_audit.append({"market": market, "frame": frame, "decision": int(t[tracer]),
                            "latest_raw_price_minute": int(stamp[tracer].max()), "archive_exact_close": True,
                            "archived_axis_seal": axes, "context_clock_matches": int(valid_day.sum()),
                            "archived_clock_matches": int(found.sum()), "source_receipt": tape.receipt})
        with np.load(ZETA / f"PRED_{market}_{frame}.npz", allow_pickle=False) as legacy:
            width = pd.Series(legacy["b"] * legacy["L.v.base"][:, 3], index=legacy["t"] // old.MILLIS)
        for ix, task in enumerate(TRACKS[:3]):
            past = columns_history(old_ranges[:, :, ix])
            items = pd.concat((past, intraday_long, archive, adopted[["b", "vshort", "vmid", "vlong", "spread_rel",
                                                                       "activity", "location", "mom1", "mom3", "mom12"]]), axis=1)
            model = annotate(items, market, f"{frame}m", task, t // 1440, t, t + 15, adopted.slot.to_numpy(),
                             adopted.supported.to_numpy() & past.trail_count.ge(5).to_numpy(), found)
            model["legacy_q80"] = model.decision.map(width) if task == "excursion15" else np.nan
            model["joint_legacy"] = adopted.joint.to_numpy()
            heads[(frame, task)] = model
    return heads, prior_audit


def join_mature(tape_or_array, rows, stage):
    if stage == "out":
        assert (ROOT / "FORECAST_LOCK.json").is_file()
        assert rows.year.ge(2018).all() and rows.maturity.lt(old.END).all()
    else:
        assert rows.maturity.lt(old.FIT_CUT if stage == "fit" else old.CAL_CUT).all()
    if isinstance(tape_or_array, np.ndarray):
        return tape_or_array[rows.label_index.to_numpy(dtype=int)]
    t = rows.decision.to_numpy(dtype=int)
    axis = t[:, None] + np.arange(-1, 15)[None, :]
    values = value(tape_or_array, axis, "close")
    y = mideffects(values)
    index = rows.target.map({name: j for j, name in enumerate(TRACKS[:3])}).to_numpy(dtype=int)
    return y[np.arange(len(t)), index]
