"""Safe quote inputs, causal clock coordinates, and label-stage boundaries."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[env] = "1"
import sys
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LANE = PARENT.parent
WAVE = LANE / "market_math_wave1_20261129"
sys.path.insert(0, str(PARENT / "02_memory"))
import memory_data as old
sys.path.insert(0, str(PARENT))
import project_features as project
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

digest, read, save = old.digest, old.load, old.save_json
MARKETS = old.MARKETS
FRAMES = (5, 15, 1)
START = old.minute("2013-01-01")
LAST = old.LAST
HORIZON = 15
BASE_T = 15.
THRESHOLD = 1.25
INNER_CUT = old.minute("2015-12-21")
INNER_TEST = old.minute("2016-01-01")
FREQ = np.reciprocal(np.array([np.pi, np.e]))
EXTRA_MARKETS = ("EURUSD", "USTech")
BANK = np.random.default_rng(29112912).uniform(-.10, .10, 19)
UNIFORM = np.linspace(-.10, .10, 19)
PROJECT_FIELDS = (*project.MOMENTUM, "tr20_bps", "source_spread_bps", "return_1_bps", "return_3_bps",
                  "range3_tr20", "range12_tr20", "close_from_open_tr20", "prior_session_position_unclipped")
RAW = ("b", "spr_b", "rv5_b", "rv15_b", "rv60_b", "r1_b", "r3_b", "r12_b",
       "range15_b", "range60_b", "loc60", "since_open_span", "phase", "dow_sin", "dow_cos",
       "scheduled_gap", "session_variance_raw", "open_elapsed", "known_project")
BASE = RAW + tuple("p_" + x for x in PROJECT_FIELDS)
KEY = ("market", "frame", "day", "decision", "maturity", "open_minute", "close_minute",
       "anchor", "barrier_bps", "break_clock", "known_project", "elapsed")


def seal(name, paths, **extras):
    save(ROOT / name, {"files": {p.name: digest(p) for p in paths},
                       "utc": datetime.now(timezone.utc).isoformat(), **extras})


def verify(name):
    receipt = read(ROOT / name)
    assert all(digest(ROOT / k) == v for k, v in receipt["files"].items()), name
    return receipt


def table(name, frame):
    path = ROOT / name
    if path.exists():
        raise FileExistsError(path)
    frame.to_parquet(path, index=False, compression="zstd")


def inputs(registration=False):
    names = [
        WAVE / "DELIVERY.json", *(WAVE / key for key in ("MODEL_DETAILS.md", "REVIEWED_20.csv",
           "SECONDARY_forward_SCORES.csv", "SOURCE_LIMITS.json")),
        PARENT / "project_features.py", PARENT / "SOURCE_MAP.md", PARENT / "BRIEF.md",
        project.ARCHIVE / "DELIVERY.json", PARENT / "02_memory" / "memory_data.py",
        PARENT / "02_memory" / "DELIVERY.json",
        old.LANE / "multi_market_ew" / "panel_market.py",
        old.LANE / "multi_market_ew" / "SOURCES.json",
        old.LANE / "market_math_research_agenda_shopster_20261129" / "EXPERIMENTS_01_20.csv",
        old.OLD / "DELIVERY.json", *(old.OLD / f"SESSIONS_{m}.parquet" for m in MARKETS),
    ]
    found = {str(path): digest(path) for path in names}
    expected = read(WAVE / "DELIVERY.json")["files"]
    assert all(found[str(p)] == expected[p.name] for p in names if p.parent == WAVE and p.name != "DELIVERY.json")
    assert found[str(project.ARCHIVE / "DELIVERY.json")] == project.ARCHIVE_PIN
    if registration:
        save(ROOT / "SOURCE_PINS.json", found)
    else:
        assert found == read(ROOT / "SOURCE_PINS.json")


def session_calendar(market):
    cal = old.sessions(market).copy()
    op, cl = cal.open_minute.to_numpy(), cal.close_minute.to_numpy()
    if market in old.source.FX:
        as_min = lambda local: pd.to_datetime(cal.session + " " + local).dt.tz_localize(
            "Europe/London").dt.as_unit("ns").astype("int64") // (60 * 10**9)
        london_open, london_close = as_min("08:00"), as_min("17:00")
        admitted = london_open.ge(op).to_numpy() & london_open.lt(cl).to_numpy()
        cal = cal.loc[admitted].copy()
        cal["open_minute"] = london_open.loc[admitted]
        cal["close_minute"] = np.minimum(london_close.loc[admitted], cal.close_minute)
    assert cal.session.max() <= LAST and (cal.close_minute > cal.open_minute).all()
    return cal.reset_index(drop=True)


def marks(tape, minutes, with_spread=False):
    m = np.asarray(minutes)
    p = tape.index.get_indexer(m.ravel() * old.MILLIS)
    pos = p.clip(0)
    keep = (p >= 0) & tape.valid[pos]
    bid, ask = (tape.x[k + "_close"][pos] for k in ("bid", "ask"))
    mid = (np.rint(bid*tape.unit) + np.rint(ask*tape.unit)) / (2*tape.unit)
    values = np.where(keep, mid, np.nan).reshape(m.shape)
    if with_spread:
        return values, np.where(keep, 10000. * (ask-bid) / mid, np.nan).reshape(m.shape)
    return values


def begin_between(sumline, a, b):
    return sumline[b] - sumline[a]


def causal(tape, start, end, decisions, frame, day, year, prev_end):
    pre = 61
    price, spread = marks(tape, np.arange(start - pre, end), with_spread=True)
    lp = np.log(price) * 10000.
    speed = np.r_[0., np.diff(lp)]
    bad = np.cumsum(~np.isfinite(speed))
    energy = np.cumsum(np.nan_to_num(speed)**2)
    n = decisions - start
    at = pre + n - 1
    actual = price[at]
    recent = {k: np.where(begin_between(bad, at-k, at) == 0,
                          np.sqrt(np.maximum(0., begin_between(energy, at-k, at))), np.nan)
              for k in (5, 15, 60)}
    base = np.maximum(.5*recent[60], 10000.*np.log1p(1./(tape.unit*actual)))
    width = THRESHOLD*base
    offset0 = pre - 1
    session_var = np.where(begin_between(bad, offset0, at) == 0,
                           begin_between(energy, offset0, at), np.nan)
    abs_move = np.maximum.accumulate(lp[pre:]) - np.minimum.accumulate(lp[pre:])
    past = {k: sliding_window_view(lp, k + 1)[at-k] for k in (15, 60)}
    span = {k: past[k].max(1) - past[k].min(1) for k in (15, 60)}
    loc = np.divide(lp[at] - past[60].min(1), span[60],
                    where=span[60] > 0., out=np.full(len(at), np.nan)) - .5

    detector = np.arange(65, end - start + 1, 5)
    e = np.full(len(n), -999)
    if len(detector):
        det_at = pre + detector - 1
        rulers = sliding_window_view(lp, 60)[det_at - 60]
        known = np.isfinite(rulers).all(axis=1) & np.isfinite(lp[det_at])
        broke = known & ((lp[det_at] > rulers.max(1)) | (lp[det_at] < rulers.min(1)))
        event = np.maximum.accumulate(np.where(broke, detector, -999))
        ambiguous = np.maximum.accumulate(np.where(~known, detector, -999))
        event[event <= ambiguous] = -999
        i = np.searchsorted(detector, n, side="right") - 1
        e[i >= 0] = event[i[i >= 0]]
    eref = np.maximum(offset0 + e, offset0)
    event_clean = (e >= 0) & (begin_between(bad, eref, at) == 0)
    elapsed_event = np.where(event_clean, n - e, np.nan)
    event_var = np.where(event_clean, begin_between(energy, eref, at), np.nan)
    week = (day + 3) % 7
    return pd.DataFrame({
        "market": tape.market, "frame": frame, "day": day, "year": year, "decision": decisions, "maturity": decisions + HORIZON,
        "open_minute": start, "close_minute": end, "anchor": actual, "barrier_bps": width,
        "elapsed": n, "break_clock": np.where(event_clean, start + e, -1), "event_elapsed": elapsed_event,
        "event_variance_raw": event_var, "session_variance_raw": session_var, "variance_rate": recent[60]**2 / 60.,
        "b": np.log1p(base), "spr_b": spread[at] / base, "rv5_b": recent[5] / base,
        "rv15_b": recent[15] / base, "rv60_b": recent[60] / base,
        **{f"r{k}_b": (lp[at] - lp[at-k]) / base for k in (1, 3, 12)},
        "range15_b": span[15] / base, "range60_b": span[60] / base, "loc60": loc,
        "since_open_span": np.log1p(abs_move[n-1]), "phase": n / (end-start),
        "dow_sin": np.sin(2*np.pi*week/7), "dow_cos": np.cos(2*np.pi*week/7),
        "scheduled_gap": np.log1p(max(0, start - prev_end)) if prev_end > 0 else np.nan,
        "open_elapsed": np.log1p(n),
    })


def endpoints(tape, rows, phase):
    if phase == "out":
        assert (ROOT / "FORECAST_LOCK.json").is_file()
        assert rows.year.ge(2018).all() and rows.maturity.lt(old.END).all()
    else:
        assert rows.maturity.lt(old.FIT_CUT if phase == "fit" else old.CAL_CUT).all()
    t = rows.decision.to_numpy()
    assert (rows.maturity == t + HORIZON).all()
    raw = marks(tape, t[:, None] + np.arange(HORIZON)[None, :])
    anchor = rows.anchor.to_numpy(dtype=float)
    width = rows.barrier_bps.to_numpy(dtype=float)
    dist = np.abs(10000.*np.log(raw / anchor[:, None]))
    full = np.isfinite(raw).all(axis=1)
    cross = np.any(dist >= width[:, None], axis=1)
    good = np.isfinite(width) & np.isfinite(anchor)
    y = np.select((good & cross, good & full), (1, 0), default=-1).astype("int8")
    first = np.where(cross & good, (dist >= width[:, None]).argmax(axis=1) + 1, -1)
    return pd.DataFrame({"truth": y, "full_future": full, "first_witness_minute": first,
                         "future_minutes_observed": np.isfinite(raw).sum(1)})


def features(market):
    verify("DESIGN_SEAL.json")
    tape = old.Tape(market)
    roster = session_calendar(market)
    base_parts = {frame: [] for frame in FRAMES}
    last_end = -1
    for row in roster.itertuples(index=False):
        start, end = int(row.open_minute), int(row.close_minute)
        stop = end - HORIZON
        if stop < start + 30:
            continue
        # Use one dense shared physical prefix, then take each registered close lattice.
        all_t = np.arange(start + 30, stop + 1, dtype=np.int64)
        cols = causal(tape, start, end, all_t, 0, int(row.date_id), int(row.year), last_end)
        for frame in FRAMES:
            take = (all_t - start) % (7 if frame == 1 else frame) == 0
            native = cols.loc[take].copy()
            native["frame"] = frame
            base_parts[frame].append(native)
        last_end = end
    all_data, audit = [], []
    for frame in FRAMES:
        g = pd.concat(base_parts[frame], ignore_index=True)
        g = g.loc[g.maturity.lt(old.END)].reset_index(drop=True)
        extra, found = project.lookup(market, frame, g.decision.to_numpy(), 1, fields=PROJECT_FIELDS)
        g["known_project"] = found
        g = pd.concat((g, extra.add_prefix("p_")), axis=1)
        g["phase_id"] = np.select(
            [g.year.le(2016) & g.maturity.lt(old.FIT_CUT), g.year.eq(2017) & g.maturity.lt(old.CAL_CUT),
             g.year.ge(2018)], ["fit", "cal", "out"], default="purge",
        )
        g["truth"] = -1
        for period in ("fit", "cal"):
            i = g.phase_id.eq(period)
            g.loc[i, "truth"] = endpoints(tape, g.loc[i], period).truth.to_numpy()
        k = np.flatnonzero(found & g.phase_id.eq("out").to_numpy() & g.barrier_bps.notna().to_numpy())[0]
        z = g.iloc[k]
        raw_last = marks(tape, np.array([z.decision - 1]))[0]
        assert raw_last == z.anchor
        past = marks(tape, np.arange(z.decision - 61, z.decision))
        var60 = np.sum(np.diff(np.log(past)*10000.)**2)
        width = THRESHOLD * max(.5*np.sqrt(var60), 10000.*np.log1p(1./(tape.unit*z.anchor)))
        np.testing.assert_allclose(width, z.barrier_bps, atol=1e-10, rtol=1e-10)
        once, once_has = project.lookup(market, frame, g.decision.iloc[k:k+1].to_numpy(), 1, fields=PROJECT_FIELDS)
        assert once_has[0]
        np.testing.assert_array_equal(once.iloc[0], extra.iloc[k])
        audit.append({"market": market, "frame": frame, "decision": int(z.decision),
                      "last_source_minute": int(z.decision - 1), "known_anchor": float(raw_last),
                      "barrier_bps": float(width), "earlier_lookback_first_minute": int(z.decision - 61),
                      "project_axis_receipt": project.tape(market, frame)[3], "matching_project_rows": int(found.sum())})
        for col in (*BASE, "event_elapsed", "event_variance_raw", "variance_rate"):
            if col != "known_project":
                g[col] = g[col].astype("float32")
        all_data.append(g)
    table(f"FEATURES_{market}.parquet", pd.concat(all_data, ignore_index=True))
    save(ROOT / f"SOURCE_{market}.json", {"tape": tape.receipt, "prefix_tracers": audit})
    print("Prepared", market, [len(t) for t in all_data], flush=True)


def register():
    inputs(registration=True)
    save(ROOT / "FREQUENCIES.json", {
        "event_base_minutes": BASE_T, "threshold_scale": THRESHOLD, "nominal_frequencies_per_base": FREQ.tolist(),
        "nominal_period_minutes": (BASE_T / FREQ).tolist(), "same_separation": float(np.diff(FREQ)[0]),
        "random_translations": BANK.tolist(), "grid_translations": UNIFORM.tolist(),
        "neighbors": [-.015, .015], "origin_shift": 7., "ordinary_exponential_translation": .05,
    })
    seal("DESIGN_SEAL.json", [ROOT / n for n in ("PROTOCOL.md", "FEATURES.md", "period_data.py",
                                                "SOURCE_PINS.json", "FREQUENCIES.json")],
         forward_outcomes_opened=0)


def prepare():
    inputs()
    for market in MARKETS:
        features(market)
    files = [ROOT / f"{key}_{market}.{ext}" for market in MARKETS
             for key, ext in (("FEATURES", "parquet"), ("SOURCE", "json"))]
    seal("FEATURE_LOCK.json", files, forward_outcomes_opened=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "prepare"))
    {"register": register, "prepare": prepare}[parser.parse_args().stage]()
