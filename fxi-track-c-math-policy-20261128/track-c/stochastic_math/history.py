"""Causal native-chart history and separately admitted historical labels."""
from pathlib import Path
import os
import sys
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "asymmetric_range"
sys.path.insert(0, str(PREV))
from asym_data import BASE, FX, MIN, SYMBOLS, Tape, digest, fdata, indices, load, put, save, save_frame, ticks
from study_data import session_bars
from panel_market import save_csv
from asym_models import decision_values

MARKETS = tuple(SYMBOLS)
FRAMES = (5, 15)
LEVELS = (90, 95, 97.5)
QUANT = np.array([.1, .5, .9])
GAMMA = np.array([14.134725141735, 21.022039638772, 25.010857580146])
SPECTRA = ("zeta", "grid", "surrogate", "shift", "decay", "wallzeta", "wallgrid")
BEN = np.log10(1 + 1 / np.arange(1, 10))
DIGITS = ("standard", "rotated")
CODES = ("collatz", "scramble", "offset", "offperm")
COLNAMES = ("signed_endpoint", "signed_odd", "expansion", "odd")
DAY = 86_400_000


def level_name(q):
    return str(q).replace(".", "_")


def check_protocol():
    reg = load(ROOT / "REGISTRATION.json")
    assert digest(PREV / "DELIVERY.json") == reg["parent_delivery_sha256"]
    assert all(digest(ROOT / n) == h for n, h in reg["files"].items())


def good_period(frame, first_year, last_year):
    mask = frame.year.between(first_year, last_year)
    days = np.unique(frame.loc[mask, "decision_ms"].to_numpy() // DAY)
    if len(days) <= 10:
        raise ValueError("Insufficient eligible days for the registered embargo")
    return mask & (frame.decision_ms // DAY < days[-10])


def digit_array(values, factor):
    x = np.abs(values * factor)
    ok = np.isfinite(x) & (x > 0)
    safe = np.where(ok, x, 1.)
    mantissa = safe / 10. ** np.floor(np.log10(safe))
    near = np.rint(mantissa)
    mantissa = np.where(np.abs(mantissa - near) < 2e-12, near, mantissa)
    d = np.floor(mantissa).astype(int)
    return np.where(ok, np.where(d == 10, 1, d), 0)


def collatz_table():
    seeds = np.arange(1, 323)
    state = seeds.copy()
    peak = state.copy()
    odd_total = np.zeros_like(state)
    for _ in range(12):
        odd = state % 2
        odd_total += odd
        state = np.where(odd, (3 * state + 1) // 2, state // 2)
        peak = np.maximum(peak, state)
    frac = odd_total / 12.
    return np.column_stack([np.log(state / seeds), frac, np.log(peak / seeds), frac])


def encoded(last, vol):
    intensity = np.minimum(5, np.abs(last) / vol)
    table = collatz_table()
    rng = np.random.default_rng(20261128)
    perm = np.arange(len(table))
    for i in range(0, len(perm), 16):
        perm[i:i + 16] = rng.permutation(perm[i:i + 16])
    out = {}
    for label, offset, scrambled in [("collatz", 0, False), ("scramble", 0, True),
                                     ("offset", .5, False), ("offperm", .5, True)]:
        ix = np.floor(64 * intensity + offset).astype(int)
        features = table[perm[ix] if scrambled else ix].copy()
        features[:, :2] *= np.sign(last[:, None])
        out.update({label + "_" + key: features[:, j] for j, key in enumerate(COLNAMES)})
    return out


def frequency_set(name, frame):
    freq = GAMMA / GAMMA[0] / 16
    if name in ("grid", "wallgrid"):
        freq = np.linspace(freq[0], freq[-1], 3)
    elif name == "surrogate":
        g = np.sqrt(np.random.default_rng(2671).gamma(1.5, 1., size=2))
        freq = np.array([freq[0], freq[0] + np.ptp(freq) * g[0] / g.sum(), freq[-1]])
    elif name == "shift":
        freq = freq + np.ptp(freq) / 4
    if name.startswith("wall"):
        freq = freq * frame / 5
    assert freq.max() < .5
    return freq


def posterior_weights(name, frame, n):
    freq = frequency_set(name, frame)
    def covariance(lag):
        structured = (np.exp(-abs(lag) / 4) if name == "decay"
                      else np.cos(2 * np.pi * lag[..., None] * freq).mean(axis=-1))
        return .5 * structured + .5 * (lag == 0)
    lags = np.arange(1, n + 1)
    matrix = covariance(lags[:, None] - lags)
    cross = covariance(lags)
    inv = np.linalg.inv(matrix)
    weights = inv @ cross
    return weights, inv, 1. - cross @ weights


def gp_history(returns, vol, n_available, frame):
    features = {}
    for name in SPECTRA:
        mean = np.full(len(vol), np.nan)
        scale = mean.copy()
        for n in np.unique(n_available[n_available >= 4]):
            ix = n_available == n
            x = returns[ix, :n] / vol[ix, None]
            weights, inv, v = posterior_weights(name, frame, n)
            assert v > 0
            mean[ix] = (x @ weights) * vol[ix]
            quad = ((x @ inv) * x).sum(axis=1)
            scale[ix] = vol[ix] * np.sqrt(v * (6 + quad) / (6 + n))
        features[name + "_mean"] = mean
        features[name + "_scale"] = scale
    return features


def thresholds(ret, valid):
    series = np.where(valid, np.abs(ret), np.inf)
    past = np.lib.stride_tricks.sliding_window_view(np.pad(series, (32, 0), constant_values=np.inf), 32)
    count = np.isfinite(past).sum(axis=1)
    values = np.sort(past, axis=1)
    out = {}
    ix = np.arange(len(values))
    for q in LEVELS:
        at = (np.maximum(count, 1) - 1) * (q / 100)
        lo = np.floor(at).astype(int)
        hi = np.ceil(at).astype(int)
        with np.errstate(invalid="ignore"):
            v = values[ix, lo] + (at - lo) * (values[ix, hi] - values[ix, lo])
        out[q] = np.where(count >= 24, v, np.nan)
    return out


def build_history(tape, frame):
    full = fdata(tape.market, frame)
    df = full[full.eligible].reset_index(drop=True)
    ends, session, valid, ret, _, _, _ = session_bars(tape, df, frame)
    loc = ends.get_indexer(df.decision_ms.to_numpy())
    grid = loc[:, None] - np.arange(64)
    ix = grid.clip(0)
    ok = valid[ix] & (grid >= 0) & (loc[:, None] >= 0)
    bars = np.where(ok, ret[ix], np.nan)
    pre = bars[:, :32]
    b = df.b.to_numpy() * np.sqrt(frame / 15)
    tick = 1e4 / (2 * tape.unit * df.m0.to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vol = np.maximum.reduce([np.sqrt(np.nanmean(pre ** 2, axis=1)), .03 * b, tick])
        drift = np.nanmean(pre, axis=1)
        aq = np.nanquantile(np.abs(bars), [.25, .5, .9], axis=1)
        positive = np.where(np.abs(bars) > 0, np.abs(bars), np.nan)
        span = np.log10(np.nanmax(positive, axis=1) / np.nanmin(positive, axis=1))
    keep = ok & (session[ix] == session[ix[:, :1]])
    n = np.cumprod(keep[:, :24], axis=1).sum(axis=1).astype(int)
    nplus, nminus = (bars > 0).sum(axis=1), (bars < 0).sum(axis=1)
    support = (df.joint.to_numpy() & (ok[:, :32].sum(axis=1) >= 24) & (n >= 4) &
               (nplus + nminus >= 24) & (nplus >= 4) & (nminus >= 4) & np.isfinite(vol))
    safevol = np.where(support, vol, 1.)
    last = np.where(support, bars[:, 0], 0.)
    mag = np.abs(last) / safevol
    basecols = ["decision_ms", "year", "slot", "m0", "b", "at_bid", "at_ask", "cost", *BASE]
    out = df[basecols].copy()
    out["frame"] = frame
    out["native_ok"] = support
    extra = dict(s0=b, vol=vol, drift=drift, tick=tick, n_contig=n, n_valid=ok.sum(axis=1),
                 n_pos=nplus, n_neg=nminus, span=span, last_mag=mag, last_sign=np.sign(last),
                 zero_part=(ok.sum(axis=1) - nplus - nminus) / np.maximum(1, ok.sum(axis=1)),
                 up_part=nplus / np.maximum(nplus + nminus, 1), tick_vol=tick / safevol,
                 drift_rel=drift / safevol, vol_rel=vol / b)
    for i, val in enumerate(aq):
        extra[f"absq{i}"] = val / safevol
    for i, knot in enumerate((.25, .5, 1., 2.)):
        hinge = np.maximum(mag - knot, 0)
        extra[f"knot{i}"] = hinge
        extra[f"signedknot{i}"] = np.sign(last) * hinge
    extra.update(encoded(last, safevol))
    extra.update(gp_history(bars, safevol, n, frame))
    for tag, factor in zip(DIGITS, (1., np.sqrt(10))):
        digits = digit_array(bars, factor)
        assert np.array_equal(digits, digit_array(bars, 10 * factor))
        for side, mask in (("p", bars > 0), ("n", bars < 0)):
            for d in range(1, 10):
                extra[f"{tag}_{side}{d}"] = ((digits == d) & mask).sum(axis=1)
    for q, threshold in thresholds(ret, valid).items():
        tag = level_name(q)
        known = np.isfinite(threshold[:-1]) & valid
        events = np.abs(ret) > threshold[:-1]
        seen = np.cumprod(ok & known[ix], axis=1).astype(bool)
        hits = seen & events[ix]
        age = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
        extra[f"age{tag}"] = age
        extra[f"excite{tag}"] = hits @ np.exp(-np.arange(64) / 4)
        extra[f"threshold{tag}"] = np.where(loc >= 0, threshold[np.maximum(0, loc + 1)], np.nan)
    return pd.concat([out, pd.DataFrame(extra)], axis=1)


def input_stage(market):
    check_protocol()
    tape = Tape(market)
    frames = [build_history(tape, f) for f in FRAMES]
    assert np.array_equal(frames[0].decision_ms, frames[1].decision_ms)
    common = frames[0].native_ok & frames[1].native_ok
    for df in frames:
        df["common"] = common
    path = ROOT / f"INPUT_{market}.parquet"
    save_frame(path, pd.concat(frames, ignore_index=True))
    save(ROOT / f"INPUT_{market}.json", dict(file=path.name, sha256=digest(path), source=tape.receipt["archive_sha256"],
        last_decoded=tape.receipt["latest_decoded_normalized_minute"], code=digest(Path(__file__))))
    print(market, "input complete", int(common.sum()), flush=True)


def outcomes(market, period):
    check_protocol()
    if period == "FORWARD":
        verify_seal("FORECAST_SEAL.json")
    assert period in ("PRIOR", "FORWARD")
    tape = Tape(market)
    f = read_dataset("INPUT", market)
    f = f[f.year.lt(2018) if period == "PRIOR" else f.year.ge(2018)]
    pieces = []
    for frame in FRAMES:
        row = f[f.frame.eq(frame)].reset_index(drop=True)
        at = row.decision_ms.to_numpy()
        assert at.max() + (frame + 2) * MIN < pd.Timestamp("2018-01-01" if period == "PRIOR" else "2022-01-01", tz="UTC").timestamp() * 1000
        hist, kh = indices(tape, at - MIN)
        end, ke = indices(tape, at + (frame - 1) * MIN)
        gi, valid = indices(tape, at[:, None] + np.arange(frame) * MIN)
        close = ticks(tape, "close")
        term_ok = kh & ke
        y = np.where(term_ok, 1e4 * np.log(close[end] / close[hist]), np.nan)
        bar = np.where(valid.all(axis=1), 1e4 * np.log(close[end] / ticks(tape, "open")[gi[:, 0]]), np.nan)
        eb, ea, ein, _ = tape.opens(at + MIN)
        xb, xa, xout, _ = tape.opens(at + (frame + 1) * MIN)
        em, xm = (eb + ea) / 2, (xb + xa) / 2
        target = dict(decision_ms=at, frame=frame, year=row.year, endpoint=y,
                      direction=np.where(term_ok, 1 + np.sign(close[end] - close[hist]), -1),
                      event_magnitude=np.abs(bar), entry_seen=ein, exit_seen=xout,
                      entry_bid=eb, entry_ask=ea, exit_bid=xb, exit_ask=xa,
                      gross=1e4 * (xm / em - 1))
        for side, label in ((1, "long"), (-1, "short")):
            if market in FX:
                en, ex = (ea, xb) if side == 1 else (eb, xa)
                pay = 1e4 * (side * (ex - en) - .00005 * (en + ex)) / en
            else:
                point, fee = (5, 4.97) if market == "USA500" else (2, 2.72)
                pay = 1e4 * (side * (xm - em) * point - fee) / ((em + side * .375) * point)
            target[label] = pay
        pieces.append(pd.DataFrame(target))
    path = ROOT / f"{period}_{market}.parquet"
    save_frame(path, pd.concat(pieces, ignore_index=True))
    save(ROOT / f"{period}_{market}.json", dict(file=path.name, sha256=digest(path), code=digest(Path(__file__))))
    print(market, period, "outcomes", flush=True)


def read_dataset(stage, market):
    rec = load(ROOT / f"{stage}_{market}.json")
    assert digest(ROOT / rec["file"]) == rec["sha256"]
    return pd.read_parquet(ROOT / rec["file"])


def verify_seal(name):
    seal = load(ROOT / name)
    assert all(digest(ROOT / n) == h for n, h in seal["files"].items())


if __name__ == "__main__":
    stage, symbol = sys.argv[1:]
    if stage == "inputs":
        input_stage(symbol)
    else:
        outcomes(symbol, stage)
