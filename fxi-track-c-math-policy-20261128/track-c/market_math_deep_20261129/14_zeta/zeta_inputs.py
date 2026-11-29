"""Analytic curve controls, exact episode clocks and bounded outcome access."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import sys
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from math import factorial
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LANE = PARENT.parent
PERIOD = PARENT / "12_periods"
WAVE = LANE / "market_math_wave1_20261129"
ZETA_PRIOR = LANE / "zeta_sat_transfer"
STOCH = LANE / "stochastic_math"
sys.path.insert(0, str(PERIOD))
import period_data as old
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import special
from scipy.interpolate import CubicSpline

digest, read, save = old.digest, old.read, old.save
MARKETS, FRAMES = old.MARKETS, old.FRAMES
HORIZON = 60
STEP = 5
NSTEP = HORIZON // STEP
NCLASS = NSTEP + 1
NMAX = 4096.
NPLACEBO = 49
BASE = old.BASE
KEY = (*[x for x in old.KEY if x != "maturity"], "maturity", "year", "age0", "speed",
       "variance_rate", "phase", "ready", "variance_clock")
STRIDE = {5: 20, 15: 30, 1: 35}
GRID = np.linspace(0., np.log1p(NMAX), 4096)
CURVES = ("zeta", "origin_shift", "near_parameter", "harmonic") + tuple(
    f"placebo_{i:02d}" for i in range(NPLACEBO))


def tag(market, frame, clock):
    return f"{market}_{frame}_{clock}"


def tags(market):
    return [(frame, clock) for frame in FRAMES for clock in
            (("physical", "variance") if market in old.EXTRA_MARKETS and frame in (5, 15) else ("physical",))]


def seal(filename, paths, **kwargs):
    save(ROOT / filename, {"files": {p.name: digest(p) for p in paths},
                           "utc": datetime.now(timezone.utc).isoformat(), **kwargs})


def verify(filename):
    receipt = read(ROOT / filename)
    assert all(digest(ROOT / name) == checksum for name, checksum in receipt["files"].items()), filename
    return receipt


def parquet(filename, df):
    path = ROOT / filename
    if path.exists():
        raise FileExistsError(path)
    df.to_parquet(path, index=False, compression="zstd")


def hash_values(x):
    return sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def sources(initial=False):
    required = [
        PARENT / "FINAL_BATCH_INPUTS.md", PARENT / "SOURCE_MAP.md", PERIOD / "DELIVERY.json",
        PERIOD / "period_data.py", PERIOD / "period_models.py", PERIOD / "FEATURE_LOCK.json",
        PARENT / "13_primes" / "PROTOCOL.md", WAVE / "DELIVERY.json", WAVE / "secondary.py",
        WAVE / "SURROGATES_forward.csv", WAVE / "REVIEWED_20.csv", STOCH / "DELIVERY.json",
        STOCH / "REPORT.md", STOCH / "EVENT_SCORES.csv", STOCH / "EULER_RESULTS.json",
        ZETA_PRIOR / "DELIVERY.json", ZETA_PRIOR / "REPORT.md",
        *(PERIOD / f"FEATURES_{market}.parquet" for market in MARKETS),
        *(PERIOD / f"SOURCE_{market}.json" for market in MARKETS),
    ]
    actual = {str(path): digest(path) for path in required}
    parent = read(PERIOD / "DELIVERY.json")["files"]
    assert all(actual[str(x)] == parent[x.name] for x in required if x.parent == PERIOD and x.name != "DELIVERY.json")
    if initial:
        save(ROOT / "SOURCE_PINS.json", actual)
    else:
        assert read(ROOT / "SOURCE_PINS.json") == actual


def exact_zeta(x, offset=12., slope=4.):
    return special.zeta(.5 + 1j*(offset + slope*x))


def euler_maclaurin(x, n=96, steps=8):
    z = .5 + 1j*(12. + 4.*x)
    powers = np.arange(1., n)
    sums = np.exp(-z[:, None] * np.log(powers)[None, :]).sum(axis=1)
    ln = np.log(n)
    full = sums + np.exp((1. - z)*ln)/(z - 1.) + .5*np.exp(-z*ln)
    bern = special.bernoulli(2*steps)
    for k in range(1, steps+1):
        rise = np.prod(z[:, None] + np.arange(2*k-1)[None, :], axis=1)
        full += bern[2*k]/factorial(2*k) * rise * np.exp((1-z-2*k)*ln)
    return full


def components(z):
    return np.column_stack((z.real, z.imag))


def make_library():
    z = exact_zeta(GRID)
    y = components(z)
    ft = np.fft.rfft(y, axis=0)
    dominant = 1 + int(np.argmax((abs(ft[1:])**2).sum(1)))
    harmonic = 2.*np.pi * dominant * np.arange(len(GRID)) / len(GRID)
    curves = {
        "zeta": y,
        "origin_shift": components(exact_zeta(np.log1p(np.expm1(GRID) + 1.))),
        "near_parameter": components(exact_zeta(GRID, 12.4, 3.8)),
        "harmonic": np.column_stack((np.sin(harmonic), np.cos(harmonic))),
    }
    rng = np.random.default_rng(29112914)
    auto = np.abs(ft)**2
    cross = ft[:, 0]*ft[:, 1].conj()
    max_auto, max_cross = 0., 0.
    for name in CURVES[4:]:
        arg = rng.uniform(-np.pi, np.pi, len(ft))
        arg[[0, -1]] = 0.
        new = np.fft.irfft(ft*np.exp(1j*arg)[:, None], axis=0, n=len(GRID))
        rewritten = np.fft.rfft(new, axis=0)
        max_auto = max(max_auto, float(np.max(np.abs(np.abs(rewritten)**2-auto)) / np.max(auto)))
        max_cross = max(max_cross, float(np.max(np.abs(rewritten[:, 0]*rewritten[:, 1].conj()-cross)) / np.max(np.abs(cross))))
        curves[name] = new
    xx = np.linspace(0., GRID[-1], 617) + .00037
    xx = xx[xx <= GRID[-1]]
    zz = exact_zeta(xx)
    audit = {
        "scipy_complex_vs_euler_maclaurin_max_abs": float(np.max(np.abs(zz-euler_maclaurin(xx)))),
        "euler_maclaurin_two_truncations_max_abs": float(np.max(np.abs(euler_maclaurin(xx)-euler_maclaurin(xx, 192, 11)))),
        "critical_line_cubic_interpolation_max_abs": float(np.max(np.abs(components(zz)-CubicSpline(GRID, y)(xx)))),
        "auto_spectrum_relative_max_abs": max_auto, "cross_spectrum_relative_max_abs": max_cross,
        "max_ordinate": float(12.+4.*GRID[-1]), "surrogates": NPLACEBO,
        "dominant_ordinary_harmonic": dominant, "grid_size": len(GRID), "grid_axis": "log1p(age)",
    }
    assert audit["scipy_complex_vs_euler_maclaurin_max_abs"] < 1e-9
    assert audit["euler_maclaurin_two_truncations_max_abs"] < 1e-9
    assert audit["critical_line_cubic_interpolation_max_abs"] < 2e-8
    assert max(max_auto, max_cross) < 1e-12
    with (ROOT / "CURVES.npz").open("xb") as f:
        np.savez_compressed(f, **curves)
    save(ROOT / "ANALYTIC_VERIFICATION.json", audit)


def library():
    with np.load(ROOT / "CURVES.npz", allow_pickle=False) as bank:
        return {key: CubicSpline(GRID, bank[key]) for key in CURVES}


def regularized_age(age):
    return np.log1p(np.clip(age, 0., NMAX))


def sample(rows, cap=8):
    days = rows.day.to_numpy()
    edges = np.r_[0, np.flatnonzero(days[1:] != days[:-1])+1, len(rows)]
    indices = np.concatenate([
        np.arange(a, b) if b-a <= cap else np.rint(np.linspace(a, b-1, cap)).astype(int)
        for a, b in zip(edges[:-1], edges[1:])
    ])
    return rows.iloc[indices].reset_index(drop=True)


def masks_to_categories(bitmask):
    return (np.asarray(bitmask)[:, None] & (1 << np.arange(NCLASS))[None, :]) != 0


def labels(tape, rows, stage):
    if stage == "out":
        assert (ROOT / "FORECAST_LOCK.json").is_file()
        assert rows.year.ge(2018).all()
    else:
        assert rows.maturity.lt(old.old.FIT_CUT if stage == "fit" else old.old.CAL_CUT).all()
    assert (rows.maturity == rows.decision + HORIZON).all()
    assert (rows.maturity <= rows.close_minute).all() and rows.maturity.lt(old.old.END).all()
    minutes = np.arange(HORIZON)
    f = old.marks(tape, rows.decision.to_numpy()[:, None] + minutes[None, :])
    known = np.isfinite(f)
    anchor = rows.anchor.to_numpy()
    barrier = rows.barrier_bps.to_numpy()
    move = 10000. * np.log(f / anchor[:, None])
    full = known.all(1)
    crossed = np.abs(move) >= barrier[:, None]
    seen = crossed.any(1)
    first = np.where(seen, crossed.argmax(1), HORIZON)
    relevant_missing = (~known) & (minutes[None, :] < first[:, None])
    possibilities = (1 << (first//STEP)) | np.bitwise_or.reduce(
        np.where(relevant_missing, (1 << (minutes//STEP))[None, :], 0), axis=1)
    possible = np.where(np.isfinite(anchor) & np.isfinite(barrier), possibilities, 0).astype("uint16")
    np.testing.assert_array_equal(possible[full & (possible > 0)], 1 << (first[full & (possible > 0)]//STEP))
    sequence = np.diff(np.column_stack((np.zeros(len(move)), move)), axis=1)
    future_var = (sequence**2).sum(1)
    past_var = 60. * rows.variance_rate.to_numpy(dtype=float)
    regime = np.where(full & (possible > 0), future_var > 1.25*np.maximum(past_var, 1e-12), -1).astype("int8")
    return pd.DataFrame({"possible_mask": possible, "future_complete": full, "mark": regime,
                         "first_witness_minute": np.where(seen, first+1, -1),
                         "future_marks_known": known.sum(1)})


def design(raw, market, frame, clock):
    rows = raw.loc[raw.frame.eq(frame) & raw.elapsed.mod(STRIDE[frame]).eq(0)].copy()
    rows["maturity"] = rows.decision + HORIZON
    rows = rows.loc[rows.maturity.le(rows.close_minute) & rows.maturity.lt(old.old.END)].reset_index(drop=True)
    rows["phase_id"] = np.select(
        [rows.year.le(2016) & rows.maturity.lt(old.old.FIT_CUT),
         rows.year.eq(2017) & rows.maturity.lt(old.old.CAL_CUT), rows.year.ge(2018)],
        ["fit", "cal", "out"], default="purge",
    )
    early_clock = rows.loc[rows.phase_id.eq("fit") & rows.variance_rate.gt(0.) & rows.break_clock.ge(0)]
    variance_scale = float(np.median(sample(early_clock).variance_rate))
    if clock == "physical":
        rows["age0"], rows["speed"] = rows.event_elapsed.to_numpy(dtype=float)/STEP, 1.
    else:
        rows["age0"] = rows.event_variance_raw.to_numpy(dtype=float)/(STEP*variance_scale)
        rows["speed"] = rows.variance_rate.to_numpy(dtype=float)/variance_scale
    rows["variance_clock"] = clock
    rows["ready"] = rows.barrier_bps.notna() & rows.age0.notna() & rows.break_clock.ge(0)
    assert (rows.loc[rows.ready, "break_clock"] <= rows.loc[rows.ready, "decision"]).all()
    assert rows.decision.is_unique and rows.decision.is_monotonic_increasing
    rows["possible_mask"], rows["mark"], rows["future_complete"] = 0, -1, False
    return rows, variance_scale


def make_market(market):
    use = sorted(set(KEY) | set(BASE) | {"event_elapsed", "event_variance_raw"})
    use = [key for key in use if key not in ("variance_clock", "age0", "speed", "ready")]
    raw = pq.read_table(PERIOD / f"FEATURES_{market}.parquet", columns=use, use_threads=False).to_pandas()
    tape = old.old.Tape(market)
    expected = read(PERIOD / f"SOURCE_{market}.json")["tape"]
    assert expected == tape.receipt
    outputs, traces = [], []
    for frame, clock in tags(market):
        rows, rate = design(raw, market, frame, clock)
        for phase in ("fit", "cal"):
            want = rows.phase_id.eq(phase) & rows.ready
            actual = labels(tape, rows.loc[want], phase)
            for col in ("possible_mask", "mark", "future_complete"):
                rows.loc[want, col] = actual[col].to_numpy()
        example = rows.loc[rows.phase_id.eq("out") & rows.ready & rows.known_project].iloc[0]
        t, op = int(example.decision), int(example.open_minute)
        prefix = old.causal(tape, op, t, np.array([t], dtype=int), frame, int(example.day), int(example.year), -1).iloc[0]
        assert prefix.break_clock == example.break_clock and prefix.anchor == example.anchor
        np.testing.assert_allclose(prefix.barrier_bps, example.barrier_bps, rtol=1e-10, atol=1e-10)
        variance = prefix.event_variance_raw/(STEP*rate) if clock == "variance" else prefix.event_elapsed/STEP
        np.testing.assert_allclose(variance, example.age0, rtol=1e-6, atol=1e-9)
        trace = {"market": market, "frame": frame, "clock": clock, "decision": t,
                 "latest_minute": t - 1, "confirmed_break": int(prefix.break_clock),
                 "barrier_bps": float(prefix.barrier_bps), "age_at_issue": float(example.age0),
                 "variance_normalizer": rate, "proof_from_truncated_source": True}
        path = f"EPISODES_{tag(market, frame, clock)}.parquet"
        parquet(path, rows)
        outputs.append(ROOT / path)
        traces.append(trace)
        print("Prepared", tag(market, frame, clock), len(rows), int(rows.ready.sum()), flush=True)
    save(ROOT / f"SOURCE_{market}.json", {"tape": tape.receipt, "prefix_traces": traces})
    return outputs + [ROOT / f"SOURCE_{market}.json"]


def register():
    sources(initial=True)
    make_library()
    seal("DESIGN_SEAL.json", [ROOT / k for k in ("PROTOCOL.md", "zeta_inputs.py", "SOURCE_PINS.json",
                                                 "ANALYTIC_VERIFICATION.json", "CURVES.npz")], forward_labels=0)


def prepare():
    verify("DESIGN_SEAL.json")
    sources()
    artifacts = [path for market in MARKETS for path in make_market(market)]
    seal("FEATURE_LOCK.json", artifacts, forward_labels=0)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "prepare"))
    {"register": register, "prepare": prepare}[p.parse_args().stage]()
