"""Independent mechanics for the USTech recalibration and time-exit audit."""

from datetime import date, datetime, timezone
from hashlib import file_digest
import json
from math import ceil, isclose, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PACKET = HERE.parent
LANE = PACKET.parent
PARENT = LANE / "ustech_5m_discrete_taylor_nomination_20261129"
ADVICE = LANE / "taylor_opus_gptpro_review_20261129"
BASE = LANE / "ustech_5m_reward_risk_search_20261129/audit"
FIRST = date(2018, 1, 1)
LAST = date(2021, 12, 20)
DATE0 = date(1970, 1, 1)
EPS = 1e-12
PARENT_BINDINGS = {
    PARENT / "DELIVERY.json": "1523e43b8e0dbbf880d7c2f0d7a294372dede313113ccc25b45eabde510eabff",
    ADVICE / "DELIVERY.json": "aa5224d90a7f0a670483e7487d987ec85ca628c696068502ee6cb5f1f37e4097",
    ADVICE / "NEXT_TEST.md": "c53fb632ff2cc9d0b2246dfdb32b6469a942548c02e7cbe7fe3cbfbc58182475",
}
ALLOWED = (PACKET, PARENT, ADVICE, BASE.parent)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def assert_sha(path, expected):
    if sha(path) != expected:
        raise AssertionError(f"Hash mismatch at {path}")


def read(path):
    return json.loads(path.read_bytes())


def bind_sources():
    for path, expected in PARENT_BINDINGS.items():
        assert_sha(path, expected)
    lock = read(PACKET / "DESIGN_LOCK.json")
    assert_sha(PACKET / "PROTOCOL.md", lock["files"]["PROTOCOL.md"])
    assert {(Path(p).resolve(), v) for p, v in lock["inputs"].items()} == set(PARENT_BINDINGS.items())
    assert lock["first_score_year"] == 2019 and lock["last_permitted_date"] == LAST.isoformat()
    return lock


def verify_lock(path, extra_roots=()):
    """Check local and explicitly scoped upstream receipt members."""
    p = Path(path)
    obj = read(p)
    roots = (*ALLOWED, *extra_roots)
    for k, h in obj["files"].items():
        choices = {(r / k).resolve() for r in (p.parent, PACKET, *extra_roots)}
        choices = {f for f in choices if any(f.is_relative_to(r) for r in roots) and f.is_file()}
        matching = {f for f in choices if sha(f) == h}
        if len(matching) != 1:
            raise AssertionError((str(path), "ambiguous receipt member", k))
    return obj


def write(name, record):
    path = HERE / name
    if path.parent != HERE:
        raise ValueError("write only within audit")
    if path.exists():
        actual = read(path)
        if {k: v for k, v in record.items() if k != "utc"} != {k: v for k, v in actual.items() if k != "utc"}:
            raise AssertionError(f"Existing audit evidence differs at {name}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def day_number(d):
    return (d - DATE0).days


def dates_from_ids(ids):
    return pd.to_datetime(np.asarray(ids, dtype=np.int64), unit="D", origin="unix")


def timestamp_hash(t):
    mask = (1 << 64) - 1
    a = (int(t) + 291129 + 0x9e3779b97f4a7c15) & mask
    b = ((a ^ (a >> 30)) * 0xbf58476d1ce4e5b9) & mask
    c = ((b ^ (b >> 27)) * 0x94d049bb133111eb) & mask
    return c ^ (c >> 31)


def logit(p):
    a = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    return np.log(a / (1-a))


def logistic(x):
    return np.exp(-np.logaddexp(0, -np.asarray(x, dtype=float)))


def fit_delta(p, y, ids):
    weights = np.asarray(1/pd.Series(ids).groupby(ids).transform("size"), dtype=float)
    logits = logit(p)
    if len(np.unique(y)) != 2:
        raise ValueError("calibration requires two classes")
    observed = float(np.average(y, weights=weights))

    def residual(delta):
        return float(np.average(logistic(logits + delta), weights=weights) - observed)

    low, high = -64., 64.
    if not residual(low) < 0 < residual(high):
        raise ValueError("calibration score did not bracket zero")
    # Additional iterations check the independently solved root to machine precision.
    for _ in range(62):
        mid = .5*(low+high)
        if residual(mid) > 0:
            high = mid
        else:
            low = mid
    delta = .5*(low+high)
    return delta, observed, residual(delta)


def losses(probability, target, metric):
    p = np.asarray(probability, dtype=float)
    if metric == "brier":
        return np.square(p-target)
    if metric == "log_loss":
        bounded = np.clip(p, EPS, 1-EPS)
        return np.where(target == 0, -np.log1p(-bounded), -np.log(bounded))
    raise ValueError("unknown loss")


def paired_gain(comparator, candidate, lo, hi, metric="brier"):
    a = losses(comparator, lo, metric) - losses(candidate, lo, metric)
    b = losses(comparator, hi, metric) - losses(candidate, hi, metric)
    return {"resolved": np.where(lo == hi, a, np.nan), "adverse": np.minimum(a, b), "favorable": np.maximum(a, b)}


def intervals(series):
    anchor = day_number(FIRST)
    count = (day_number(LAST)-anchor)//28 + 1
    stats, pivots = {}, {}
    for name, x in series.items():
        sample = x.dropna().sort_index()
        dates = sample.index.to_numpy(np.int64)
        values = sample.to_numpy(float)
        block = (dates-anchor)//28
        if len(dates) and (block.min() < 0 or block.max() >= count):
            raise ValueError("score date outside registered block calendar")
        mean = float(np.mean(values)) if len(values) else np.nan
        occupied = len(set(block))
        by_year = sample.groupby(dates_from_ids(dates).year).mean().to_dict()
        info = {"mean": mean, "sessions": len(sample), "blocks": occupied,
                **{f"y{year}": float(by_year.get(year, np.nan)) for year in (2019, 2020, 2021)}}
        centered = np.array([sum(values[block == j]-mean) for j in range(count)])
        influence = centered * (sqrt(occupied/(occupied-1))/len(values)) if occupied >= 2 else np.zeros(count)
        se = sqrt(float(influence @ influence))
        info["se"] = se
        pivots[name] = influence/se if se > 1e-15 else np.zeros(count)
        stats[name] = info
    draws = np.random.default_rng(291129).choice([-1., 1.], size=(8192, count))
    maxima = np.max(np.column_stack([np.abs(draws @ scores) for scores in pivots.values()]), axis=1)
    cutoff = float(np.sort(maxima)[ceil(.95*(len(maxima)-1))])
    for info in stats.values():
        halfwidth = cutoff*info["se"]
        available = info["blocks"] >= 2
        info.update(critical=cutoff, low=info["mean"]-halfwidth if available else np.nan,
                    high=info["mean"]+halfwidth if available else np.nan)
    return stats


def exact_mid(pair):
    return sum(round(side*1000) for side in pair)/2000


def execute(entry, terminal, side, midpoint=False):
    """Entry and terminal are valid (bid, ask) tuples from exact opening slots."""
    if entry is None or terminal is None or side == 0:
        return None
    if side not in (-1, 1):
        raise ValueError("require signed side")
    mid_entry = exact_mid(entry)
    mid_exit = exact_mid(terminal)
    enter = mid_entry + side*.375 if midpoint else entry[side == 1]
    exit = mid_exit - side*.375 if midpoint else terminal[side == -1]
    movement = side*(exit-enter)
    normal = movement - .61
    return {"entry": enter, "exit": exit, "mid_entry": mid_entry, "mid_exit": mid_exit,
            "gross_bps": 10000*side*(mid_exit-mid_entry)/enter, "sided_bps": 10000*movement/enter,
            "net_bps": 10000*normal/enter, "stress_bps": 10000*(normal-.25)/(enter+side*.125)}


def fixtures():
    delta, target, balance = fit_delta([.4, .4, .4, .4], [1, 1, 0, 0], [1, 2, 2, 2])
    assert isclose(target, 2/3, abs_tol=1e-14) and abs(balance) < 1e-14
    assert isclose(float(logistic(logit(.4)+delta)), target, abs_tol=1e-14)
    pair = paired_gain(np.array([.5, .5, .5]), np.array([.8, .8, .8]), np.array([0, 1, 0]), np.array([0, 1, 1]))
    np.testing.assert_allclose(pair["adverse"], [-.39, .21, -.39], atol=2e-15)
    np.testing.assert_allclose(pair["favorable"], [-.39, .21, .21], atol=2e-15)
    long = execute((99., 101.), (103., 105.), 1)
    short = execute((99., 101.), (103., 105.), -1)
    assert long["entry"] == 101. and long["exit"] == 103.
    assert short["entry"] == 99. and short["exit"] == 105.
    assert isclose(long["net_bps"], 1.39/101.*10000, abs_tol=1e-11)
    assert isclose(short["stress_bps"], -6.86/98.875*10000, abs_tol=1e-11)
    assert isclose(execute((99., 101.), (103., 105.), 1, True)["net_bps"], 2.64/100.375*10000, abs_tol=1e-11)
    assert exact_mid((6400., 6400.005)) == 6400.0025
    assert execute((99., 101.), None, 1) is None
    assert len({timestamp_hash(t) for t in range(128)}) == 128
    s = pd.Series([-.1,.3,.9], index=[day_number(date(2019,2,1)), day_number(date(2020,2,1)), day_number(date(2021,2,1))])
    v = intervals({"moving": s, "flat": 0*s})
    assert v["moving"]["blocks"] == 3 and v["moving"]["low"] < v["moving"]["mean"] < v["moving"]["high"]
    assert v["flat"]["low"] == v["flat"]["high"] == 0
    return ["equal-date intercept", "paired binary ambiguity", "observed-side long and short",
            "same-side stress denominator", "inherited midpoint arithmetic", "missing exact endpoint",
            "unique unsigned ties", "shared block family"]


if __name__ == "__main__":
    bind_sources()
    print(json.dumps({"fixtures": fixtures(), "real_evaluation_bodies_read": 0}))
