"""Independently reconstruct the registered clocks, features, targets, fits and selected cash flows."""

from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, zeta


LANE = Path(__file__).resolve().parent
FINAL = LANE / "quote_precision"
REPO = Path("H:/FX-Index-Research")
UTC = timezone.utc
M = 60_000


def read(name):
    return json.loads((FINAL / name).read_bytes())


def csv(name):
    return pd.read_csv(FINAL / name, float_precision="round_trip")


def record(name, item):
    data = (json.dumps(item, indent=2, allow_nan=False) + "\n").encode()
    path = LANE / name
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)


def source_and_roster():
    path = REPO / "data/derived/shopster/shopster-paired-m1-development-20261122/bars-EURUSD.parquet"
    source = pq.ParquetFile(path)
    time_col = source.schema.names.index("minute_ms")
    stop = pd.Timestamp("2022-01-01", tz="UTC").timestamp() * 1000
    groups = [i for i in range(source.num_row_groups)
              if source.metadata.row_group(i).column(time_col).statistics.max < stop]
    assert groups == list(range(337))
    raw = source.read_row_groups(groups).to_pandas()
    assert raw.minute_ms.max() < stop
    raw = raw.set_index("minute_ms", verify_integrity=True)
    days, times, hours = [], [], []
    d = date(2013, 1, 1)
    while d <= date(2021, 12, 22):
        if d.weekday() < 5:
            for hour in (9, 10, 11, 12):
                t = datetime.combine(d, time(hour), ZoneInfo("Europe/London")).astimezone(UTC)
                assert t.astimezone(ZoneInfo("America/New_York")).weekday() < 5
                days.append(d.year)
                hours.append(hour)
                times.append(int(t.timestamp()) * 1000)
        d += timedelta(days=1)
    return raw, np.array(days), np.array(times), np.array(hours)


def rebuild(raw, times, hours):
    clock = raw.index
    a = {c: raw[c].to_numpy() for c in raw}
    integrity = (~a["same_ms_price_conflict"]) & (a["bid_open"] <= a["ask_open"]) & (a["bid_close"] <= a["ask_close"])
    integrity &= (a["open_ms"] >= clock.to_numpy()) & (a["open_ms"] < clock.to_numpy() + M)
    for s in ("bid", "ask"):
        o, h, l, c = (a[s + "_" + k] for k in ("open", "high", "low", "close"))
        integrity &= (l > 0) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c)) & np.isfinite(h)
    idx = clock.get_indexer((times[:, None] - M * np.arange(65, 0, -1)).ravel()).reshape(-1, 65)
    missing = (idx < 0).any(axis=1)
    idx = np.maximum(idx, 0)
    low = a["bid_low"][idx[:, :60]].reshape(-1, 12, 5).min(axis=2)
    high = a["bid_high"][idx[:, :60]].reshape(-1, 12, 5).max(axis=2)
    lo = low.min(axis=1)
    hi = high.max(axis=1)
    lpos = np.where(low == lo[:, None], np.arange(12), -1).max(axis=1)
    hpos = np.where(high == hi[:, None], np.arange(12), -1).max(axis=1)
    support = np.select([missing, ~integrity[idx].all(axis=1), (hpos == lpos) | (hi <= lo)],
                        ["missing_minute", "conflict_or_invalid_quote", "ambiguous_swing"], default="supported")
    prices = a["bid_close"][idx[:, 4::5]]
    c = prices[:, -1]
    ask = a["ask_close"][idx[:, -1]]
    up = hpos > lpos
    A, B = np.where(up, lo, hi), np.where(up, hi, lo)
    scale = np.where(B != A, B - A, 1)
    f = pd.DataFrame({f"return_{lag}": 1e4 * np.log(c / prices[:, -1-lag]) for lag in (1, 3, 12)}, index=times)
    f["rv_12"] = np.linalg.norm(1e4 * np.log(prices[:, 1:] / prices[:, :-1]), axis=1)
    f["spread"] = 2e4 * (ask - c) / (ask + c)
    for hour in (10, 11, 12):
        f[f"hour_{hour}"] = (hours == hour).astype(float)
    f["swing_sign"] = np.where(up, 1, -1)
    f["range_bps"] = (hi - lo) * 1e4 / c
    f["age_bars"] = 12 - np.maximum(lpos, hpos)
    f["retracement"] = (B - c) / scale
    f["retracement_change"] = (prices[:, -2] - c) / scale
    phi = (1+np.sqrt(5))/2
    for i, level in enumerate([-1/phi, 1/(phi*phi), 1/phi, phi]):
        f[f"fib_{i}"] = (f.retracement - level).abs()
        f[f"ordinary_{i}"] = (f.retracement - (level + .0625)).abs()
    entry, terminal = [clock.get_indexer(times + m * M) for m in (1, 31)]
    seen_e, seen_x = (entry >= 0) & integrity[entry], (terminal >= 0) & integrity[terminal]
    supported_outcome = seen_e & seen_x
    be, ae = a["bid_open"][entry], a["ask_open"][entry]
    bx, ax = a["bid_open"][terminal], a["ask_open"][terminal]
    qticks = lambda p: np.rint(100_000 * p).astype(np.int64)
    denominator = qticks(be) + qticks(ae)
    delta = qticks(bx) + qticks(ax) - denominator
    y = pd.DataFrame({"move": 1e4 * delta / denominator, "up": (delta > 0).astype(float),
                      "long_net": 1e4 * (bx/ae - 1 - .00005 * (1 + bx/ae)),
                      "short_net": 1e4 * (1 - ax/be - .00005 * (1 + ax/be))}, index=times)
    y.loc[~supported_outcome, :] = np.nan
    return f, support, y, seen_e, integrity


def verify_models(f, y, states, years, times):
    fits = read("FITS.json")
    errors = {"predictions": 0., "ridge_gradient": 0., "logistic_gradient": 0.}
    orders, counter = {}, 0
    changed_orders = 0
    for year in range(2018, 2022):
        saved = csv(f"FORECASTS_{year}.csv")
        original = pd.read_csv(LANE / f"FORECASTS_{year}.csv", float_precision="round_trip")
        assert (saved[["decision_ms", "arm"]] == original[["decision_ms", "arm"]]).all().all()
        changed_orders += int((saved.side != original.side).sum())
        np.testing.assert_allclose(saved[["long_hat", "short_hat"]], original[["long_hat", "short_hat"]],
                                   rtol=0, atol=1e-11, equal_nan=True)
        pre = (years < year) & (states == "supported") & y.up.notna().to_numpy()
        future = years == year
        ok = (states == "supported") & future
        model = fits[str(year)]
        assert model["training_rows"] == sum(pre)
        max_maturity = pd.to_datetime(max(times[pre]) + 32*M, unit="ms", utc=True)
        assert max_maturity == pd.Timestamp(model["latest_training_label_maturity"])
        assert max_maturity < pd.Timestamp(f"{year}-01-01", tz="UTC")
        for arm, m in model["arms"].items():
            info = saved[saved.arm == arm].set_index("decision_ms")
            assert list(info.index) == times[future].tolist()
            assert np.array_equal(info.state.to_numpy(), states[future])
            sub = f[m["columns"]].to_numpy()
            mean, std = sub[pre].mean(axis=0), sub[pre].std(axis=0)
            std[std == 0] = 1
            np.testing.assert_allclose(mean, m["mean"], rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(std, m["sd"], rtol=1e-9, atol=1e-9)
            x = (sub - mean) / std
            w, v = np.array(m["ridge_weights"]), np.array(m["logit_weights"])
            ridge = x @ w.T + m["ridge_intercepts"]
            prob = expit(x @ v + m["logit_intercept"])
            residual = ridge[pre] - y.loc[pre, ["move", "long_net", "short_net"]].to_numpy()
            g = x[pre].T @ residual / len(residual) + .02 * w.T
            err = prob[pre] - y.up[pre].to_numpy()
            glm = x[pre].T @ err / len(err) + .02 * v
            errors["ridge_gradient"] = max(errors["ridge_gradient"], abs(g).max(), abs(residual.mean(axis=0)).max())
            errors["logistic_gradient"] = max(errors["logistic_gradient"], abs(glm).max(), abs(err.mean()))
            p = np.column_stack([prob[ok], ridge[ok]])
            stored = info.loc[times[ok], ["p_up", "move_hat", "long_hat", "short_hat"]].to_numpy()
            errors["predictions"] = max(errors["predictions"], abs(p - stored).max())
            side = pd.Series(0, index=times[future])
            side.loc[times[ok]] = np.select([(p[:, 2] > np.maximum(0, p[:, 3])),
                                             (p[:, 3] > np.maximum(0, p[:, 2]))], [1, -1], default=0)
            assert np.array_equal(side.to_numpy(), info.side.to_numpy())
            assert info.loc[info.state.ne("supported"), ["p_up","long_hat","short_hat","move_hat"]].isna().all().all()
            orders.setdefault(arm, []).append(side)
            counter += len(info)
    assert errors["predictions"] < 1e-8 and errors["ridge_gradient"] < 1e-8 and errors["logistic_gradient"] < 1e-6
    assert changed_orders == 0
    return {k: pd.concat(v) for k, v in orders.items()}, {k: float(v) for k, v in errors.items()}, counter


def verify_economics(orders, y, seen_e, times):
    score = csv("SCORECARD.csv")
    fwd = csv("FORWARD_LABELS.csv").set_index("decision_ms")
    np.testing.assert_allclose(y.loc[fwd.index, ["long_net","short_net","move","up"]],
                               fwd[["long_net","short_net","move","up"]], rtol=0, atol=3e-11, equal_nan=True)
    assert np.array_equal(pd.Series(seen_e, index=times).loc[fwd.index], fwd.entry_witness)
    pay = {}
    for arm, order in orders.items():
        ref = y.loc[order.index]
        v = pd.Series(np.select([order == 1, order == -1], [ref.long_net, ref.short_net], default=0.), index=order.index)
        pay[arm] = v
        for row in score[score.arm == arm].itertuples():
            sub = np.ones(len(v), dtype=bool) if row.period == "all" else pd.to_datetime(v.index, unit="ms").year == int(row.period)
            s = v[sub]
            assert len(s) == row.scheduled and (order[sub] != 0).sum() == row.priced_trades + row.unresolved_orders
            np.testing.assert_allclose(s.sum() / len(s), row.net_bps_per_opportunity, rtol=0, atol=2e-12)
    vector = pd.DataFrame({"fibonacci_absolute": pay["fibonacci"],
                           **{"fibonacci_minus_" + arm: pay["fibonacci"]-pay[arm] for arm in ("price","swing","ordinary")}})
    assert vector.notna().all().all()
    calendar = pd.to_datetime(vector.index, unit="ms", utc=True).isocalendar()
    weekly = vector.assign(n=1).groupby([calendar.year.to_numpy(), calendar.week.to_numpy()]).sum().to_numpy()
    rng = np.random.default_rng(20261128)
    resampled = []
    for _ in range(2000):
        pooled = weekly[rng.choice(len(weekly), size=len(weekly), replace=True)].sum(axis=0)
        resampled.append(pooled[:-1]/pooled[-1])
    ex = vector.mean().to_numpy()
    resampled = np.stack(resampled)
    maximum = np.quantile(np.max(abs(resampled-ex), axis=1), .95)
    for j, name in enumerate(vector):
        r = read("RESULT.json")["intervals"][name]
        assert r["unresolved"] == 0
        np.testing.assert_allclose([ex[j]-maximum, ex[j]+maximum], r["simultaneous_95"], rtol=0, atol=3e-12)
        np.testing.assert_allclose(np.quantile(resampled[:, j], [.025,.975]), r["pointwise_95"], rtol=0, atol=3e-12)
    return len(weekly)


def first_raw_tick(path, slot):
    target = pd.Timestamp(slot).strftime("%Y.%m.%d %H:%M:%S.000").encode()
    with path.open("rb") as fp:
        fp.readline()
        left, right = fp.tell(), path.stat().st_size
        while right - left > 256_000:
            mid = (left + right)//2
            fp.seek(mid - 1)
            fp.readline()
            row = fp.readline()
            if not row or row[:23] >= target:
                right = mid
            else:
                left = fp.tell()
        fp.seek(left)
        while True:
            pos = fp.tell()
            row = fp.readline()
            if not row:
                raise ValueError("Missing historical tick")
            if row[:23] >= target:
                break
    stamp, ask, bid, *_ = row.decode().strip().split(",")
    return {"actual": datetime.strptime(stamp,"%Y.%m.%d %H:%M:%S.%f").replace(tzinfo=UTC).isoformat(timespec="milliseconds"),
            "ask": float(ask), "bid": float(bid), "file": path.name, "byte_offset": pos,
            "line_sha256": sha256(row).hexdigest()}


def verify_traces():
    examples = [read("TRACER.json"), read("FORWARD_CALL.json")["first_witnessed_order"]["path"]]
    rows = []
    for ex in examples:
        archive = ("EURUSD_Ticks_2013.01.01_2013.12.31.csv" if ex["decision"].startswith("2013")
                   else "EURUSD_Ticks_2014.01.01_2019.12.31.csv")
        for key in ("entry", "early_exit_quote", "terminal_quote"):
            quoted = ex[key]
            tick = first_raw_tick(REPO / "data/raw/jforex-ticks" / archive, quoted["slot"])
            assert all(tick[k] == quoted[k] for k in ("actual", "bid", "ask"))
            rows.append(tick)
        for side, s in (("long", 1), ("short", -1)):
            entry = ex["entry"]["ask" if s == 1 else "bid"]
            liq = "bid" if s == 1 else "ask"
            early, late = ex["early_exit_quote"][liq], ex["terminal_quote"][liq]
            expected = 1e4 * (s - .00005) * (late - early) / entry
            assert abs(expected - ex["held_sides"][side]["hold_minus_exit_net_bps"]) < 1e-11
    return rows


def candidate_features(raw, f, years, states, valid_minutes):
    earlier = (years < 2018) & (states == "supported")
    threshold = float(f.rv_12[earlier].median())
    for t in f.index[(years == 2018) & (states == "supported")]:
        idx = raw.index.get_indexer(t - np.arange(325, 0, -1) * M)
        if (idx < 0).any() or not valid_minutes[idx].all():
            continue
        closes = raw.bid_close.to_numpy()[idx[4::5]]
        returns = np.diff(np.log(closes)) * 1e4
        taper = np.hanning(64)
        amplitude = (returns - returns.mean()) * taper
        def powers(freq):
            return (abs(np.exp(-2j*np.pi*np.outer(freq,np.arange(64))/64) @ amplitude)**2 / taper.sum()**2).tolist()
        gamma = np.array([14.134725141735,21.022039638772,25.010857580146])
        freq = gamma / (2*np.pi)
        residual = abs(zeta(.5 + 1j*gamma))
        assert residual.max() < 1e-10
        row = f.loc[t]
        item = {"status":"Track C constructed features only", "first_2018_supported_325_minute_prefix":pd.Timestamp(t,unit="ms",tz="UTC").isoformat(),
                "prime_return_bps":{str(k):float(1e4*np.log(closes[-1]/closes[-1-k])) for k in (5,7,11,13)},
                "composite_return_bps":{str(k):float(1e4*np.log(closes[-1]/closes[-1-k])) for k in (6,8,12,14)},
                "zeta_ordinate_numerical_residuals":residual.tolist(), "frequencies_cycles_per_64_bars":freq.tolist(),
                "zeta_power_bps_squared":powers(freq), "ordinary_fourier_power_bps_squared":powers([2,3,4]),
                "shifted_frequency_power_bps_squared":powers(freq+.5),
                "sat_translation_observed_bits":[int(row[k]>0) for k in ("return_1","return_3","return_12","swing_sign","retracement_change")]
                                                +[int(row.rv_12>threshold)], "earlier_volatility_median_bps":threshold}
        record("MATH_PREFIX.json", item)
        return
    raise ValueError("No complete 325-minute prefix")


def main():
    for file, directory in (("REGISTRATION.json", LANE), ("PRECISION_PIN.json", FINAL),
                            ("IMPLEMENTATION_SEAL.json", FINAL), ("FORECAST_SEAL.json", FINAL)):
        for name, expected in json.loads((directory/file).read_bytes())["files"].items():
            assert sha256((directory/name).read_bytes()).hexdigest() == expected
    raw, years, times, hours = source_and_roster()
    f, states, y, seen, valid = rebuild(raw, times, hours)
    orders, errors, n = verify_models(f, y, states, years, times)
    weeks = verify_economics(orders, y, seen, times)
    ticks = verify_traces()
    candidate_features(raw, f, years, states, valid)
    result = {"status":"passed","method":"separate vector implementation and archived raw tick lines; Track C local verification",
              "forecasts_and_actions_checked":n,"annual_model_specifications_checked":16,
              "weekly_blocks_reproduced":weeks,"scaled_numerical_maxima":errors,
              "changed_orders_after_tick_precision_correction":0,"dated_source_window":"2013-01-01 through 2021-12-22",
              "raw_first_tick_matches":ticks, "raw_source_files_end_by_2019":True}
    record("VERIFICATION.json", result)
    print(json.dumps({k:v for k,v in result.items() if k != "raw_first_tick_matches"},indent=2))


if __name__ == "__main__":
    main()
