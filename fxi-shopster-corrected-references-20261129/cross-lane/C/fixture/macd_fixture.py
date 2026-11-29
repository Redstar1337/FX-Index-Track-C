"""Independent native visit and donated MACD readback on sealed inputs."""

from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import lfilter


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[3]
TRACK = EVIDENCE / "fxi-track-c-math-policy-20261128/track-c"
EXPT = TRACK / "market_math_deep_20261129/20_repeat_visit"
DONATION = EVIDENCE / "fxi-track-b-cross-timeframe-20261126/run"
PRODUCER = Path("H:/FX-Index-Research-worktrees/fxi-track-b-20261126")
PRODUCER_TIP = "377ec12352f9701905e7091eeabe0fe1623685b3"
MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
FX = MARKETS[:2]
MIN = 60_000
FIRST = int(np.datetime64("2013-01-01", "m").astype(int))
RAW_STOP = int(np.datetime64("2020-01-01", "m").astype(int))
RESERVE = int(np.datetime64("2022-01-01", "m").astype(int))
TRAIN_STOP = int(np.datetime64("2016-12-19", "m").astype(int))
OHLC = tuple(f"{side}_{field}" for side in ("bid", "ask") for field in ("open", "high", "low", "close"))
FIELDS = ("macd", "macd_signal", "macd_gap")
PERSIST = ("VISITS.parquet", "SUMMARY.csv", "ECONOMIC_READBACK.csv", "SYNTHETIC.csv", "WITNESSES.csv", "RESULT.json")
SOURCE_PINS = {}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(path, expected):
    assert checksum(path) == expected, path
    SOURCE_PINS[str(path)] = expected
    return path


def receipt(path, expected):
    return json.loads(pin(path, expected).read_bytes())


def saved(name, files):
    return pin(EXPT / name, files[name])


def table(path, **kwargs):
    return pd.read_parquet(path, use_threads=False, **kwargs)


def runs(valid, reset_before=None):
    prior_valid = np.r_[False, valid[:-1]]
    next_valid = np.r_[valid[1:], False]
    reset_before = np.zeros_like(valid) if reset_before is None else reset_before
    starts = np.flatnonzero(valid & (~prior_valid | reset_before))
    stops = np.flatnonzero(valid & (~next_valid | np.r_[reset_before[1:], False])) + 1
    return zip(starts, stops, strict=True)


def ema(prices, span, sma_seed=False):
    """Apply the convolution recurrence independently to one finite segment."""
    alpha = 2.0 / (span + 1)
    n = span if sma_seed else 1
    if len(prices) < n:
        return np.full(len(prices), np.nan)
    seed = np.mean(prices[:n])
    head = np.r_[np.full(n - 1, np.nan), seed]
    if len(prices) == n:
        return head
    tail = lfilter([alpha], [1.0, alpha - 1.0], prices[n:], zi=[(1.0 - alpha) * seed])[0]
    return np.r_[head, tail]


def oscillator(prices, reset_before=None, *, classic=False, sma_seed=False):
    output = np.full((len(prices), 3), np.nan)
    age = np.zeros(len(prices), dtype=np.int64)
    for start, stop in runs(np.isfinite(prices), reset_before):
        series = prices[start:stop]
        fast, slow = ema(series, 12, sma_seed), ema(series, 26 if classic else 24, sma_seed)
        if not classic:
            fast, slow = 2 * fast - ema(fast, 12), 2 * slow - ema(slow, 24)
        main = fast - slow
        signal = np.full(len(main), np.nan)
        good = np.flatnonzero(np.isfinite(main))
        if len(good):
            trend = ema(main[good], 9, sma_seed)
            signal[good] = trend if classic else 2 * trend - ema(trend, 9)
        output[start:stop] = np.column_stack((main, signal, main - signal))
        age[start:stop] = np.arange(1, stop - start + 1)
    return output, age


def synthetic():
    x = np.r_[100 + np.cumsum(np.resize([1.0, 0.5, -0.25, -1.25, 0.5], 80)),
              np.nan, 90 + np.cumsum(np.resize([0.0, 1.0, 3.0, -2.0, -0.25], 80))]
    actual, age = oscillator(x)
    bridge = np.full_like(actual, np.nan)
    bridge[np.isfinite(x)] = oscillator(x[np.isfinite(x)])[0]
    classic, _ = oscillator(x, classic=True)
    textbook, _ = oscillator(x, classic=True, sma_seed=True)
    # For the first post-gap increase of one, DEMA change equals 2a-a².
    a, b, c = 2 / 13, 2 / 25, 2 / 10
    main = (2 * a - a * a) - (2 * b - b * b)
    signal = (2 * c - c * c) * main
    np.testing.assert_allclose(actual[82], [main, signal, main - signal], atol=3e-14, rtol=0)
    assert age[80] == 0 and age[81] == 1 and age[152] == 72
    assert np.isnan(actual[80]).all() and np.all(actual[81] == 0) and np.any(bridge[81] != 0)
    assert np.flatnonzero(np.isfinite(textbook[:, 0]))[0] == 25
    assert np.flatnonzero(np.isfinite(textbook[:, 1]))[0] == 33
    frame = pd.DataFrame({"bar": np.arange(len(x)), "bid_close": x, "segment_age": age,
                          "warm_at_this_bar": age >= 72, "strict_tr20_history": age >= 21})
    for prefix, block in (("dema_reset", actual), ("dema_bridge", bridge),
                          ("ema_first_value", classic), ("ema_sma_seed", textbook)):
        for i, field in enumerate(("main", "signal", "gap")):
            frame[f"{prefix}_{field}"] = block[:, i]
    return frame


def raw_tape(market, archive):
    path = pin(Path(archive["archive"]), archive["sha256"])
    meta = receipt(Path(archive["manifest"]), archive["manifest_sha256"])
    assert meta["archive"]["sha256"] == archive["sha256"]
    pf = pq.ParquetFile(path)
    ix = pf.schema.names.index("minute_ms")
    stats = [pf.metadata.row_group(i).column(ix).statistics for i in range(pf.num_row_groups)]
    assert all(s.has_min_max for s in stats)
    safe = [i for i, s in enumerate(stats) if s.max < RAW_STOP * MIN]
    straddler = [i for i, s in enumerate(stats) if s.min < RAW_STOP * MIN <= s.max]
    extra = ("open_ms", "same_ms_price_conflict") if market in FX else ("bid_volume", "ask_volume")
    data = pf.read_row_groups(safe, columns=["minute_ms", *OHLC, *extra], use_threads=False).to_pandas()
    minute_ms = data.pop("minute_ms").to_numpy()
    assert (minute_ms % MIN == 0).all() and (np.diff(minute_ms) > 0).all()
    assert minute_ms[-1] < RAW_STOP * MIN
    quote = data[list(OHLC)].to_numpy()
    bo, bh, bl, bc, ao, ah, al, ac = quote.T
    valid = np.isfinite(quote).all(axis=1) & (bo <= ao) & (bc <= ac)
    valid &= (bl > 0) & (bl <= np.minimum(bo, bc)) & (bh >= np.maximum(bo, bc))
    valid &= (al > 0) & (al <= np.minimum(ao, ac)) & (ah >= np.maximum(ao, ac))
    clock = minute_ms // MIN
    if market in FX:
        no_conflict = ~data["same_ms_price_conflict"].to_numpy()
        valid &= no_conflict & (data.open_ms >= minute_ms) & (data.open_ms < minute_ms + MIN)
        ny = pd.to_datetime(clock, unit="m", utc=True).tz_convert("America/New_York")
        after_17 = ny.hour >= 17
        in_week = (ny.dayofweek < 4) | ((ny.dayofweek == 4) & ~after_17) | ((ny.dayofweek == 6) & after_17)
        b_valid = (clock >= FIRST) & in_week & no_conflict
    else:
        valid &= (bo < ao) & (data.bid_volume > 0) & (data.ask_volume > 0)
        b_valid = np.ones(len(clock), dtype=bool)
    c_valid = np.asarray(valid) & (clock >= FIRST)
    span = {"decoded_groups": safe, "straddlers_excluded": straddler,
            "min_decoded_minute": int(clock[0]), "max_decoded_minute": int(clock[-1])}
    return clock, quote, c_valid, b_valid, span


def bar_prefix(clock, rows, valid, start, stop, width):
    keys = np.arange(start, stop, dtype=np.int64)
    pos = np.minimum(clock.searchsorted(keys), len(clock) - 1)
    found = (clock[pos] == keys) & valid[pos]
    assert len(keys) % width == 0
    quote = rows[pos, :4].reshape(-1, width, 4)
    ohlc = np.column_stack([quote[:, 0, 0], quote[:, :, 1].max(axis=1),
                            quote[:, :, 2].min(axis=1), quote[:, -1, 3]])
    ohlc[~found.reshape(-1, width).all(axis=1)] = np.nan
    return ohlc


def contacts(ohlc, row):
    """Find the first admissible pair by the observed contact sequence."""
    close = ohlc[96:, 3]
    level = row.direction * (close - row.level) / row.adr14
    finite = np.isfinite(level)
    pos = np.arange(len(level))
    loose = row.mode == "interior"
    over = row.mode == "overshoot"
    last_gap = np.maximum.accumulate(np.where(finite, -1, pos))
    last_break = np.maximum.accumulate(np.where(~finite | (level > (.10 if over else .04)), pos, -1))
    visits = np.flatnonzero((level[:-1] < -.04) & (level[1:] >= -.04) & (level[1:] <= (.10 if over else 0.))) + 1
    visits = visits[visits >= last_gap[visits] + 4]
    for reset in np.unique(last_break[visits]):
        group = visits[last_break[visits] == reset]
        first = group[0]
        for second in group[1:]:
            if second - first <= 3:
                continue
            trail = level[first + 1:second]
            releases = np.flatnonzero(trail < -.04 if loose else trail <= -.08) + first + 1
            if not len(releases) or (not loose and releases[0] >= second - 3):
                continue
            last_zone = first + np.flatnonzero(level[first:second] >= -.04)[-1]
            if (second - last_zone) * row.frame >= 30:
                return first, second, releases[0], last_zone, last_gap[second] + 1
    raise AssertionError((row.market, row.eid, "pair not reproduced"))


def native_readback(full, raw):
    clock, rows, valid, _, span = raw
    scope = full[full.decision_minute.le(span["max_decoded_minute"] + 1) & full.year.le(2019)]
    names = ("v1_main", "v1_signal", "v1_gap", "v2_main", "v2_signal", "v2_gap",
             "main_change1", "main_change2", "gap_change1", "gap_change2", "native_bid1", "native_bid2")
    rebuilt = pd.DataFrame(np.nan, index=full.index, columns=names)
    errors = {"native_price_or_main": 0.0, "native_main_level": 0.0}
    for (opening, width), group in scope.groupby(["open_minute", "frame"], sort=False):
        begin = int(opening - 96 * width)
        bars = bar_prefix(clock, rows, valid, begin, int(group.decision_minute.max()), int(width))
        osc, age = oscillator(bars[:, 3])
        for row in group.itertuples():
            i, j = int(row.k1 + 96), int(row.k2 + 96)
            seen = contacts(bars[:j + 1], row)
            assert seen == (row.k1, row.k2, row.release_k, row.last_zone_k, row.segment_k), (row.market, row.eid, seen)
            sign = row.direction / row.adr14
            price = sign * (bars[[i, j], 3] - bars[[i - 3, j - 3], 3])
            changes = sign * (osc[[i, j]] - osc[[i - 3, j - 3]])
            assert age[i - 3] == row.warm_run and age[j - 3] == row.second_run
            assert int(row.warm_run >= 72) == int(row.warm)
            target = np.r_[price, changes[:, 0]]
            given = np.array([row.p1, row.p2, row.m1, row.m2])
            np.testing.assert_allclose(target, given, atol=1e-9, rtol=0, err_msg=f"{row.market} episode {row.eid}")
            level = sign * osc[j, 0]
            np.testing.assert_allclose(level, row.macd_now, atol=1e-9, rtol=0)
            errors["native_price_or_main"] = max(errors["native_price_or_main"], float(np.max(np.abs(target - given))))
            errors["native_main_level"] = max(errors["native_main_level"], abs(float(level - row.macd_now)))
            rebuilt.loc[row.Index] = (*osc[i], *osc[j], *changes[:, 0], *changes[:, 2], bars[i, 3], bars[j, 3])
    return rebuilt, errors


def b_raw_fields(raw, width):
    clock, quotes, _, keep, _ = raw
    clock, quote = clock[keep], quotes[keep]
    first = np.flatnonzero(clock % width == 0)
    first = first[first + width <= len(clock)]
    first = first[clock[first + width - 1] == clock[first] + width - 1]
    high = np.lib.stride_tricks.sliding_window_view(quote[:, 1], width)[first].max(axis=1)
    low = np.lib.stride_tricks.sliding_window_view(quote[:, 2], width)[first].min(axis=1)
    close = quote[first + width - 1, 3]
    t = clock[first + width - 1] + 1
    reset = np.r_[True, np.diff(t) != width]
    osc, age = oscillator(close, reset)
    prev = np.r_[np.nan, close[:-1]]
    tr = np.where(reset, np.nan, np.maximum(prev, high) - np.minimum(prev, low))
    tr20 = pd.Series(tr).rolling(20, min_periods=20).mean().to_numpy()
    assert np.array_equal(np.isfinite(tr20), age >= 21)
    normalized = np.divide(osc, tr20[:, None], out=np.full_like(osc, np.nan), where=tr20[:, None] > 0)
    return pd.DataFrame(normalized, index=t, columns=FIELDS), tr20


def donation_readback(market, full, raw, manifest, archive):
    columns = [f"b_{visit}_{field}" for visit in (1, 2) for field in (*FIELDS, "macd_change")]
    result = pd.DataFrame(np.nan, index=full.index, columns=columns)
    result["b_1_clock"] = False
    result["b_2_clock"] = False
    readbacks = {}
    for width, g in full.groupby("frame"):
        rel = f"04_development_tapes/{market}-{width}m"
        base = DONATION / rel
        meta = receipt(base / "COMPLETE.json", manifest[f"{rel}/COMPLETE.json"])
        assert (meta["market"], meta["width"], meta["start"], meta["end"]) == (market, width, "2013-01-01", "2022-01-01")
        assert meta["paired_archive"]["archive_sha256"] == archive["sha256"]
        defs = receipt(base / "FIELDS.json", meta["files"]["FIELDS.json"])
        keys = table(pin(base / "BOOK.parquet", meta["files"]["BOOK.parquet"]), columns=["decision_minute"]).decision_minute.to_numpy()
        cube = np.load(pin(base / "FIELDS.npy", meta["files"]["FIELDS.npy"]), mmap_mode="r", allow_pickle=False)
        assert FIRST <= keys[0] < keys[-1] < RESERVE and (np.diff(keys) > 0).all()
        assert cube.shape == (len(keys), 2, 48) and len(defs["names"]) == 48
        indices = [defs["names"].index(field) for field in (*FIELDS, "macd_change")]
        for visit, selector in ((1, "first_minute"), (2, "decision_minute")):
            hits = np.minimum(keys.searchsorted(g[selector]), len(keys) - 1)
            found = keys[hits] == g[selector]
            found_rows = g.loc[found]
            result.loc[g.index, f"b_{visit}_clock"] = found.to_numpy()
            directions = found_rows.direction.eq(-1).to_numpy(dtype=np.int64)
            vals = cube[hits[found, None], directions[:, None], indices]
            target = [f"b_{visit}_{field}" for field in (*FIELDS, "macd_change")]
            result.loc[found_rows.index, target] = vals
            if visit == 2:
                np.testing.assert_array_equal(found, g.project_match)
                np.testing.assert_array_equal(result.loc[g.index, "b_2_macd"], g.project_macd)
                np.testing.assert_array_equal(result.loc[g.index, "b_2_macd_change"], g.project_macd_change)
        expected, tr20 = b_raw_fields(raw, int(width))
        clock_ok = (keys <= expected.index[-1]) & (keys >= expected.index[0])
        where = np.flatnonzero(clock_ok)
        archived = cube[where[:, None], 0, indices[:3]]
        short = cube[where[:, None], 1, indices[:3]]
        np.testing.assert_array_equal(archived, -short)
        calc = expected.reindex(keys[where]).to_numpy()
        np.testing.assert_array_equal(np.isfinite(archived), np.isfinite(calc))
        np.testing.assert_allclose(archived, calc, atol=2e-7, rtol=1e-7, equal_nan=True,
                                   err_msg=f"{market} {width}m donated main/signal/gap")
        witness_eligible = np.isfinite(calc).all(axis=1) & (calc[:, 0] * calc[:, 2] < 0) & (np.abs(calc[:, 0]) > 1e-6) & (np.abs(calc[:, 2]) > 1e-6)
        witness = np.flatnonzero(witness_eligible)[0]
        t = keys[where[witness]]
        tr20_pos = expected.index.get_loc(t)
        readbacks[str(width)] = {
            "archived_observed_clocks": len(keys), "pre_2020_raw_clock_readbacks": len(where),
            "supported_raw_clock_readbacks": int(np.isfinite(calc).all(axis=1).sum()),
            "raw_sign_disagreements": int((calc[:, 0] * calc[:, 2] < 0).sum()),
            "max_error": float(np.nanmax(np.abs(archived - calc))),
            "witness": {"minute": int(t), "utc": pd.Timestamp(int(t), unit="m", tz="UTC").isoformat(),
                        "tr20": float(tr20[tr20_pos]), "independent_long": calc[witness].tolist(),
                        "donated_long": archived[witness].tolist(), "donated_short": short[witness].tolist()},
        }
    return result, readbacks


def expected_flag(positive, first, price2, price1):
    return (positive > 0) & (positive > first) & (price2 < price1)


def check_controls(full, pairs):
    real = full[full["shift"].eq(0)]
    pd.testing.assert_frame_equal(real[full.columns], pairs[full.columns], check_exact=True)
    partitions = ["view", "frame", "mode", "direction", "week_level", "warm"]
    coordinates = ["pre1", "p1", "rv1", "time1"]
    unit = np.asarray([.10, .10, .10, .20])
    for _, group in pairs.groupby(partitions):
        bank = group[group.mature_minute.lt(TRAIN_STOP)].sort_values(["week_id", "first_minute", "eid"])
        features = bank[coordinates].to_numpy() / unit
        earlier = bank.week_id.searchsorted(group.week_id)
        for row, end, here in zip(group.itertuples(), earlier, group[coordinates].to_numpy() / unit, strict=True):
            if end == 0:
                assert row.donor_id == -1 and np.isnan(row.donor_m1)
                continue
            start = max(0, end - 256)
            distance2 = np.square(features[start:end] - here).sum(axis=1)
            winner = distance2.argmin()
            donor = bank.iloc[start + winner]
            assert row.donor_id == donor.eid and row.donor_first_minute == donor.first_minute
            assert row.donor_week == donor.week_id < row.week_id and donor.first_minute < row.first_minute
            assert row.donor_m1 == donor.m1 and row.donor_delta == row.m2 - donor.m1
            assert np.isclose(row.donor_distance, np.sqrt(distance2[winner]), atol=1e-12, rtol=0)
            assert bool(row.donor_flag) == bool(expected_flag(row.m2, donor.m1, row.p2, row.p1))
    key = ["view", "frame", "mode", "date_id", "family", "t2"]
    placebo = full[full["shift"].ne(0)].groupby(key).indices
    shifted = full[full["shift"].ne(0)].reset_index(drop=True)
    for row in pairs.itertuples():
        candidates = []
        for idx in placebo.get(tuple(getattr(row, x) for x in key), ()):
            alt = shifted.iloc[idx]
            a, b = abs(row.pre1 - alt.pre1), abs(row.pre2 - alt.pre2)
            if a <= .04 + 1e-10 and b <= .04 + 1e-10 and abs(row.t1 - alt.t1) <= 30:
                assert row.direction == alt.direction and row.adr14 == alt.adr14
                candidates.append((a + b, alt["shift"], alt.eid))
        if candidates:
            err, _, eid = min(candidates)
            assert row.shift_eid == eid and row.shift_match_err == err
        else:
            assert pd.isna(row.shift_eid) and pd.isna(row.shift_match_err)


def check_saved(full, features):
    assert full.index.is_unique and full.market.nunique() == 1
    assert features["all_pairs"] == len(full) and features["real_pairs"] == int(full["shift"].eq(0).sum())
    assert features["forward_outcomes"] == 0
    assert full.year.between(2013, 2021).all() and (full.decision_minute < RESERVE).all()
    assert (full.t1 == (full.k1 + 1) * full.frame).all() and (full.t2 == (full.k2 + 1) * full.frame).all()
    assert (full.first_minute == full.open_minute + full.t1).all()
    assert (full.decision_minute == full.open_minute + full.t2).all()
    assert (full.known_at <= full.open_minute).all() and (full.t1 > 0).all()
    assert (full.decision_minute - 3 * full.frame > full.first_minute).all()
    assert full.direction.eq(np.where(full.family % 2 == 0, 1, -1)).all()
    assert full.warm.eq(full.warm_run.ge(72)).all() and full.warm_run.ge(1).all() and full.second_run.ge(1).all()
    assert np.isfinite(full[["p1", "p2", "m1", "m2", "macd_now"]]).all().all()
    assert full.flag.eq(expected_flag(full.m2, full.m1, full.p2, full.p1)).all()
    assert full.mom_delta.eq(full.m2 - full.m1).all() and full.price_delta.eq(full.p2 - full.p1).all()


def signed_opposition(left, right):
    return ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))


def summarise(full):
    rows = []
    for key, f in full.groupby(["market", "view", "frame", "mode", "shift", "window"], sort=True):
        raw = f[f.native_rebuilt]
        record = dict(zip(["market", "view", "frame", "mode", "shift", "window"], key, strict=True))
        record.update(saved_rows=len(f), saved_main_flags=int(f.flag.sum()), saved_warm=int(f.warm.sum()),
                      native_rebuilt=len(raw), verified_main_flags=int(raw.flag.sum()),
                      diagnostic_gap_flags=int(raw.gap_flag.sum()), stronger_changed=int(raw.stronger_changed.sum()),
                      flag_added=int((raw.gap_flag & ~raw.flag).sum()), flag_removed=int((~raw.gap_flag & raw.flag).sum()),
                      donor_matched=int(f.donor_id.ge(0).sum()), shift_matched=int(f.shift_eid.notna().sum()),
                      donor_gap_rebuilt=int(raw.donor_gap_supported.sum()), donor_flag_changed=int(raw.donor_flag_changed.sum()),
                      shifted_gap_rebuilt=int(raw.shift_gap_supported.sum()), shifted_flag_changed=int(raw.shift_flag_changed.sum()))
        for visit in (1, 2):
            record[f"native_v{visit}_opposite_level_signs"] = int(signed_opposition(raw[f"v{visit}_main"], raw[f"v{visit}_gap"]).sum())
            record[f"native_v{visit}_opposite_change_signs"] = int(signed_opposition(raw[f"m{visit}"], raw[f"gap_change{visit}"]).sum())
            record[f"b_v{visit}_clock"] = int(f[f"b_{visit}_clock"].sum())
            record[f"b_v{visit}_supported"] = int(f[f"b_{visit}_macd"].notna().sum())
            record[f"b_v{visit}_opposite_level_signs"] = int(signed_opposition(f[f"b_{visit}_macd"], f[f"b_{visit}_macd_gap"]).sum())
        rows.append(record)
    return rows


def paid_readback(market, full, files):
    marks = table(saved(f"MARKS_forward_{market}.parquet", files)).set_index("eid")
    call = table(saved(f"CALLS_{market}.parquet", files)).set_index("eid")
    score = table(saved(f"SCORED_local_{market}.parquet", files)).set_index("eid")
    scored = call.join(marks.drop(columns="market"), validate="one_to_one")
    pd.testing.assert_frame_equal(scored[score.columns], score, check_exact=True)
    pre = table(saved(f"MARKS_prior_{market}.parquet", files), columns=["eid", "eqmask"])
    assert pre.eid.is_unique and set(pre.eid) == set(full.index[full["shift"].eq(0) & full.year.le(2017)])
    scope = {"local": scored}
    if market == "USA500":
        transfer = table(saved("TRANSFER_USA500.parquet", files)).set_index("eid")
        score_t = table(saved("SCORED_transfer_USA500.parquet", files)).set_index("eid")
        fixed = transfer.join(marks.drop(columns="market"), validate="one_to_one")
        pd.testing.assert_frame_equal(fixed[score_t.columns], score_t, check_exact=True)
        scope["transfer"] = fixed
    rows = []
    for scope_name, data in scope.items():
        assert data.flag.eq(full.loc[data.index, "flag"]).all()
        f = data.join(full[["native_rebuilt", "gap_flag"]], validate="one_to_one")
        for (view, width, mode), g in f.groupby(["view", "frame", "mode"]):
            for learner in ("hgb", "linear"):
                old = g[f"{learner}_flag_action"].astype(bool)
                price = g[f"{learner}_price_action"].astype(bool)
                focal = g.focal.astype(bool)
                support = g[f"{learner}_flag_0"].notna()
                have = focal & support & g.native_rebuilt
                new = g.gap_flag.astype(bool)
                flips = have & g.flag.ne(new)
                net_change = (new.astype(int) - g.flag.astype(int)) * g.net
                stress_change = (new.astype(int) - g.flag.astype(int)) * g.stress
                rows.append(dict(market=market, scope=scope_name, view=view, frame=int(width), mode=mode, learner=learner,
                                 archived_rows=len(g), focal=int(focal.sum()), model_supported=int(support.sum()),
                                 frozen_flag_orders=int((focal & old).sum()), frozen_price_orders=int((focal & price).sum()),
                                 frozen_flag_vs_price_changed=int((focal & old.ne(price)).sum()),
                                 focal_with_verified_native_and_support=int(have.sum()), raw_main_orders=int((have & g.flag).sum()),
                                 raw_gap_orders=int((have & new).sum()), raw_added=int((flips & new).sum()),
                                 raw_removed=int((flips & ~new).sum()), raw_flip_away=int((flips & g.eqmask.eq(1)).sum()),
                                 raw_flip_through=int((flips & g.eqmask.eq(2)).sum()), raw_flip_neither=int((flips & g.eqmask.eq(4)).sum()),
                                 raw_flip_label_uncertain=int((flips & ~g.eqmask.isin([1, 2, 4])).sum()),
                                 raw_flip_unpriced=int((flips & g.net.isna()).sum()), known_normal_delta_bp=float(net_change[flips].sum()),
                                 known_stress_delta_bp=float(stress_change[flips].sum())))
    return rows, {"prior_labels": len(pre), "forward_labels": len(marks),
                  "forward_eqmasks": {str(int(k)): int(v) for k, v in marks.eqmask.value_counts().items()},
                  "forward_unpriced": int(marks.net.isna().sum()), "scored_transfer_rows": len(scope.get("transfer", []))}


def witnesses(market, full):
    rows = []
    for width, g in full[full.native_rebuilt & full["shift"].eq(0)].groupby("frame"):
        for visit in (1, 2):
            main, gap = f"v{visit}_main", f"v{visit}_gap"
            opposite = signed_opposition(g[main], g[gap]) & g[main].abs().gt(1e-8) & g[gap].abs().gt(1e-8)
            flags = g.flag.ne(g.gap_flag)
            sample = g[opposite & flags] if (opposite & flags).any() else g[opposite]
            if sample.empty:
                continue
            row = sample.sort_values(["first_minute", "decision_minute", "eid"]).iloc[0]
            clock = row.first_minute if visit == 1 else row.decision_minute
            rows.append(dict(market=market, frame=int(width), view=row["view"], mode=row["mode"], eid=int(row.eid),
                             visit=visit, utc=pd.Timestamp(int(clock), unit="m", tz="UTC").isoformat(),
                             direction=int(row.direction), adr14=row.adr14, v1_minute=int(row.first_minute),
                             v2_minute=int(row.decision_minute), v1_start=int(row.first_minute - 3 * row.frame),
                             v2_start=int(row.decision_minute - 3 * row.frame), bid_close=row[f"native_bid{visit}"],
                             main=row[main], signal=row[f"v{visit}_signal"], gap=row[gap], m1=row.m1, m2=row.m2,
                             gap_change1=row.gap_change1, gap_change2=row.gap_change2, p1=row.p1, p2=row.p2,
                             main_flag=bool(row.flag), gap_flag=bool(row.gap_flag),
                             same_minute_b_main=row[f"b_{visit}_macd"], same_minute_b_signal=row[f"b_{visit}_macd_signal"],
                             same_minute_b_gap=row[f"b_{visit}_macd_gap"]))
    return rows


def source_code():
    filenames = ("track_b_features.py", "track_b_sources.py", "dynamic_sleeves.py", "shopster_development.py")
    bound = {}
    for name in filenames:
        spec = f"{PRODUCER_TIP}:fx_index/{name}"
        command = ["git", "-C", str(PRODUCER)]
        blob = subprocess.check_output([*command, "rev-parse", spec]).decode().strip()
        data = subprocess.check_output([*command, "cat-file", "blob", blob])
        bound[spec] = {"git_blob": blob, "sha256": sha256(data).hexdigest()}
    return bound


def publish(payloads):
    for name, content in payloads.items():
        with (HERE / name).open("xb") as target:
            target.write(content)


def build():
    for name in PERSIST:
        if (HERE / name).exists():
            raise FileExistsError(HERE / name)
    c_files = receipt(EXPT / "DELIVERY.json", "5d317423fdbaa1210efba84e63f8a325326de17e33b0e90c31b0df1e9098bd43")["files"]
    reg = receipt(saved("REGISTRATION.json", c_files), c_files["REGISTRATION.json"])
    for name in ("PROTOCOL.md", "REPORT.md", "repeat_data.py", "repeat_fit.py", "repeat_score.py", "FORECAST_LOCK.json", "VERIFICATION.json"):
        saved(name, c_files)
    project = EXPT.parent / "project_features.py"
    pin(project, reg["files"][str(project)])
    c_source = TRACK / "multi_market_ew"
    archives = receipt(c_source / "SOURCES.json", "204bf7247ccd48efe5fd638b3466efe5aae19dfe963943cf2edc1c09ee7b4fff")["archives"]
    pin(c_source / "panel_market.py", "745b5fb1cb01bcf8e8c473a31a8fb339b3510fdf764f41e2936ecf984dc5adcb")
    pin(TRACK / "adr_leg_experiment_20261129_r2/leg_sources.py", "7f5b4feb26810a9a8d4f0215109917be001e878218ebe8cff5a5179e2cdc1865")
    b_manifest = receipt(DONATION / "DELIVERY.json", "4178b9c2408a1f4bc276e5e28b00578a62640bac6b62e8cb8e598f80f51464de")
    assert b_manifest["prior_study_tip"] == PRODUCER_TIP
    visits, summaries, economics, samples, state = [], [], [], [], {}
    for market in MARKETS:
        episode = f"EPISODES_{market}.parquet"
        features = receipt(EXPT / f"FEATURES_{market}.json", c_files[f"FEATURES_{market}.json"])
        assert features["files"][episode] == c_files[episode]
        assert features["tape"]["archive_sha256"] == archives[market]["sha256"]
        full = table(saved(episode, c_files)).set_index("eid", drop=False).rename_axis("archive_row")
        pairs = table(saved(f"PAIRS_{market}.parquet", c_files)).set_index("eid", drop=False).rename_axis("archive_row")
        check_saved(full, features)
        check_controls(full, pairs)
        raw = raw_tape(market, archives[market])
        reconstructed, errors = native_readback(full, raw)
        donated, b_check = donation_readback(market, full, raw, b_manifest["partitions_sha256"], archives[market])
        coords = "market eid view frame mode shift year direction first_minute decision_minute p1 p2 m1 m2 macd_now flag warm warm_run second_run adr14 project_match project_macd project_macd_change".split()
        related = "donor_id donor_m1 donor_flag shift_eid".split()
        f = full[coords].join(reconstructed, validate="one_to_one").join(donated, validate="one_to_one")
        f = f.join(pairs[related], validate="one_to_one")
        f["window"] = np.where(f.year >= 2018, "forward", "earlier")
        f["native_rebuilt"] = f.gap_change2.notna()
        assert f.native_rebuilt.eq(f.gap_change1.notna()).all()
        main_check = expected_flag(f.main_change2, f.main_change1, f.p2, f.p1)
        assert f.loc[f.native_rebuilt, "flag"].eq(main_check[f.native_rebuilt]).all()
        f["gap_flag"] = expected_flag(f.gap_change2, f.gap_change1, f.p2, f.p1)
        f["stronger_changed"] = f.native_rebuilt & (f.gap_change2.gt(0) & f.gap_change2.gt(f.gap_change1)).ne(f.m2.gt(0) & f.m2.gt(f.m1))
        donor_measure = f.donor_id.map(f.gap_change1)
        f["donor_gap_supported"] = f.native_rebuilt & donor_measure.notna()
        f["donor_gap_flag"] = expected_flag(f.gap_change2, donor_measure, f.p2, f.p1)
        f["donor_flag_changed"] = f.donor_gap_supported & f.donor_gap_flag.ne(f.donor_flag)
        shifted_measure = f.shift_eid.map(f.gap_change1)
        f["shift_gap_supported"] = f.native_rebuilt & shifted_measure.notna()
        f["shift_flag_changed"] = f.shift_gap_supported & f.shift_eid.map(f.gap_flag).ne(f.shift_eid.map(f.flag))
        paid, label_counts = paid_readback(market, f, c_files)
        economics.extend(paid)
        summaries.extend(summarise(f))
        samples.extend(witnesses(market, f))
        for name, supported in (("gap_flag", "native_rebuilt"), ("donor_gap_flag", "donor_gap_supported")):
            f[name] = f[name].astype("boolean").where(f[supported])
        visits.append(f)
        state[market] = {"saved_rows": len(f), "saved_real_rows": int(f["shift"].eq(0).sum()),
                         "native_readbacks": int(f.native_rebuilt.sum()), "native_errors": errors,
                         "native_after_raw_boundary": int((f.year.le(2019) & ~f.native_rebuilt).sum()),
                         "raw_archive": raw[-1], "donated_B_readbacks": b_check, "labels": label_counts}
        print(market, "saved", len(f), "raw oscillator pairs reproduced", f.native_rebuilt.sum(), flush=True)
        del raw
    buffer = BytesIO()
    pd.concat(visits, ignore_index=True).to_parquet(buffer, index=False, compression="zstd")
    payload = {"VISITS.parquet": buffer.getvalue()}
    for name, rows in (("SUMMARY.csv", summaries), ("ECONOMIC_READBACK.csv", economics),
                       ("SYNTHETIC.csv", synthetic()), ("WITNESSES.csv", samples)):
        payload[name] = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode()
    for path, expected in SOURCE_PINS.items():
        assert checksum(Path(path)) == expected, path
    result = {"source_files": SOURCE_PINS, "b_source_git_objects": source_code(), "raw_price_cutoff_exclusive": "2020-01-01",
              "archived_visit_feature_cutoff_exclusive": "2022-01-01", "raw_outcomes_generated": 0, "new_fits": 0,
              "code_sha256": checksum(Path(__file__)), "output_sha256": {name: sha256(data).hexdigest() for name, data in payload.items()},
              "markets": state}
    payload["RESULT.json"] = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    publish(payload)


def verify(*, seal=False):
    record = json.loads((HERE / "RESULT.json").read_bytes())
    for name, digest in record["output_sha256"].items():
        assert checksum(HERE / name) == digest, name
    for name, digest in record["source_files"].items():
        assert checksum(Path(name)) == digest, name
    assert checksum(Path(__file__)) == record["code_sha256"] and source_code() == record["b_source_git_objects"]
    if seal:
        names = (*PERSIST, Path(__file__).name, "REPORT.md")
        delivery = {"files": {name: checksum(HERE / name) for name in names}, "result": "RESULT.json"}
        publish({"DELIVERY.json": (json.dumps(delivery, indent=2) + "\n").encode()})
    print("Verified fixture, source and code hashes.", flush=True)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["build"]:
            build()
        case ["verify"]:
            verify()
        case ["seal"]:
            verify(seal=True)
        case _:
            raise SystemExit("usage: python -B macd_fixture.py build|verify|seal")
