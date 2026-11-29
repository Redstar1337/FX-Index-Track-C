"""One-position books and cash-flow replays at frozen, matched entry fills."""
import study_data as d
import study_models as m
import numpy as np
import pandas as pd
from numba import njit

PASS_VALUE, PASS_UNAVAILABLE, BLOCKED, ENTRY_UNRESOLVED, EXIT_UNRESOLVED, PRICED = range(6)
STATUS = ["pass_value", "pass_unavailable", "blocked", "entry_unresolved", "exit_unresolved", "priced"]
HELD, CLOSED_OR_DUE, PREFIX_UNKNOWN, ENTRY_UNKNOWN = range(4)
REVIEW = ["observably_held", "closed_or_due", "unknown_prefix", "unknown_entry"]
STATE_META = [
    "position_id", "t", "review_status", "age", "reference_time_left", "marked_net", "max_favorable",
    "max_adverse", "initial_width_bps", "book_observed_spread", "early_exit", "early_exit_price",
    "early_net", "early_stress", "priority", "increment", "mature",
]
COHORT = ("best_side", "positive")


def marked(market, frame, phase):
    d.verified("ENTRY_LOCK.json")
    name = f"{market}_{frame}"
    d.verified(f"ENTRY_ISSUED_{name}.json")
    x = pd.read_parquet(d.ROOT / f"PREFIX_{name}.parquet")
    calls = pd.read_parquet(d.ROOT / f"ENTRY_CALLS_{name}.parquet")
    earlier = phase == "prior"
    selection = x.year.le(2017) if earlier else x.year.ge(2018)
    labels = d.label_table(market, frame, phase.upper(), x[selection].reset_index(drop=True))
    marked = pd.concat([x.loc[selection, [*d.KEY, "year", "decision_mid"]].reset_index(drop=True), labels], axis=1)
    merged = calls.merge(marked, on=d.KEY + ["year"], validate="one_to_one")
    pd.testing.assert_frame_equal(
        calls.loc[calls.year.le(2017) if earlier else calls.year.ge(2018), d.KEY].reset_index(drop=True),
        merged[d.KEY],
    )
    return x, merged


@njit
def reserve(date, time, flat, ready, action, end, fill, target):
    status = np.empty(len(date), np.int8)
    picked = np.full(len(date), -1, np.int64)
    current = -1
    free = -1
    for i in range(len(date)):
        if date[i] != current:
            current = date[i]
            free = -1
        side = action[i]
        if not ready[i]:
            status[i] = PASS_UNAVAILABLE
        elif side == 0:
            status[i] = PASS_VALUE
        elif time[i] <= free:
            status[i] = BLOCKED
        else:
            row = i * 2 + (side == -1)
            picked[i] = row
            if not np.isfinite(target[row]):
                free = flat[i]
                status[i] = ENTRY_UNRESOLVED if not np.isfinite(fill[row]) else EXIT_UNRESOLVED
            else:
                free = end[row]
                status[i] = PRICED
    return status, picked


def clock_book(signed, acts):
    clocks = signed.iloc[::2].reset_index(drop=True)
    ready = clocks.price_ready.to_numpy()
    assert np.array_equal(ready, signed.price_ready.to_numpy()[1::2])
    status, picked = reserve(clocks.date_id.to_numpy(), clocks.t.to_numpy(), clocks.flat.to_numpy(),
                             ready, acts, signed.exit_i.to_numpy(), signed.entry.to_numpy(),
                             signed.net.to_numpy())
    return status, picked


def select_positions(signed, phase):
    clips = []
    for cohort in COHORT:
        actions = m.choices(signed.augmented, positive=(cohort == "positive"))
        if cohort == "positive":
            actions[signed.year.to_numpy()[::2] < 2017] = 0
        status, picked = clock_book(signed, actions)
        use = picked >= 0
        positions = signed.iloc[picked[use]][[*d.KEY, "year", "utc", "open_minute", "flat", "decision_mid",
                                          *d.LABELS, "augmented", "entry_fit_end_year"]].copy()
        opponents = signed.augmented.to_numpy()[picked[use] ^ 1]
        positions["entry_margin"] = positions.augmented.to_numpy() - opponents
        positions.rename(columns={"augmented": "entry_value"}, inplace=True)
        positions["cohort"] = cohort
        positions["fixed_status"] = status[use]
        clips.append(positions)
    all_positions = (pd.concat(clips, ignore_index=True)
                     .sort_values(["date_id", "t", "cohort"]).reset_index(drop=True))
    all_positions.insert(0, "position_id", np.arange(len(all_positions), dtype=np.int32))
    assert (all_positions.entry_fit_end_year < all_positions.year).all(), phase
    assert not all_positions.duplicated(["date_id", "t", "cohort"]).any()
    return all_positions


@njit
def net_bps(entry, finish, side, rate, fee):
    return 1e4 * (side*(finish-entry) - rate*(entry+finish) - 2*fee) / entry


@njit
def fixed_route(quote, first, end, entered, width, side):
    """Return fixed release, price, reason and the first event's minute."""
    upper = entered * np.exp(side * width)
    lower = entered * np.exp(-side * width)
    for minute in range(first, end+1):
        opening = quote[minute, 0]
        if not np.isfinite(opening):
            return end, np.nan, 3, minute, True
        if opening >= upper or opening <= lower:
            return minute, opening, 1, minute, False
        if minute == end:
            return minute, opening, 2, minute, False
        if quote[minute, 5] >= upper or quote[minute, 2] <= lower:
            price = quote[minute+1, 0]
            if np.isfinite(price):
                return minute+1, price, 1, minute, False
            return end, np.nan, 3, minute, False
    return end, np.nan, 3, end, True


@njit
def review_rows(quotes, ex, frame, adr, rate, fee, stress, ids, watch, side, decision_mid):
    """Know held status at T from minutes strictly before T. Price the two later actions."""
    n = len(ids)
    rows = np.full((n * (60 // frame), 17), np.nan)
    # This second array independently reconstructs the first-wave settlements.
    fixed = np.full((n, 6), np.nan)
    k = 0
    flat = len(quotes)-1
    last_clock = ((len(quotes)-3)//frame)*frame
    for i in range(n):
        sign = side[i]
        x = ex[0 if sign > 0 else 1]
        first = watch[i]+1
        endpoint = min(watch[i]+60, flat)
        entered = x[first, 6]
        width = np.log1p(.20*adr/decision_mid[i])
        if np.isfinite(entered):
            release, liquidate, why, event_minute, event_missing = fixed_route(x, first, endpoint, entered, width, sign)
            fixed[i, 0] = sign*entered
            fixed[i, 1] = sign*liquidate
            fixed[i, 2] = release
            fixed[i, 3] = why
            fixed[i, 4] = net_bps(sign*entered, sign*liquidate, sign, rate, fee)
            fixed[i, 5] = net_bps(sign*(entered+stress), sign*(liquidate-stress), sign, rate, fee)
        else:
            fixed[i, 2] = flat
        for t in range(watch[i]+frame, min(endpoint-1,last_clock)+1, frame):
            row = rows[k]
            k += 1
            row[0], row[1], row[3], row[4], row[8] = ids[i], t, t-first, endpoint-t, 1e4*width
            if not np.isfinite(entered):
                row[2] = ENTRY_UNKNOWN
                continue
            if event_minute < t:
                row[2] = PREFIX_UNKNOWN if event_missing else CLOSED_OR_DUE
                continue
            row[2] = HELD
            prefix = x[first:t, 1]
            row[5] = net_bps(sign*entered, sign*prefix[-1], sign, rate, fee)
            row[6] = 1e4*(prefix.max()-entered)/(sign*entered)
            row[7] = 1e4*(prefix.min()-entered)/(sign*entered)
            row[9] = 1e4*(quotes[t-1, 7]-quotes[t-1, 3])/quotes[t-1, 3]
            if np.isfinite(liquidate) and release <= t+1:
                row[10], row[11], row[12], row[13] = release, fixed[i, 1], fixed[i, 4], fixed[i, 5]
                row[14], row[15], row[16] = 1, 0., release+1
                continue
            value = x[t+1, 0]
            row[10], row[11], row[14] = t+1, sign*value, 0
            row[12] = net_bps(sign*entered, sign*value, sign, rate, fee)
            row[13] = net_bps(sign*(entered+stress), sign*(value-stress), sign, rate, fee)
            row[15] = row[12] - fixed[i, 4]
            row[16] = max(t+1, release)+1
    return rows[:k], fixed


def trace_quotes(market, frame, source, quotes, ex, positions, states):
    can = states[(states.review_status == HELD) & states.early_net.notna()]
    if can.empty:
        return None
    state = can.iloc[0]
    trade = positions.set_index("position_id").loc[int(state.position_id)]
    t = int(state.t)
    sign = int(trade.side)
    start = int(trade.t + 1)
    opening = trade.open_minute + start
    exit_at = trade.open_minute + int(state.early_exit)
    bid, ask, valid, event = source.opens(np.array([opening, exit_at], dtype=np.int64)*60_000)
    assert valid.all()
    prefix = ex[0 if sign > 0 else 1, start:t]
    assert len(prefix) > 0 and np.isfinite(prefix).all()
    if market in d.wave.source.FX:
        e, x = (ask[0], bid[1]) if sign > 0 else (bid[0], ask[1])
    else:
        e = (ask[0]+bid[0])/2 + sign*.375
        x = (ask[1]+bid[1])/2 - sign*.375
    np.testing.assert_allclose([e, x], [trade.entry, state.early_exit_price], rtol=0, atol=1e-12)
    inc, _, rate, fee = d.wave.source.numbers(market)
    np.testing.assert_allclose(net_bps(e, x, sign, rate, fee), state.early_net, rtol=1e-12, atol=1e-9)
    return {
        "market": market, "frame": frame, "session": m.safe_date(trade.date_id), "side": sign,
        "decision_utc": m.safe_stamp(trade.utc), "entry_open_utc": m.safe_stamp(opening),
        "review_utc": m.safe_stamp(int(trade.open_minute) + t), "competing_exit_utc": m.safe_stamp(exit_at),
        "entry_archive_bid_ask": [float(bid[0]), float(ask[0])],
        "exit_archive_bid_ask": [float(bid[1]), float(ask[1])],
        "entry_source_open_ms": float(event[0]) if np.isfinite(event[0]) else None,
        "exit_source_open_ms": float(event[1]) if np.isfinite(event[1]) else None,
        "entry_price": float(e), "competing_exit_price": float(x),
        "early_net_bps": float(state.early_net), "fixed_net_bps": float(trade.net) if np.isfinite(trade.net) else None,
        "protected_exit_priority": bool(state.priority), "verified_visible_minutes": len(prefix),
    }


def generate_held(market, frame, x, signed, source, phase):
    byday = d.days(market).set_index("date_id")
    positions = select_positions(signed, phase)
    inc, _, rate, fee = d.wave.source.numbers(market)
    stress = inc if market in d.wave.source.FX else .125
    records = []
    tracer = None
    for day_id, booked in positions.groupby("date_id", sort=False):
        day = byday.loc[day_id]
        q, ex = d.wave.source.market_day(source, day.open_minute, day.close_minute)
        reviews, fixed = review_rows(q, ex, frame, day.adr, rate, fee, stress, booked.position_id.to_numpy(),
                                     booked.t.to_numpy(), booked.side.to_numpy(), booked.decision_mid.to_numpy())
        ref = booked[["entry", "exit", "exit_i", "reason", "net", "stress"]].to_numpy()
        np.testing.assert_allclose(fixed, ref, equal_nan=True, rtol=1e-10, atol=1e-9,
                                   err_msg=f"{market} {frame} {day.session}")
        data = pd.DataFrame(reviews, columns=STATE_META)
        if tracer is None or tracer["session"] < "2018-03-01" <= day.session:
            probe = trace_quotes(market, frame, source, q, ex, booked, data)
            if probe is not None:
                tracer = probe
        records.append(data)
    states = pd.concat(records, ignore_index=True).astype(
        {"position_id": "int32", "t": "int16", "review_status": "int8", "age": "int16"}
    )
    meta = [ "position_id", "date_id", "open_minute", "year", "side", "cohort", "entry_value",
            "entry_margin", "entry_fit_end_year", "net", "stress", "exit_i"]
    before = len(states)
    states = states.merge(positions[meta], on="position_id", validate="many_to_one")
    states["mature_utc"] = states.open_minute + states.mature
    assert len(states) == before and tracer is not None
    assert not np.any((states.review_status != HELD) & states.increment.notna())
    assert not np.any(states.early_net.isna() & states.early_exit.notna() & states.net.notna())
    return positions, states, tracer


def reviews_features(states, prefixes):
    add = [name for name in m.HELD_MODELS["full"] if name not in states.columns]
    left = states.review_status.eq(HELD)
    known = states.loc[left].reset_index(names="_row")
    x = known.merge(prefixes[d.KEY + add], on=d.KEY, validate="many_to_one", how="left", indicator=True)
    assert x._merge.eq("both").all()
    return x.drop(columns="_merge")


def fit_held(market, frame, x, states):
    eligible = reviews_features(states, x)
    broad = eligible[eligible.cohort.eq("best_side")]
    fitted, notes = {}, {}
    for final_training_year in (2016, 2017):
        earlier = m.train_before(broad, final_training_year, "increment", "mature_utc")
        assert earlier.year.min() >= 2015 and earlier.year.max() == final_training_year
        for arm, cols in m.HELD_MODELS.items():
            key = (final_training_year, arm)
            model, note = m.fit_rows(earlier, "increment", cols, "hgb", m.EXIT_OPTS, "mature_utc")
            fitted[key], notes[f"{final_training_year}_{arm}"] = model, note
    name = f"{market}_{frame}"
    files = [f"EXIT_FITS_{name}.joblib"]
    m.save_models(files[0], fitted)
    d.stage(f"EXIT_ISSUED_{name}.json", files, fits=notes, feature_blocks=m.HELD_MODELS,
            hgb_params=m.EXIT_OPTS, threshold_bps=0., evaluation_payoff_opens=0)
    print("issued exit", market, frame, len(states), flush=True)


def forecast_held(market, frame, prefixes, states):
    name = f"{market}_{frame}"
    d.verified(f"EXIT_ISSUED_{name}.json")
    models = m.joblib.load(d.ROOT / f"EXIT_FITS_{name}.joblib")
    eligible = reviews_features(states, prefixes)
    for arm, cols in m.HELD_MODELS.items():
        states[f"score_{arm}"] = np.nan
        for origin in (2017, 2018):
            use = eligible.year.eq(origin) if origin == 2017 else eligible.year.ge(origin)
            states.loc[eligible.loc[use, "_row"], f"score_{arm}"] = m.score_rows(
                models[(origin-1, arm)], eligible[use], cols
            )
    states["exit_fit_max_year"] = np.where(states.year.eq(2017), 2016, 2017)
    assert (states.exit_fit_max_year < states.year).all()
    return states


def replay_held(positions, states):
    out = positions.copy()
    out["fixed_net"], out["fixed_stress"] = out.net, out.stress
    out["fixed_release"] = np.where(out.net.notna(), out.exit_i, out.flat)
    eligible = states[states.review_status.eq(HELD)]
    for arm in ("first", *m.HELD_MODELS):
        candidates = eligible if arm == "first" else eligible[eligible[f"score_{arm}"] > 0.]
        issued = candidates.sort_values(["position_id", "t"]).drop_duplicates("position_id").set_index("position_id")
        calls = issued.reindex(out.position_id)
        nominated = calls.t.notna().to_numpy()
        override = nominated & calls.priority.eq(0).to_numpy()
        out[f"{arm}_nominated"] = nominated
        out[f"{arm}_changed_path"] = override
        out[f"{arm}_review_t"] = calls.t.to_numpy()
        out[f"{arm}_release"] = np.where(override & calls.early_net.notna().to_numpy(),
                                         calls.early_exit, out.fixed_release)
        out[f"{arm}_net"] = np.where(override, calls.early_net, out.fixed_net)
        out[f"{arm}_stress"] = np.where(override, calls.early_stress, out.fixed_stress)
    for _, group in out.groupby(["date_id", "cohort"], sort=False):
        assert np.all(group.t.to_numpy()[1:] > group.fixed_release.to_numpy()[:-1])
        for arm in ("first", *m.HELD_MODELS):
            assert np.all(group[f"{arm}_release"].to_numpy() <= group.fixed_release.to_numpy())
    return out
