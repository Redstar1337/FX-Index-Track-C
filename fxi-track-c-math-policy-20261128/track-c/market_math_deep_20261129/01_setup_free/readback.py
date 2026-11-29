"""Check the evidence from keys, action traces and independent tallying."""
import study_data as d
import study_models as m
import study_paths as p
import numpy as np
import pandas as pd


def construct():
    q = np.full((45, 8), 100.)
    ex0 = np.full((2, 45, 7), 100.)
    ex0[1] *= -1
    args = (5, 5., 0., 0., .1, np.array([0]), np.array([5]), np.array([1]), np.array([100.]))

    def review(ex):
        states, paths = p.review_rows(q, ex, *args)
        return states[0], paths[0]

    regular, original = review(ex0)
    assert regular[2] == p.HELD and regular[10] == 11 and regular[14] == 0
    assert original[2] == 44 and original[3] == 2

    earlier_contact = ex0.copy()
    earlier_contact[0, 9, 5] = 102.
    state, exact = review(earlier_contact)
    assert state[2] == p.CLOSED_OR_DUE and exact[2] == 10 and exact[3] == 1

    current_gap = ex0.copy()
    current_gap[0, 10, 0] = 102.
    state, exact = review(current_gap)
    assert state[2] == p.HELD and state[10] == 10 and state[14] == 1 and state[15] == 0.
    np.testing.assert_array_equal(state[3:10], regular[3:10])

    unseen = ex0.copy()
    unseen[0, 9] = np.nan
    state, exact = review(unseen)
    assert state[2] == p.PREFIX_UNKNOWN and not np.isfinite(exact[4])

    cannot_mark = ex0.copy()
    cannot_mark[0, 11] = np.nan
    state, exact = review(cannot_mark)
    assert state[2] == p.HELD and not np.isfinite(state[12]) and not np.isfinite(exact[4])

    valid_scores = pd.Series([.1, .1, .1, .2, -.1, -.2, np.nan, np.nan])
    np.testing.assert_array_equal(m.choices(valid_scores, True), [0, -1, 0, 0])
    np.testing.assert_array_equal(m.choices(valid_scores, False), [0, -1, 1, 0])
    return 7


def replay_entry(table, flat, arm, allow_negative):
    long, short = table[f"{arm}_long"], table[f"{arm}_short"]
    floor = -np.inf if allow_negative else 0.
    action = (long.gt(short) & long.gt(floor)).astype(int) - (short.gt(long) & short.gt(floor)).astype(int)
    active = table.loc[action.ne(0), ["date_id", "t", "exit_i_long", "exit_i_short",
                                      "net_long", "net_short", "entry_long", "entry_short"]].copy()
    active["action"] = action[action.ne(0)]
    picked, status = [], []
    release, day = -1, -1
    for row in active.itertuples():
        if row.date_id != day:
            day = row.date_id
            release = -1
        if row.t <= release:
            continue
        value = row.net_long if row.action == 1 else row.net_short
        price = row.entry_long if row.action == 1 else row.entry_short
        if np.isfinite(value):
            release = row.exit_i_long if row.action == 1 else row.exit_i_short
            status.append(p.PRICED)
        else:
            release = flat[day]
            status.append(p.EXIT_UNRESOLVED if np.isfinite(price) else p.ENTRY_UNRESOLVED)
        picked.append(row.Index)
    return action, np.array(picked, dtype=int), np.array(status, dtype=int)


def mean_contrast(rows, support, key, comparison, known_csv):
    dailies = rows.groupby("date_id").agg({"value": "sum", "missing": "sum"}).reindex(support, fill_value=0.)
    on = dailies.missing.eq(0)
    score = comparison.loc[key]
    known = float(dailies.value.sum())
    np.testing.assert_allclose([known, dailies.loc[on, "value"].mean()],
                               [score.known_paired_subtotal_bps, score.gain], atol=1e-9, rtol=1e-11)
    assert int(dailies.missing.sum()) == score.unresolved_differing_paths
    assert int(on.sum()) == score.days
    assert score.low - 1e-12 <= score.gain <= score.high + 1e-12
    return {"known_paired_subtotal_bps": known, "complete_sessions": int(on.sum()),
            "known_positions": int(known_csv)}


def score_readback():
    counts = {}
    comparison = pd.read_csv(d.ROOT / "MATCHED_CONTRASTS.csv").fillna({"cohort": ""})
    keys = ["market", "frame", "phase", "family", "cohort", "test", "base"]
    comparison = comparison[comparison.family.ne("forecast_loss")].set_index(keys, verify_integrity=True).sort_index()
    for market in d.wave.MARKETS:
        daily = d.days(market).set_index("date_id")
        flat = (daily.flatten_minute - daily.open_minute).to_dict()
        for frame in d.wave.FRAMES:
            name = f"{market}_{frame}"
            counts[name] = {}
            source = d.verified(f"PREFIX_{market}.json")
            assert source["tape"]["latest_decoded_normalized_minute"] < "2022-01-01"
            d.verified(f"SCORED_{name}.json")
            d.verified(f"ENTRY_ISSUED_{name}.json")
            expiry = d.verified(f"EXIT_ISSUED_{name}.json")
            for alias, fit in expiry["fits"].items():
                assert pd.Timestamp(fit["last_label_mature_utc"]) < pd.Timestamp(
                    f"{int(alias[:4])+1}-01-01", tz="UTC")
            earlier = pd.read_parquet(d.ROOT / f"EARLIER_STATES_{name}.parquet")
            assert (earlier.entry_fit_end_year < earlier.year).all()
            assert earlier.year.between(2015, 2017).all()
            for phase in ("gate", "forward"):
                base = phase.upper()
                op = pd.read_parquet(d.ROOT / f"{base}_OPPORTUNITIES_{name}.parquet")
                pos = pd.read_parquet(d.ROOT / f"{base}_HELD_POSITIONS_{name}.parquet")
                states = pd.read_parquet(d.ROOT / f"{base}_HELD_CALLS_{name}.parquet")
                dates = daily[(daily.year >= 2018) if phase == "forward"
                              else ((daily.year == 2017) & (daily.index < d.wave.cutoff(2017)))].index
                expected_clocks = np.sum((daily.loc[dates, "close_minute"] - daily.loc[dates, "open_minute"] - 3) // frame)
                assert len(op) == expected_clocks
                assert not op.duplicated(["date_id", "t"]).any()
                for arm in m.ENTRY_MODELS:
                    predicted, booked, status = replay_entry(op, flat, arm, False)
                    np.testing.assert_array_equal(predicted, op[f"{arm}_action"])
                    mask = op[f"{arm}_status"].to_numpy() >= p.ENTRY_UNRESOLVED
                    np.testing.assert_array_equal(np.flatnonzero(mask), booked)
                    np.testing.assert_array_equal(op.loc[booked, f"{arm}_status"], status)
                for cohort, broad in (("best_side", True), ("positive", False)):
                    action, booked, _ = replay_entry(op, flat, "augmented", broad)
                    expected = op.loc[booked, ["date_id", "t"]].assign(side=action.loc[booked].to_numpy())
                    take = pos[pos.cohort.eq(cohort)]
                    pd.testing.assert_frame_equal(take[d.KEY].reset_index(drop=True),
                                                  expected[d.KEY].reset_index(drop=True), check_dtype=False)
                for arm in ("first", *m.HELD_MODELS):
                    mask = states.review_status.eq(p.HELD)
                    if arm != "first":
                        assert np.array_equal(mask, states[f"score_{arm}"].notna())
                        mask &= states[f"score_{arm}"].gt(0.)
                    first = states.loc[mask].groupby("position_id").t.min()
                    np.testing.assert_array_equal(first.reindex(pos.position_id), pos[f"{arm}_review_t"])
                    np.testing.assert_array_equal(first.reindex(pos.position_id).notna(), pos[f"{arm}_nominated"])
                key = (market, frame, phase, "entry_bps_per_session", "", "augmented", "price")
                op_same = (op.augmented_action.eq(op.price_action) &
                           op.augmented_status.ge(p.ENTRY_UNRESOLVED) & op.price_status.ge(p.ENTRY_UNRESOLVED))
                a, b = op.augmented_booked_net, op.price_booked_net
                values = pd.DataFrame({"date_id": op.date_id, "value": (a-b).mask(op_same, 0.),
                                       "missing": ~op_same & (a.isna() | b.isna())})
                entry_delta = mean_contrast(values, dates, key, comparison,
                                            int((a.notna() & op.augmented_status.ge(p.ENTRY_UNRESOLVED)).sum()))
                take = pos[pos.cohort.eq("best_side")]
                key = (market, frame, phase, "held_bps_per_session", "best_side", "full", "fixed")
                a, b = take.full_net, take.fixed_net
                values = pd.DataFrame({"date_id": take.date_id, "value": (a-b).where(take.full_changed_path, 0.),
                                       "missing": take.full_changed_path & (a.isna() | b.isna())})
                held_delta = mean_contrast(values, dates, key, comparison, int(a.notna().sum()))
                assert op.year.max() < 2022 and states.year.max() < 2022 and take.year.max() < 2022
                counts[name][phase] = {"clocks": len(op), "states": len(states), "positions": len(pos),
                                       "entry_contrast": entry_delta, "held_contrast": held_delta}
    return counts


def run():
    for name in ("ENTRY_DESIGN", "ENTRY_LOCK", "EXIT_DESIGN", "EXIT_LOCK", "EVALUATION_LOCK",
                 "SCORING_RUNTIME", "SCORE_SEAL"):
        d.verified(name + ".json")
    saved_sources = d.wave.load(d.ROOT / "SOURCE_BINDINGS.json")
    assert saved_sources == d.source_bindings()
    results = score_readback()
    if (d.ROOT / "DELIVERY.json").exists():
        d.verified("DELIVERY.json")
    fixtures = construct()
    obj = {"status": "PASS", "constructed_fixture_checks": fixtures, "readback": results,
           "recomputed": ["exact scheduled clocks", "all four entry actions and bookings",
                          "identical held cohort entries", "first-issued held action",
                          "primary paired entry and held point effects", "year and maturity constraints"],
           "reserve_begin": "2022-01-01", "reserve_payoffs_read": 0}
    d.save("VERIFICATION.json", obj)
    print("verified", sum(cell["forward"]["clocks"] for cell in results.values()), "development clocks",
          sum(cell["forward"]["positions"] for cell in results.values()), "matched cohort entries")


if __name__ == "__main__":
    run()
