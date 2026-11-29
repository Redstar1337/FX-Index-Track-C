"""Exact crossed boundary cash flows and earlier-only choices on common positions."""
import swing_models as m
import swing_sources as s
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

KEY = ["market", "clock", "horizon", "sid"]
STATES = ["side", "horizon", "marked_net", "elapsed_calendar_nights", "remaining_calendar_nights",
          "next_calendar_nights", "entry_score", "entry_mark_vol"]
STATE_COLUMNS = {"linear": STATES + s.FEATURES_PRICE, "ml": STATES + s.FEATURES_MARKET}
ARMS = ("hold", "flat", "linear", "ml")


def market_cross(market, bid, ask, side, enter):
    if not np.isfinite([bid,ask]).all():
        return np.nan
    sgn = side if enter else -side
    if market in s.c.source.FX:
        return ask if sgn == 1 else bid
    return (bid+ask)/2 + .375*sgn


def crossing_fees(x, y, rate, fee):
    return rate*(x+y) + 2*fee


def closure(market, first, second, side, entry):
    _inc, _, rate, fee = s.c.source.numbers(market)
    leave = market_cross(market, first.close_bid, first.close_ask, side, False)
    reopen = market_cross(market,second.open_bid,second.open_ask,side,True)
    if not np.isfinite([leave,reopen,entry]).all():
        return leave,reopen,np.nan,np.nan,np.nan
    gap = 1e4*side*(second.open_px-first.close_px)/entry
    spread_fees = 1e4*(side*(reopen-leave)+crossing_fees(leave,reopen,rate,fee))/entry-gap
    return leave,reopen,gap+spread_fees,gap,spread_fees


def forward_side_calls(predictions):
    x = predictions[(predictions.clock.ne(0)) & predictions.task.str.startswith("return_") & predictions.year.ge(2018)]
    x = x[KEY+["year","date_id","maturity_date_id","mean_rich"]].copy()
    x["entry_fit_end_year"] = 2016
    return x


def reserve_market(predictions, refs, phase):
    rows, states = [], []
    for market,(axis,days,reviews) in refs.items():
        _, _, rate, fee = s.c.source.numbers(market)
        d = list(days.itertuples(index=False))
        review = list(reviews.to_dict(orient="records"))
        origin = axis.set_index(["clock","sid"])
        observed_terminal = np.flatnonzero(days.close_px.notna())
        source = predictions[predictions.market.eq(market)]
        for (clock,h), sub in source.groupby(["clock","horizon"]):
            occupancy = -1
            oldyear = -1
            history_vol = axis.loc[(axis.clock==clock)&axis.date_id.lt(s.c.cutoff(2016)),"vol20"].median()
            for plan in sub.sort_values("sid").itertuples(index=False):
                i = int(plan.sid)
                cur, end = d[i], i+h
                if phase == "earlier" and oldyear != plan.year:
                    occupancy = -1
                    oldyear = plan.year
                entry_row = origin.loc[(clock,i)]
                row = {**{n:getattr(plan,n) for n in KEY}, "date_id": int(cur.date_id), "year": int(cur.year),
                       "session": cur.session, "decision_utc": int(entry_row.decision_utc), "attempted": False,
                       "entry_fit_end_year": int(plan.entry_fit_end_year), "side": 0, "entry_score": plan.mean_rich,
                       "origin_calendar_status": cur.calendar_status,
                       "regular_fomc_origin": bool(cur.fomc),
                       "volatility_regime": ("unobserved" if pd.isna(entry_row.vol20)
                                             else ("high" if entry_row.vol20>history_vol else "normal"))}
                rows.append(row)
                if not entry_row.has_clock:
                    row["status"] = "no_clock"
                    continue
                if not cur.admitted:
                    row["status"] = "unsupported_origin_calendar"
                    continue
                if end >= len(d) or (phase == "earlier" and d[end].date_id >= s.c.cutoff(plan.year)):
                    row["status"] = "outside_maturity_window"
                    continue
                if not np.isfinite(plan.mean_rich) or plan.mean_rich == 0.:
                    row["status"] = "no_call"
                    continue
                if entry_row.decision_utc <= occupancy:
                    row["status"] = "position_reserved"
                    continue
                side = 1 if plan.mean_rich > 0 else -1
                entry = market_cross(market,entry_row.entry_bid,entry_row.entry_ask, side, True)
                terminal = market_cross(market,d[end].close_bid,d[end].close_ask,side,False)
                candidates = observed_terminal[observed_terminal>=end]
                occupancy = int(d[candidates[0]].flatten_minute) if len(candidates) else np.iinfo(np.int64).max
                initial_terminal = 1e4*(side*(terminal-entry)-crossing_fees(entry,terminal,rate,fee))/entry
                nights = int(d[end].date_id-cur.date_id)
                row.update({"attempted": True, "side": side, "initial_quote": entry, "terminal_quote": terminal,
                            "planned_terminal_sid": end, "terminal_session": d[end].session,
                            "terminal_utc": int(d[end].flatten_minute), "capacity_release_utc": occupancy,
                            "elapsed_calendar_nights": nights, "initial_to_terminal_bps": initial_terminal,
                            "at_least_one_fomc_session": any(z.fomc for z in d[i:end+1]),
                            "last_seen_open_utc": int(cur.open_minute),
                            "entry_bid": float(entry_row.entry_bid), "entry_ask": float(entry_row.entry_ask),
                            "terminal_bid": float(d[end].close_bid), "terminal_ask": float(d[end].close_ask)})
                blocked_path = not np.isfinite(entry)
                any_gap, any_calendar, complete = False, False, True
                for j in range(i,end):
                    first, second = d[j], d[j+1]
                    before = review[j]
                    seam_calendar = bool(first.admitted and second.admitted)
                    prior_bridge_uncertain = blocked_path
                    review_seen = bool(first.admitted and np.isfinite(before["spot"]) and not prior_bridge_uncertain)
                    from_mid = before["spot"]
                    spread = from_mid*before["observed_spread"]/2e4 if market in s.c.source.FX else .375
                    mark = from_mid-side*spread
                    marked_net = 1e4*(side*(mark-entry)-crossing_fees(mark,entry,rate,fee))/entry if review_seen else np.nan
                    leave,reopen,increment,gap,spread_fees = closure(market,first,second,side,entry)
                    if not seam_calendar or prior_bridge_uncertain:
                        increment,gap,spread_fees = np.nan,np.nan,np.nan
                    blocked_path |= not np.isfinite(increment)
                    any_calendar |= not seam_calendar
                    any_gap |= seam_calendar and not prior_bridge_uncertain and not np.isfinite(increment)
                    complete &= np.isfinite(increment)
                    states.append({
                        **{key:row[key] for key in KEY},
                        **{name:before[name] for name in s.FEATURES_MARKET},
                        "year": int(first.year), "entry_year": int(cur.year), "entry_date_id": int(cur.date_id),
                        "date_id": int(first.date_id), "next_date_id": int(second.date_id),
                        "from_session": first.session, "to_session": second.session, "entry_fit_end_year": int(plan.entry_fit_end_year),
                        "side": side, "held_observable_at_review": review_seen, "known_prior_seam": not prior_bridge_uncertain,
                        "seam_calendar": seam_calendar, "volatility_regime":row["volatility_regime"],
                        "scheduled_fomc_seam":bool(first.fomc or second.fomc),
                        "entry": entry, "exit_now": leave, "reopen": reopen, "marked_net": marked_net,
                        "cut_bid": first.close_bid, "cut_ask": first.close_ask,
                        "reopen_bid": second.open_bid, "reopen_ask": second.open_ask,
                        "entry_score": plan.mean_rich, "entry_mark_vol": float(entry_row.vol20),
                        "entry_utc": int(entry_row.decision_utc)+1, "review_utc": int(before["decision_utc"]),
                        "cut_utc": int(first.flatten_minute), "reopen_utc": int(second.open_minute),
                        "elapsed_calendar_nights": int(first.date_id-cur.date_id),
                        "remaining_calendar_nights": int(d[end].date_id-first.date_id),
                        "next_calendar_nights": int(second.date_id-first.date_id),
                        "hours_between_marks": (second.open_minute-first.flatten_minute)/60.,
                        "increment_bps": increment, "signed_mid_gap_bps": gap, "avoided_spread_and_fee_bps": spread_fees,
                    })
                if not np.isfinite(entry):
                    status = "missing_entry_open"
                elif any_calendar:
                    status = "uncertain_intervening_calendar"
                elif any_gap:
                    status = "missing_seam_quote"
                elif not np.isfinite(terminal):
                    status = "missing_terminal_quote"
                elif not complete:
                    status = "unresolved_prior_path"
                else:
                    status = "priced"
                row["status"] = status
    b, st = pd.DataFrame(rows),pd.DataFrame(states)
    assert not b.duplicated(KEY).any()
    assert len(st) == b.loc[b.attempted,"horizon"].sum()
    assert (st.entry_fit_end_year < st.entry_year).all()
    return b,st


def train_state(states, fit_end, arm):
    cols = STATE_COLUMNS[arm]
    before = s.c.cutoff(fit_end)
    q = states[(states.next_date_id<before)&states.held_observable_at_review&states.increment_bps.notna()]
    note = {"rows":len(q), "dates":int(q.date_id.nunique()), "fields":cols, "maturity_before":int(before),
            "earliest_entry_year": int(q.entry_year.min()) if len(q) else None,
            "latest_entry_year": int(q.entry_year.max()) if len(q) else None,
            "last_seam_target_date_id":int(q.next_date_id.max()) if len(q) else None,
            "feature_counts":{item:int(q[item].notna().sum()) for item in cols}}
    if len(q)<m.MIN_FIT:
        return None,note
    target = q.increment_bps.to_numpy()
    weights = s.c.weights(q.date_id)
    x = q[cols].to_numpy(float)
    if arm == "linear":
        return m.lin("mean").fit(x,target,ridge__sample_weight=weights),note
    return HistGradientBoostingRegressor(**m.PARAMS).fit(x,target,sample_weight=weights),note


def fit_held(states):
    models, notes = {}, []
    for (market, clock), q in states.groupby(["market","clock"]):
        for fit_end in (2016,2017):
            for arm in STATE_COLUMNS:
                obj, note = train_state(q,fit_end,arm)
                models[(market,clock,fit_end,arm)] = obj
                notes.append({"market":market,"clock":int(clock),"year":fit_end,"arm":arm,**note})
    return models,notes


def grade_book(positions, states, models, phase):
    states = states.copy()
    fit_end = 2016 if phase == "gate" else 2017
    for arm, cols in STATE_COLUMNS.items():
        states[f"expected_{arm}"] = np.nan
        for (market, clock), q in states.groupby(["market","clock"]):
            seen = q[q.held_observable_at_review]
            model = models[(market,clock,fit_end,arm)]
            if len(seen) and model is not None:
                x = seen[cols].to_numpy(float)
                states.loc[seen.index,f"expected_{arm}"] = model.predict(x)
        states[f"hold_{arm}"] = states[f"expected_{arm}"].gt(0.)
    # Missing endpoints or a missing seam leave each terminal payoff unresolved.
    table = states.assign(
        flat_paid=states.increment_bps,
        linear_paid=states.increment_bps.where(~states.hold_linear,0.),
        ml_paid=states.increment_bps.where(~states.hold_ml,0.),
        linear_nights=states.next_calendar_nights.where(states.hold_linear,0),
        ml_nights=states.next_calendar_nights.where(states.hold_ml,0))
    sums = table.groupby(KEY).agg(
        {"flat_paid":"sum","linear_paid":"sum","ml_paid":"sum","linear_nights":"sum","ml_nights":"sum",
         "signed_mid_gap_bps":"sum","avoided_spread_and_fee_bps":"sum","hours_between_marks":"sum",
         "next_calendar_nights":"sum","seam_calendar":"sum"}).reset_index()
    b = positions.merge(sums,on=KEY,how="left",validate="one_to_one")
    trusted = b.status.eq("priced")
    b["hold_known_bps"] = b.initial_to_terminal_bps.where(trusted)
    for arm in ARMS[1:]:
        b[f"{arm}_known_bps"] = (b.hold_known_bps-b[f"{arm}_paid"]).where(trusted)
    assert np.all(b.loc[trusted,"elapsed_calendar_nights"]==b.loc[trusted,"next_calendar_nights"])
    b["phase"], states["phase"] = phase,phase
    return b,states
