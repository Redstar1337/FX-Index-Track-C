"""Independent cash-flow reconstruction, scheduled-source traces and paired readback."""
import swing_sources as s
import numpy as np
import pandas as pd

K = ["market","clock","horizon","sid"]


def side_px(market, bid, ask, sign, is_open):
    if market in ("EURUSD","GBPUSD"):
        buy = (sign == 1) == is_open
        return np.where(buy,ask,bid)
    return (bid+ask)/2+sign*(.375 if is_open else -.375)


def quote_audit(seams, positions):
    checks = {}
    for market in s.c.source.MARKETS:
        day = seams[(seams.market == market)&(seams.phase=="forward")&seams.increment_bps.notna()].iloc[0]
        pos = positions[(positions.market==market)&(positions.clock==day.clock)&
                        (positions.horizon==day.horizon)&(positions.sid==day.sid)].iloc[0]
        tape = s.c.source.Tape(market)
        minutes = np.array([day.entry_utc,day.cut_utc,day.reopen_utc],dtype=np.int64)
        bid,ask,seen,events = tape.opens(minutes*60_000)
        assert seen.all() and day.review_utc+1 == day.cut_utc and day.cut_utc < day.reopen_utc
        np.testing.assert_allclose(bid,[pos.entry_bid,day.cut_bid,day.reopen_bid],rtol=0,atol=0)
        np.testing.assert_allclose(ask,[pos.entry_ask,day.cut_ask,day.reopen_ask],rtol=0,atol=0)
        checks[market] = {"minutes_utc":[int(v) for v in minutes],
                          "bid":bid.tolist(),"ask":ask.tolist(),
                          "open_ms":[int(i) if np.isfinite(i) else None for i in events],
                          "side":int(day.side),"modeled_index":market not in ("EURUSD","GBPUSD")}
    return checks


def legs(market, entry, final, side, seams, keep):
    fx = market in ("EURUSD","GBPUSD")
    rate = .00005 if fx else 0.
    fee = 0. if fx else (.305 if market=="USTech" else .122)
    signed_flow = -side*entry - rate*entry - fee
    for i, q in enumerate(seams.itertuples(index=False)):
        if not keep[i]:
            x = side_px(market,q.cut_bid,q.cut_ask,side,False)
            y = side_px(market,q.reopen_bid,q.reopen_ask,side,True)
            signed_flow += side*x-rate*x-fee
            signed_flow -= side*y+rate*y+fee
    signed_flow += side*final-rate*final-fee
    return 1e4*signed_flow/entry


def cash_audit(rows, seams):
    p = rows[rows.attempted].set_index(K)
    checks, unknown = {}, 0
    for key, q in seams.groupby(K,sort=False):
        b = p.loc[key]
        market, clock, horizon, _ = key
        assert len(q) == horizon and q.from_session.tolist()[1:] == q.to_session.tolist()[:-1]
        assert q["entry_fit_end_year"].lt(q.entry_year).all()
        assert int(b.elapsed_calendar_nights) == int(q.next_calendar_nights.sum())
        assert not ((~q.known_prior_seam | ~q.seam_calendar) & q.increment_bps.notna()).any()
        assert q.loc[~q.held_observable_at_review,"expected_ml"].isna().all()
        if b.status != "priced":
            unknown += 1
            assert b[["hold_known_bps","flat_known_bps","linear_known_bps","ml_known_bps"]].isna().all()
            continue
        assert q.increment_bps.notna().all() and (q.hours_between_marks>0).all()
        assert (q.review_utc+1==q.cut_utc).all()
        side = int(b.side)
        start = side_px(market,b.entry_bid,b.entry_ask,side,True)
        end = side_px(market,b.terminal_bid,b.terminal_ask,side,False)
        np.testing.assert_allclose([start,end],[b.initial_quote,b.terminal_quote],rtol=0,atol=1e-12)
        for arm,keep in [("hold",np.ones(horizon,bool)),("flat",np.zeros(horizon,bool)),
                         ("linear",q.expected_linear.gt(0.).to_numpy()),("ml",q.expected_ml.gt(0.).to_numpy())]:
            value = legs(market,start,end,side,q,keep)
            np.testing.assert_allclose(value,b[f"{arm}_known_bps"],rtol=1e-8,atol=1e-8)
        name = f"{market}_{clock}_{horizon}"
        checks[name] = checks.get(name,0)+1
    for _,g in rows[rows.attempted].groupby(["market","clock","horizon","phase"]):
        assert (g.decision_utc.to_numpy()[1:] > g.capacity_release_utc.to_numpy()[:-1]).all()
    assert len(p) == sum(checks.values())+unknown
    return checks,unknown


def summary_audit(carry, forecast, csv):
    records=[]
    for (market,period), q in carry[(carry.clock==60)&(carry.horizon==3)].groupby(["market","phase"]):
        expected=csv[(csv.market==market)&(csv.clock==60)&(csv.horizon==3)&(csv.phase==period)&
                     (csv.family=="carry_economics")&(csv.test=="hold")&(csv.base=="flat")].iloc[0]
        delta=(q.hold_known_bps-q.flat_known_bps).where(q.attempted,0)
        np.testing.assert_allclose([delta.mean(),delta.sum()],[expected.gain,expected.known_paired_subtotal_bps],
                                   rtol=1e-11,atol=1e-9)
        assert int(delta.isna().sum()) == int(expected.unresolved_different_attempts)
        records.append((market,period))
    y=forecast[forecast.task.eq("return_3")]
    for (market,clock,period), q in y.groupby(["market","clock","phase"]):
        expected=csv[(csv.market==market)&(csv.clock==clock)&(csv.task=="return_3")&(csv.phase==period)&
                     (csv.family=="swing_forecasts")&(csv.test=="rich")&(csv.base=="simple")&(csv.metric=="mse_bps2")].iloc[0]
        row=(q.label_bps-q.mean_simple)**2-(q.label_bps-q.mean_rich)**2
        assert row.notna().sum()==expected.joint_label_and_prediction_rows
        np.testing.assert_allclose(row.mean(),expected.gain,rtol=1e-11,atol=1e-8)
    return len(records)


def run():
    for name in ("DESIGN","FORECAST_LOCK","EXIT_LOCK","SCORE_SEAL"):
        s.verified(name+".json")
    assert s.c.load(s.ROOT/"SOURCE_BINDINGS.json")==s.bindings()
    trace=s.c.load(s.ROOT/"SOURCE_TRACES.json")
    for obj in trace["reference_sources"].values():
        assert obj["safe_tape"]["latest_decoded_normalized_minute"]<"2022-01-01"
        assert obj["direct_open_and_prefix_traces"] and all(row["prefix_equal"] for row in obj["direct_open_and_prefix_traces"])
    for fit in s.c.load(s.ROOT/"FORECAST_FIT.json"):
        if fit["fit"]=="other_names":
            assert fit["market"] not in fit["donors"] and len(fit["donors"])==2
    for fit in s.c.load(s.ROOT/"EXIT_FIT.json"):
        if fit["rows"]:
            assert fit["last_seam_target_date_id"]<fit["maturity_before"] and fit["earliest_entry_year"]>=2015
    forecast=pd.read_parquet(s.ROOT/"FORECASTS.parquet")
    issued=pd.read_parquet(s.ROOT/"FORECAST_CALLS.parquet")
    k=["market","clock","sid","task"]
    expect=issued.sort_values(k).reset_index(drop=True)
    got=forecast.sort_values(k).reset_index(drop=True)
    pd.testing.assert_frame_equal(expect,got[expect.columns],check_dtype=True)
    assert forecast.year.max()==2021
    us=forecast[forecast.clock.eq(0)&forecast.year.eq(2021)]
    assert len(us) and us.label_bps.isna().all() and us.mean_rich.isna().all()
    pos=pd.read_parquet(s.ROOT/"CARRY_POSITIONS.parquet")
    seam=pd.read_parquet(s.ROOT/"CARRY_SEAMS.parquet")
    positioned,unresolved=cash_audit(pos,seam)
    quotes=quote_audit(seam,pos)
    table=pd.read_csv(s.ROOT/"PAIRED_CONTRASTS.csv")
    n=summary_audit(pos,forecast,table)
    s.save("VERIFICATION.json",{"result":"PASS","forecast_calls_checked":len(issued),"known_matched_positions_recomputed":positioned,
                               "unresolved_attempts_retained":unresolved,"primary_carry_subtotals_checked":n,
                               "exact_open_and_closure_quote_tracers":quotes,"reserve_payoffs_read":0})
    if (s.ROOT/"DELIVERY.json").exists():
        s.verified("DELIVERY.json")
    print("verified",len(issued),"forecast calls",sum(positioned.values()),"costed paths")
