"""Fully reconstruct the dated 30/90-minute marks and one-position policy books."""

from collections import Counter
from datetime import timedelta
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isfinite
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_base import (
    BASE, DATE0, LAST, PACKET, PARENT, bind_sources, day_number, exact_mid, execute, intervals,
    now, read, sha, assert_sha, timestamp_hash, verify_lock, write,
)


HERE = PACKET / "economics"
KEY = ["date_id", "t"]
PATH_KEY = ["date_id", "t", "horizon"]
HORIZONS = (30, 90)
GATES = ("taylor", "ordinary")
VALUES = ("net_bps", "stress_bps", "parent_net_bps", "parent_stress_bps")
MIDPOINT_MATCH = "taylor90_minus_taylor30_identical_entry"
BOOK_MATCH = {
    "taylor90_minus_taylor30_book": ("taylor90", "taylor30"),
    "taylor90_minus_cash_book": ("taylor90", "cash"),
    "taylor90_minus_ordinary90_book": ("taylor90", "ordinary90"),
}


def verify_table(frame, published, key, tolerance=1e-10):
    a, b = (x.sort_values(key).reset_index(drop=True) for x in (frame, published[frame.columns]))
    assert len(a) == len(b)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, atol=tolerance, rtol=0.)


def looks_same(value, reference):
    if isinstance(value, (float, np.floating)):
        return (reference is None and np.isnan(value)) or (
            reference is not None and np.isclose(value, reference, atol=2e-9, rtol=3e-13, equal_nan=True)
        )
    return value == reference


def compare_fields(expected, actual, where):
    for k, value in expected.items():
        assert looks_same(value, actual[k]), (where, k, value, actual[k])


def parent_frame(name, source_hashes, columns, first_year):
    p = PARENT/name
    parquet = pq.ParquetFile(p)
    j = parquet.schema.names.index("date_id")
    if not all(parquet.metadata.row_group(i).column(j).statistics.max <= day_number(LAST) for i in range(parquet.num_row_groups)):
        raise ValueError(f"Input includes dates after the reserve cutoff: {name}")
    assert_sha(p, source_hashes[name])
    return pd.read_parquet(p, columns=columns, filters=[("year", ">=", first_year)], use_threads=False)


def rebuild_calls(source_hashes):
    common = ["date_id", "year", "t", "session_end", "side", "eligible"]
    f = parent_frame("PREFIX.parquet", source_hashes, common+["offset","log_vol","last_source_start_minute"], 2018)
    c = parent_frame("FORECASTS.parquet",source_hashes,common+["C","C_flag"],2018)
    full = f.merge(c,on=common,validate="one_to_one").sort_values("t").reset_index(drop=True)
    assert len(full) == len(f) == len(c) == 69225
    assert full.t.is_unique and full.last_source_start_minute.eq(full.t-1).all()
    assert full.session_end.eq(full.t-full.offset+390).all() and full.t.floordiv(1440).eq(full.date_id).all()
    horizon = full.loc[full.t.add(91)<full.session_end].copy()
    assert horizon.groupby("date_id").offset.apply(lambda a: a.tolist()==list(range(5,300,5))).all()
    horizon["timestamp_hash"] = np.fromiter((timestamp_hash(t) for t in horizon.t),dtype=np.uint64,count=len(horizon))
    assert horizon.timestamp_hash.is_unique
    old_files = read(PARENT/"DELIVERY.json")["files"]
    assert_sha(PARENT/"NOMINATIONS.json", old_files["NOMINATIONS.json"])
    probability, hash_threshold = read(PARENT/"NOMINATIONS.json")["thresholds"]["C"]
    original = horizon.eligible & (horizon.C.gt(probability) | (
        horizon.C.eq(probability) & horizon.timestamp_hash.ge(np.uint64(hash_threshold))))
    assert original.equals(horizon.C_flag)
    horizon["six_bit_eligible"] = horizon.eligible
    horizon["eligible"] = horizon.eligible & horizon.side.ne(0)
    horizon["taylor_flag"] = horizon.eligible & original
    horizon["half_hour"] = (horizon.offset-1)//30
    eval_rows = horizon[horizon.year.ge(2019)].copy()
    eval_rows["ordinary_flag"] = False
    strata = []

    def pair(v, h):
        return float(v) if isfinite(v) else -np.inf, int(h)

    for year in (2019, 2020, 2021):
        prior = horizon.loc[horizon.eligible & horizon.year.lt(year)]
        for side in (-1, 1):
            same = prior.loc[prior.side.eq(side)]
            for half_hour in range(10):
                within = same.loc[same.half_hour.eq(half_hour)]
                ref, kind = (within, "stratum") if len(within) else (same, "side") if len(same) else (prior, "pooled")
                chosen = eval_rows.loc[eval_rows.eligible & eval_rows.year.eq(year) &
                                       eval_rows.side.eq(side) & eval_rows.half_hour.eq(half_hour)]
                active = int(ref.taylor_flag.sum())
                border = (None, None)
                if active == 0:
                    keep = [False]*len(chosen)
                    mode = "none"
                elif active == len(ref):
                    keep = [True]*len(chosen)
                    mode = "all"
                else:
                    rank = sorted((pair(v,h) for v,h in zip(ref.log_vol,ref.timestamp_hash, strict=True)), reverse=True)
                    border = rank[active-1]
                    assert sum(x>=border for x in rank) == active
                    keep = [pair(v,h)>=border for v,h in zip(chosen.log_vol,chosen.timestamp_hash,strict=True)]
                    mode = "cutoff"
                eval_rows.loc[chosen.index,"ordinary_flag"] = keep
                overlap = int(np.count_nonzero(chosen.taylor_flag.to_numpy() & np.asarray(keep, dtype=bool)))
                vol, key = border
                strata.append({"year":year,"side":side,"half_hour":half_hour,"reference":kind,"reference_eligible":len(ref),
                               "reference_taylor":active,"mode":mode,"score_cutoff":vol if (vol is not None and isfinite(vol)) else None,
                               "cutoff_vol_is_nonfinite":vol == -np.inf,"timestamp_hash_cutoff": key,
                               "forward_eligible":len(chosen),"forward_taylor":int(chosen.taylor_flag.sum()),
                               "forward_ordinary":sum(keep),"forward_overlap":overlap,
                               "forward_only_taylor":int(chosen.taylor_flag.sum())-overlap,"forward_only_ordinary":sum(keep)-overlap})
    published = pd.read_parquet(HERE/"ECON_CALLS.parquet")
    verify_table(eval_rows[published.columns], published, KEY, 0.)
    assert list(eval_rows.timestamp_hash) == list(published.timestamp_hash)
    assert strata == read(HERE/"GATE_ACTIVITY.json")["gate_strata"]
    return eval_rows[published.columns].reset_index(drop=True), strata


def admitted_pair(candles):
    b, a = candles
    if b is None or a is None or a.open < b.open or a.close < b.close:
        return (np.nan,np.nan)
    return b.open,a.open


def read_endpoints(calls):
    sealed = BASE/"AUDIT_SEAL.json"
    assert_sha(sealed,"d4d06a81e6b0a73e33a1fe77b434306b26a37eaeeb9eb078b8bb659b8cb8ff62")
    decoder = BASE/"audit_core.py"
    assert_sha(decoder, read(sealed)["files"][decoder.name])
    spec = spec_from_file_location("prior_independent_dated_cache", decoder)
    cache = module_from_spec(spec)
    sys.modules[spec.name] = cache
    spec.loader.exec_module(cache)
    tape = cache.OriginalDayCache([2019,2020,2021])
    upstream = read(PARENT/"ASOF_DAY_BINDINGS.json")
    marks, raw_days = {}, {}
    for date_id, rows in calls.groupby("date_id",sort=True):
        day = DATE0+timedelta(days=int(date_id))
        if not 2019<=day.year<=2021 or day>LAST:
            raise ValueError("Unexpected quote source date")
        stamp, readings = tape.day(day.isoformat())
        assert stamp == int(date_id)*1440
        root = f"{day.year}/{day.month-1:02d}/{day.day:02d}"
        hashes = [tape.opened.get(f"{root}/{s}_candles_min_1.bi5") for s in ("BID","ASK")]
        assert hashes == upstream[day.isoformat()]
        raw_days[day.isoformat()] = hashes
        for row in rows.itertuples(index=False):
            assert row.t+91<row.session_end<=stamp+1440
            marks[int(row.t)] = {delta: admitted_pair(readings[int(row.t)+delta-stamp]) for delta in (1,31,91)}
    return marks, raw_days, len(tape.opened)


def available(q):
    return 0<q[0]<q[1] and isfinite(q[1])


def mark_rows(calls, raw, published):
    rows = []
    for r in calls.loc[calls.taylor_flag | calls.ordinary_flag].itertuples(index=False):
        entry = raw[r.t][1]
        ev = available(entry)
        for h in HORIZONS:
            out = raw[r.t][h+1]
            xv = available(out)
            status = "entry_unknown" if not ev else "exit_unknown" if not xv else "priced"
            selected_entry = entry[r.side==1] if ev else np.nan
            selected_exit = out[r.side==-1] if xv else np.nan
            quote = {"date_id":r.date_id,"t":r.t,"year":r.year,"offset":r.offset,"half_hour":r.half_hour,
                     "side":r.side,"taylor_flag":r.taylor_flag,"ordinary_flag":r.ordinary_flag,"horizon":h,
                     "entry_t":r.t+1,"exit_t":r.t+h+1,"entry_bid":entry[0],"entry_ask":entry[1],
                     "exit_bid":out[0],"exit_ask":out[1],"entry_valid":ev,"exit_valid":xv,"status":status,
                     "entry_price":selected_entry,"exit_price":selected_exit}
            pair = execute(entry if ev else None,out if xv else None,r.side)
            if pair:
                mid = execute(entry,out,r.side,True)
                scale = 10000/selected_entry
                quote.update(gross_bps=pair["gross_bps"],spread_bps=pair["gross_bps"]-pair["sided_bps"],
                             commission_bps=.61*scale,net_bps=pair["net_bps"],stress_bps=pair["stress_bps"],
                             stress_roundtrip_extra_bps=2500/(selected_entry+r.side*.125),
                             parent_gross_bps=mid["gross_bps"],parent_spread_bps=7500/mid["entry"],
                             parent_commission_bps=6100/mid["entry"],parent_net_bps=mid["net_bps"],
                             parent_stress_bps=mid["stress_bps"])
            rows.append(quote)
    rebuilt = pd.DataFrame(rows)[published.columns]
    assert not rebuilt.duplicated(PATH_KEY).any()
    verify_table(rebuilt,published,PATH_KEY,2e-10)
    quote_cols = ["entry_bid","entry_ask","exit_bid","exit_ask"]
    np.testing.assert_array_equal(rebuilt.sort_values(PATH_KEY)[quote_cols], published.sort_values(PATH_KEY)[quote_cols])
    return rebuilt


def replay_books(calls, marks):
    row_lookup = {(int(x["t"]), x["horizon"]):x for x in marks.to_dict("records")}
    daily, orders = [], []
    policies = [(g,h,f"{g}{h}") for g in GATES for h in HORIZONS]+[("cash",0,"cash")]
    for date_id, sequence in calls.groupby("date_id",sort=True):
        sid = int(sequence.session_end.iloc[0])
        year = int(sequence.year.iloc[0])
        for gate, h, name in policies:
            count = Counter({k:0 for k in ("signals","blocked_position","blocked_unknown","priced","entry_unknown","exit_unknown")})
            last, unresolved = -1, False
            paid = {k:[] for k in VALUES}
            for tick in sequence.itertuples(index=False):
                if gate=="cash" or not getattr(tick,f"{gate}_flag"):
                    continue
                count["signals"] += 1
                if unresolved:
                    count["blocked_unknown"] += 1
                elif tick.t<=last:
                    count["blocked_position"] += 1
                else:
                    row = row_lookup[tick.t,h]
                    state = row["status"]
                    count[state] += 1
                    unresolved = state!="priced"
                    last = sid-1 if unresolved else row["exit_t"]
                    orders.append({**row,"policy":name,"release_t":last})
                    if not unresolved:
                        for k in VALUES:
                            paid[k].append(row[k])
            eligible = int(sequence.eligible.sum())
            unknown = count["entry_unknown"]+count["exit_unknown"]
            known = {f"known_{k}":sum(paid[k]) for k in VALUES}
            values = {k:(known[f"known_{k}"] if not unknown else np.nan) for k in VALUES}
            daily.append({"date_id":date_id,"year":year,"session_end":sid,"scheduled":len(sequence),"eligible":eligible,
                          **count,"unknown":unknown,"accepted":count["priced"]+unknown,"eligible_passes":eligible-count["signals"],
                          **known,**values,"policy":name})
    return pd.DataFrame(daily),pd.DataFrame(orders)


def paired_holds(calls, marks):
    by_date = calls[["date_id","year"]].drop_duplicates().set_index("date_id")
    daily = []
    for tag in GATES:
        chosen = marks[marks[f"{tag}_flag"]].set_index(["date_id","t","horizon"]).sort_index()
        a, b = [chosen.xs(h,level="horizon") for h in HORIZONS]
        assert a.index.equals(b.index)
        np.testing.assert_array_equal(a[["side","entry_bid","entry_ask","entry_t"]],b[["side","entry_bid","entry_ask","entry_t"]])
        joint = a.status.eq("priced") & b.status.eq("priced")
        day_group = a.index.get_level_values("date_id")
        d = by_date.assign(flags=a.status.groupby(day_group).size(),priced30=a.status.eq("priced").groupby(day_group).sum(),
                           priced90=b.status.eq("priced").groupby(day_group).sum(),both_priced=joint.groupby(day_group).sum())
        counts = ["flags","priced30","priced90","both_priced"]
        d[counts] = d[counts].fillna(0).astype(int)
        d["unresolved_pairs"] = d["flags"]-d.both_priced
        for k in VALUES:
            gains = (b[k]-a[k]).groupby(day_group)
            d[f"gain_{k}"] = gains.mean()
            d[f"known_equal_flag_{k}"] = gains.sum()/d["flags"].replace(0,np.nan)
        daily.append(d.assign(gate=tag).reset_index())
    return pd.concat(daily,ignore_index=True)


def mean(a):
    usable = a.dropna()
    return float(usable.mean()) if len(usable) else None


def check_summaries(days, orders, pairs, report):
    audit_count = 0
    for period, table in report["periods"].items():
        selection = days if period=="pooled" else days[days.year.eq(int(period))]
        for policy, d in selection.groupby("policy"):
            fills = orders.loc[orders.policy.eq(policy) & orders.date_id.isin(d.date_id) & orders.status.eq("priced")]
            incomplete = d.unknown.gt(0)
            reference = table["books"][policy]
            coverage = {"scheduled_sessions":len(d),"complete_sessions":int((~incomplete).sum()),
                        "unresolved_date_ids":d.loc[incomplete,"date_id"].tolist(),"sessions_without_orders":int(d.accepted.eq(0).sum()),
                        "priced_trade_sessions":fills.date_id.nunique(),"priced_long_trades":int(fills.side.eq(1).sum()),
                        "priced_short_trades":int(fills.side.eq(-1).sum()),"priced_holding_minutes":int((fills.exit_t-fills.entry_t).sum())}
            compare_fields(coverage,reference,(period,policy))
            compare_fields({k:int(d[k].sum()) for k in reference["counts"]},reference["counts"],(period,policy))
            compare_fields({k:mean(fills[k]) for k in reference["cost_and_gross_bps_per_priced_trade"]},
                           reference["cost_and_gross_bps_per_priced_trade"],(period,policy))
            for k in VALUES:
                subtotal = float(d[f"known_{k}"].sum())
                wins, losses = fills.loc[fills[k].gt(0),k], -fills.loc[fills[k].lt(0),k]
                expected = {"full_schedule_mean_bps":mean(d[k]) if not incomplete.any() else None,
                            "complete_session_mean_bps":mean(d[k]),"full_schedule_known_subtotal_bps":subtotal,
                            "mean_missing_bps_per_unresolved_date_to_breakeven":-subtotal/int(incomplete.sum()) if incomplete.any() else None,
                            "wins":len(wins),"losses":len(losses),"scratches":int(fills[k].eq(0).sum()),
                            "net_hit_rate":len(wins)/len(fills) if len(fills) else None,"net_bps_per_priced_trade":mean(fills[k]),
                            "average_net_win_bps":mean(wins),"absolute_average_net_loss_bps":mean(losses),
                            "payoff_ratio":float(wins.mean()/losses.mean()) if len(wins) and len(losses) else None,
                            "profit_factor":float(wins.sum()/losses.sum()) if len(losses) else None}
                compare_fields(expected,reference[k],(period,policy,k))
                audit_count+=len(expected)
        paired = pairs if period=="pooled" else pairs[pairs.year.eq(int(period))]
        for gate, d in paired.groupby("gate"):
            tab = table["identical_fill"][gate]
            issued = d["flags"].gt(0)
            missing = d.unresolved_pairs.gt(0)
            weight = float((d.loc[issued,"unresolved_pairs"]/d.loc[issued,"flags"]).sum())
            measures = {"scheduled_sessions":len(d),"flagged_sessions":int(issued.sum()),"sessions_with_priced_pairs":int(d.both_priced.gt(0).sum()),
                        "unresolved_date_ids":d.loc[missing,"date_id"].tolist(),"flags":int(d["flags"].sum()),"priced_30":int(d.priced30.sum()),
                        "priced_90":int(d.priced90.sum()),"priced_pairs":int(d.both_priced.sum()),"unknown_pairs":int(d.unresolved_pairs.sum()),
                        "unresolved_equal_flag_weight":weight}
            compare_fields(measures,tab,(period,gate))
            for k in VALUES:
                gain = d[f"gain_{k}"]
                net = float(d[f"known_equal_flag_{k}"].sum())
                measures = {"equal_session_mean_on_dates_with_priced_pairs":mean(gain),"positive_dates":int(gain.gt(0).sum()),
                            "negative_dates":int(gain.lt(0).sum()),"zero_gain_dates":int(gain.eq(0).sum()),
                            "all_flagged_dates_mean":net/int(issued.sum()) if issued.any() and not weight else None,
                            "known_equal_flag_weighted_subtotal_bps":net,
                            "mean_missing_matched_pair_gain_bps_to_breakeven":-net/weight if weight else None}
                compare_fields(measures,tab[k],(period,gate,k))
                audit_count+=len(measures)
    return audit_count


def check_intervals(sessions, matched, evidence):
    out = {}
    for k in VALUES:
        book = sessions.pivot(index="date_id",columns="policy",values=k)
        known = sessions.pivot(index="date_id",columns="policy",values=f"known_{k}")
        m = matched[matched.gate.eq("taylor")].set_index("date_id")
        streams = {MIDPOINT_MATCH:m[f"gain_{k}"],**{tag:book[a]-book[b] for tag,(a,b) in BOOK_MATCH.items()}}
        bands = intervals(streams)
        for tag, replay in bands.items():
            if tag==MIDPOINT_MATCH:
                unresolved = m.index[m.unresolved_pairs.gt(0)].tolist()
                replay.update(flagged_sessions=int(m["flags"].gt(0).sum()),priced_pairs=int(m.both_priced.sum()),
                              unknown_pairs=int(m.unresolved_pairs.sum()),unresolved_date_ids=unresolved)
            else:
                a,b = BOOK_MATCH[tag]
                unresolved = book.index[streams[tag].isna()].tolist()
                subtotal = float((known[a]-known[b]).sum())
                replay.update(scheduled_sessions=len(book),paired_complete_sessions=len(book)-len(unresolved),
                              unresolved_date_ids=unresolved,full_schedule_known_delta_subtotal_bps=subtotal,
                              all_scheduled_mean_delta_bps=mean(streams[tag]) if not unresolved else None,
                              mean_unresolved_delta_residual_bps_to_breakeven=-subtotal/len(unresolved) if unresolved else None)
            compare_fields(replay,evidence["families"][k][tag],(k,tag))
        out[k]=bands
    checks={"positive_joint_normal_lower_limits":all(v["low"]>0 for v in out["net_bps"].values()),
            "positive_stress_point_gains":all(v["mean"]>0 for v in out["stress_bps"].values()),
            "primary_payoffs_resolved":not any(v["unresolved_date_ids"] for v in out["net_bps"].values())}
    gate={"pass":all(checks.values()),**checks}
    assert gate==evidence["holding_time_numeric_gate"]
    return out,gate


def main():
    bind_sources()
    meth = verify_lock(HERE/"ECON_METHOD_LOCK.json")
    calls_lock = verify_lock(HERE/"ECON_CALL_LOCK.json")
    final = verify_lock(HERE/"ECON_RESULTS_LOCK.json")
    assert meth["utc"] < calls_lock["utc"] < final["utc"]
    assert calls_lock["files"]["economics/ECON_METHOD_LOCK.json"] == sha(HERE/"ECON_METHOD_LOCK.json")
    assert final["files"]["economics/ECON_CALL_LOCK.json"] == sha(HERE/"ECON_CALL_LOCK.json")
    assert meth["settlement_or_payoff_bodies_read"] == calls_lock["new_returns_read"] == final["reserve_price_bodies_opened"] == 0
    sources = meth["sources"]["parent_files"]
    calls, strata = rebuild_calls(sources)
    marks, raw_days, raw_files = read_endpoints(calls)
    source = read(HERE/"SOURCE_READBACK.json")
    assert raw_days==source["raw_bid_ask_sha256"]
    reference = parent_frame("FORWARD_LABELS.parquet",sources,[*KEY,"mid_entry","mid_exit"],2019)
    joined = calls[KEY].merge(reference,on=KEY,validate="one_to_one")
    for k,d in (("mid_entry",1),("mid_exit",31)):
        values=[exact_mid(marks[t][d]) if available(marks[t][d]) else np.nan for t in joined.t]
        np.testing.assert_array_equal(values,joined[k])
    table = mark_rows(calls,marks,pd.read_parquet(HERE/"ECON_MARKS.parquet"))
    sessions, orders = replay_books(calls,table)
    same = paired_holds(calls,table)
    verify_table(sessions,pd.read_parquet(HERE/"BOOK_SESSIONS.parquet"),["date_id","policy"],2e-9)
    verify_table(orders,pd.read_parquet(HERE/"BOOK_ORDERS.parquet"),["t","policy"])
    verify_table(same,pd.read_parquet(HERE/"MATCHED_SESSIONS.parquet"),["date_id","gate"],2e-9)
    old = parent_frame("ORDERS.parquet",sources,[*KEY,"arm","side","release_t","status","net","stress"],2019)
    old = old.loc[old.arm.eq("C") & old.t.isin(calls.t)].rename(columns={"net":"parent_net_bps","stress":"parent_stress_bps"})
    actual = orders.loc[orders.policy.eq("taylor30"),[k for k in old.columns if k!="arm"]]
    verify_table(actual,old,KEY,1e-10)
    report = read(HERE/"ECONOMICS.json")
    checks = check_summaries(sessions,orders,same,report)
    families, gate = check_intervals(sessions,same,report)
    verified = {"call_rows":len(calls),"threshold_strata":len(strata),"raw_dates":len(raw_days),"raw_bid_ask_files":raw_files,
                "exact_opening_slot_requests":3*len(calls),"legacy_midpoint_clocks":len(joined),
                "legacy_midpoint_accepted_orders":len(actual),"horizon_mark_rows":len(table),"book_order_rows":len(orders),
                "book_sessions":len(sessions),"matched_session_rows":len(same),"metrics_checked":checks}
    result={"utc":now(),"rechecked":verified,"shared_call_kept_for_both_holds":True,"families":families,
            "holding_time_gate":gate,"protected_2022_and_later_price_files_opened":0,
            "artifact_digests":{k:sha(HERE/k) for k in ("ECON_METHOD_LOCK.json","ECON_CALL_LOCK.json","ECON_RESULTS_LOCK.json")}}
    write("HOLD_READBACK.json",result)
    print(json.dumps({"verified":verified,"holding_gate":gate,"registered_normal":families["net_bps"]},indent=2))


if __name__=="__main__":
    main()
