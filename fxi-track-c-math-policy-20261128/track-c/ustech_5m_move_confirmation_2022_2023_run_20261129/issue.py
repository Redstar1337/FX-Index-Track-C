"""Reconstruct from source, demonstrate historical parity, then issue once."""
from datetime import date
import sys
import numpy as np
import pandas as pd
from basis import (ROOT, MODEL, PRE, digest, read, seal, verify, csv_file, parquet_file)
from source import (bindings,days_between,source_days,assemble,FEATURES,METHODS,freeze,models,forecast,FIRST,PARITY_END,original)


def compare(a,b,fields):
    if len(a)!=len(b) or not np.array_equal(a.t,b.t):
        raise ValueError("Comparison times differ")
    out = {}
    for k in fields:
        x,y = a[k].to_numpy(dtype=float), b[k].to_numpy(dtype=float)
        assert np.array_equal(np.isfinite(x),np.isfinite(y)), (k,"support")
        m = np.isfinite(x)
        delta = float(np.max(np.abs(x[m]-y[m]))) if m.any() else 0.0
        # The historical source was serialized to float32 for native indicators.
        # All predictors and all issued probabilities must reproduce numerically.
        if delta>1e-12:
            raise ValueError((k,"overlap difference",delta))
        out[k] = {"finite":int(m.sum()),"missing":int((~m).sum()),"max_abs_difference":delta}
    return out


def parity():
    frozen, bindings_record = bindings()
    roster = pd.read_csv(ROOT/"HISTORICAL_ROSTER.csv")
    prices, raw = source_days(days_between(FIRST,PARITY_END),"parity")
    pref = assemble(prices,roster,"2021-01-01","2021-12-20")
    old = pd.read_parquet(MODEL/"PREFIX_USTech.parquet",filters=[("frame","==",5),("year","==",2021)],
                          columns=["t","feature_supported","archived_clock_seen",*FEATURES],use_threads=False).sort_values("t")
    info = compare(pref, old, ["feature_supported","archived_clock_seen",*FEATURES])
    fitted,converged = models()
    calls = forecast(pref,frozen,fitted,converged)
    prev = pd.read_parquet(freeze.SOLVER/"FORECASTS.parquet",
               columns=["t","feature_supported","converged_additive_p0","converged_additive_p2","best_single_p0","best_single_p2"],
               filters=[("market","==","USTech"),("frame","==",5),("scope","==","stocked"),
                        ("t",">=",int(pref.t.min())),("t","<=",int(pref.t.max()))],use_threads=False)
    prev = prev[prev.feature_supported].sort_values("t").assign(
                additive=lambda f:f.converged_additive_p0+f.converged_additive_p2,
                price_vol=lambda f:f.best_single_p0+f.best_single_p2)
    # Compare the simple benchmark independently on old stored features.
    original_prefix = freeze.stage_prefix("forward")
    original_prefix = original_prefix[original_prefix.year.eq(2021)&original_prefix.feature_supported]
    prev["simple"] = np.array(frozen["simple_reference"]["cell_rates"])[
        freeze.cells(original_prefix, frozen["simple_reference"]["volatility30_quartiles"])]
    call_parity = compare(calls,prev,METHODS)
    prefix_checks = []
    # Physically truncate the quote stream before these specific old decision clocks.
    for day,offset in [("2021-01-04",5),("2021-03-15",35),("2021-11-08",170),("2021-12-20",355)]:
        dawn=int(roster.loc[roster.session.eq(day),"ny_start"].iloc[0])
        t=dawn+offset
        partial=assemble(prices,roster,day,day,stop_at=t)
        expected=pref[(pref.date==day)&(pref.t<=t)]
        tests=compare(partial,expected,["feature_supported","archived_clock_seen",*FEATURES])
        prefix_checks.append({"day":day,"stop_minute":t,"clocks":len(partial),"fields_compared":len(tests)})
    csv_file("PARITY_DAILY_SOURCES.csv",raw)
    seek = ["source.py","issue.py","ROSTER_LOCK.json","PARITY_DAILY_SOURCES.csv"]
    seal("PARITY_LOCK.json",seek,days=int(pref.date_id.nunique()),scheduled=len(pref),issued=len(calls),
         window=["2021-01-01","2021-12-20"],original_files=bindings_record,
         field_parity=info,probability_parity=call_parity,physical_truncation_checks=prefix_checks,
         confirmation_quote_payloads_read=0,confirmation_labels_computed=0)
    print("PARITY",len(pref),len(calls),len(info),max(v["max_abs_difference"] for v in info.values()),flush=True)


def issue():
    verify("PARITY_LOCK.json")
    verify("SCORE_SPEC_LOCK.json")
    frozen, _ = bindings()
    full = pd.read_csv(ROOT/"CONFIRMATION_ROSTER.csv")
    prior = pd.read_csv(ROOT/"HISTORICAL_ROSTER.csv")
    warm = prior[prior.session>="2021-10-01"]
    roster = pd.concat([warm,full],ignore_index=True)
    last = full[full.clock_supported].iloc[-1]
    cut = int(last.ny_start+355)
    prices,raw = source_days(days_between(date(2021,10,1),date(2023,12,30)),"issue")
    pref = assemble(prices,roster,"2022-01-01",last.session,stop_at=cut)
    pref["stage"]="confirmation"
    assert pref.groupby("date").size().eq(71).all() and list(pref.date.unique())==list(full.loc[full.clock_supported,"session"])
    assert len(pref)==verify("ROSTER_LOCK.json")["scheduled_clocks"] and pref.year.isin([2022,2023]).all()
    fitted,converged = models()
    calls = forecast(pref,frozen,fitted,converged)
    assert np.isfinite(calls[METHODS]).all().all() and ((calls[METHODS]>=0)&(calls[METHODS]<=1)).all().all()
    cols = ["date","year","frame","last_source_start_minute","feature_supported","archived_clock_seen",*freeze.KEY]
    issued = pref[cols].merge(calls,on=freeze.KEY,how="left",validate="one_to_one").sort_values("t")
    assert np.array_equal(issued.feature_supported,issued[METHODS].notna().all(axis=1))
    for name in METHODS:
        issued[f"{name}_alert"] = pd.array(issued[name].ge(frozen["alert_boundaries"][name]),dtype="boolean")
        issued.loc[~issued.feature_supported,f"{name}_alert"] = pd.NA
    assert int(issued.t.max())==cut and int(issued.mature.max())<int(pd.Timestamp("2024-01-01",tz="UTC").timestamp()//60)
    parquet_file("FEATURES.parquet",pref[["date","t","feature_supported","archived_clock_seen",*FEATURES]])
    parquet_file("FORECASTS.parquet",issued)
    csv_file("DAILY_SOURCE_BINDINGS.csv",raw)
    seal("FORECAST_LOCK.json",["ROSTER_LOCK.json","PARITY_LOCK.json","SCORE_SPEC_LOCK.json","FEATURES.parquet",
                               "FORECASTS.parquet","DAILY_SOURCE_BINDINGS.csv"],
         full_sessions=int(full.clock_supported.sum()),scheduled=len(issued),issued=len(calls),
         latest_feature_minute_utc=str(pd.to_datetime(cut-1,unit="m",utc=True)),symbols=["USTech"],charts=[5],
         outcome_rows_constructed_before_lock=0,confirmation_fitting_or_recalibration=0,
         scope="2021 warm-up plus 2022–23 only; input decoded using hash-verified UTC day files",
         date_files_opened_through=raw.date.iloc[-1])
    print("FORECAST LOCK",len(issued),len(calls),flush=True)


if __name__=="__main__":
    {"parity":parity,"issue":issue}[sys.argv[1]]()
