"""Generate prefix features, freeze time-ordered decisions, and then join forward labels."""

import os
import sys
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import pandas as pd
from scipy.special import expit

from bind_inputs import FRAMES, LANE, ROOT, SYMBOLS, YEARS, dated, digest, load, save
from panel_market import COLUMNS, END_MS, MIN, Tape, calendar, c_targets, features, save_frame, stamp

PREVIOUS=LANE/"quote_precision"
sys.path.insert(0,str(PREVIOUS))
from first_comparison import fit_and_predict

PRED=["p_up","move_hat","long_hat","short_hat"]
BASE=["price","swing","ordinary","fibonacci"]
EW=["ew_geometry","ew_ordinary","ew_fibonacci"]


def assert_pins():
    for name,sha in load(ROOT/"REGISTRATION.json")["specification_sha256"].items():
        assert digest(ROOT/name)==sha
    for record in load(ROOT/"SOURCES.json")["ew_sources"].values():
        assert digest(ROOT/record["borrowed_as"])==record["sha256"]
    assert digest(PREVIOUS/"first_comparison.py")==load(ROOT/"SOURCES.json")["prior_model_code"]


def build_features(market):
    assert_pins()
    rows=[[i,f"2020-01-01T00:0{i}:00+00:00",p,s] for i,(p,s) in enumerate([("100","L"),("110","H"),("105","L")])]
    assert [v["price"] for v in c_targets(rows)["targets"]]==["111.18","115","117.36"]
    tape=Tape(market)
    files={}
    examples={}
    for frame in FRAMES:
        f=features(tape,frame)
        path=ROOT/f"FEATURES_{market}_{frame}.parquet"
        save_frame(path,f)
        files[path.name]=digest(path)
        active=f[(f.year>=2018)&f.ew_state.eq("active")]
        if len(active):
            sample=active.iloc[0]
            examples[str(frame)]={"decision":stamp(sample.decision_ms),"source_basis_id":sample.basis_id,
               "origin_A_B":[float(sample[k]) for k in ("p0","a","b")],
               "bar_closes":[stamp(sample[k]) for k in ("p0_end_ms","a_end_ms","b_end_ms")],
               "B_confirmation":stamp(sample.b_confirm_ms),"bid_close":float(sample.close_bid),
               "EW_targets":[float(sample[f"target_{i}"]) for i in range(3)]}
        else:
            examples[str(frame)]=None
    save(ROOT/f"FEATURE_SEAL_{market}.json",{"files":files,"source":tape.receipt,
      "code":{n:digest(ROOT/n) for n in ("panel_market.py","panel_models.py","bind_inputs.py")},
      "first_active_forward_clock":examples})
    print(market,"feature files sealed", {k:v["decision"] if v else None for k,v in examples.items()})


def feature_file(market,frame):
    meta=load(ROOT/f"FEATURE_SEAL_{market}.json")
    for n,h in meta["code"].items():
        assert digest(ROOT/n)==h
    path=ROOT/f"FEATURES_{market}_{frame}.parquet"
    assert digest(path)==meta["files"][path.name]
    return pd.read_parquet(path)


def forecast_prior_eur(model,forward,year,arm):
    store=pd.read_csv(PREVIOUS/f"FORECASTS_{year}.csv",float_precision="round_trip")
    prior=store[store.arm.eq(arm)].set_index("decision_ms").loc[forward.decision_ms]
    expected_state=forward.state.replace({"invalid_quote":"conflict_or_invalid_quote"})
    assert np.array_equal(prior.state.to_numpy(),expected_state.to_numpy())
    available=forward.state.eq("supported").to_numpy()
    scored=prior[PRED].to_numpy()
    normalized=(forward.loc[available,model["columns"]].to_numpy()-model["mean"])/model["sd"]
    check=np.column_stack([expit(normalized@model["logit_weights"]+model["logit_intercept"]),
                            normalized@np.array(model["ridge_weights"]).T+model["ridge_intercepts"]])
    np.testing.assert_allclose(scored[available],check,rtol=0,atol=1e-8)
    return scored


def fold_cell(market,frame,year,tape):
    data=feature_file(market,frame)
    past=data[(data.year<year)&data.state.eq("supported")]
    cut=int(pd.Timestamp(f"{year}-01-01",tz="UTC").timestamp())*1000
    labels=tape.labels(past.decision_ms.to_numpy(),cut)
    training=past.merge(labels[["decision_ms","mature_ms","up","move","long_net","short_net"]],on="decision_ms",validate="one_to_one")
    training=training.dropna(subset=["up","move","long_net","short_net"])
    future=data[data.year.eq(year)].copy()
    active=future.ew_state.eq("active").to_numpy()
    supported=future.state.eq("supported").to_numpy()
    ew_train=training[training.ew_state.eq("active")]
    can_fit=ew_train.up.nunique()==2 and len(ew_train)>0
    models,values={},{}
    prior_models=load(PREVIOUS/"FITS.json")[str(year)] if market=="EURUSD" and frame==5 else None
    for arm in BASE:
        if prior_models:
            models[arm]={"source":"previously sealed","parameters":prior_models["arms"][arm]}
            assert prior_models["training_rows"]==len(training)
            values[arm]=forecast_prior_eur(models[arm]["parameters"],future,year,arm)
        else:
            p,m=fit_and_predict(training,future.loc[supported],COLUMNS[arm])
            values[arm]=np.full((len(future),4),np.nan)
            values[arm][supported]=p
            models[arm]={"source":"fit","parameters":m}
    for arm in EW:
        values[arm]=values["swing"].copy()
        if can_fit and active.any():
            p,m=fit_and_predict(ew_train,future.loc[active],COLUMNS[arm])
            values[arm][active]=p
            models[arm]={"source":"active basis fit","parameters":m}
        else:
            models[arm]={"source":"plain swing fallback"}
    chunks=[]
    keys=["market","frame","decision_ms","year","slot","eligible","calendar_reason","state","ew_state"]
    for arm in [*BASE,*EW]:
        result=future[keys].copy()
        result["arm"]=arm
        result[PRED]=values[arm]
        result["side"]=np.select([(result.long_hat>0)&(result.long_hat>result.short_hat),
                                  (result.short_hat>0)&(result.short_hat>result.long_hat)],[1,-1],default=0).astype("int8")
        assert not result.loc[~supported,"side"].any()
        chunks.append(result)
    info={"train":len(training),"ew_train":len(ew_train),"first_future":stamp(future.decision_ms.min()),
          "max_training_maturity":stamp(training.mature_ms.max()),"parameters":models}
    return pd.concat(chunks,ignore_index=True),info


def fold(year):
    assert_pins()
    if year>2018:
        old=load(ROOT/f"FORECAST_SEAL_{year-1}.json")
        for n,h in old["files"].items():
            assert digest(ROOT/n)==h
    pred,models=[],{}
    for market in SYMBOLS:
        tape=Tape(market)
        for frame in FRAMES:
            df,info=fold_cell(market,frame,year,tape)
            pred.append(df)
            models[f"{market}_{frame}"]=info
        del tape
    forecasts_path=ROOT/f"FORECASTS_{year}.parquet"
    fit_path=ROOT/f"FITS_{year}.json"
    save_frame(forecasts_path,pd.concat(pred,ignore_index=True))
    save(fit_path,models)
    dated(ROOT/f"FORECAST_SEAL_{year}.json",{"files":{p.name:digest(p) for p in (forecasts_path,fit_path)},
          "features":{m:digest(ROOT/f"FEATURE_SEAL_{m}.json") for m in SYMBOLS},
          "prior_year_seal":digest(ROOT/f"FORECAST_SEAL_{year-1}.json") if year>2018 else None,
          "annual_forward_outcomes_joined":False})
    print(year,"sealed",sum(map(len,pred)),"forecasts")


def settle(market):
    assert_pins()
    for year in YEARS:
        for name,h in load(ROOT/f"FORECAST_SEAL_{year}.json")["files"].items():
            assert digest(ROOT/name)==h
    roster=calendar(market)
    roster=roster[(roster.year>=2018)&roster.eligible]
    tape=Tape(market)
    outcomes=tape.labels(roster.decision_ms.to_numpy(),END_MS)
    if market=="EURUSD":
        original=pd.read_csv(PREVIOUS/"FORWARD_LABELS.csv",float_precision="round_trip").set_index("decision_ms").loc[outcomes.decision_ms]
        for n in ("long_net","short_net","move","up"):
            np.testing.assert_allclose(original[n],outcomes[n],rtol=0,atol=3e-11,equal_nan=True)
    path=ROOT/f"LABELS_{market}.parquet"
    save_frame(path,outcomes)
    save(ROOT/f"SETTLEMENT_{market}.json",{"file":path.name,"sha256":digest(path),"rows":len(outcomes),
          "eligible_entry_quotes":int(outcomes.entry_seen.sum()),"eligible_mark_quotes":int(outcomes.exit_seen.sum()),
          "complete":int(outcomes.up.notna().sum()),"last_year_seal":digest(ROOT/"FORECAST_SEAL_2021.json")})
    print(market,len(outcomes),"eligible",int(outcomes.up.notna().sum()),"both endpoints")


if __name__=="__main__":
    what,arg=sys.argv[1:]
    if what=="features" and arg in SYMBOLS:
        build_features(arg)
    elif what=="fold" and int(arg) in YEARS:
        fold(int(arg))
    elif what=="settle" and arg in SYMBOLS:
        settle(arg)
    else:
        raise SystemExit("features MARKET / fold YEAR / settle MARKET")
