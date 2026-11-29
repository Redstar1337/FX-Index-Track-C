"""Execute the frozen forecast and carry comparison, or verify its delivered evidence."""
from argparse import ArgumentParser

import swing_sources as s
import swing_carry as c
import swing_models as m
import swing_score as score


def run():
    s.save("SOURCE_BINDINGS.json",s.bindings())
    s.seal("DESIGN.json",["PROTOCOL.md","SOURCE_BINDINGS.json","swing.py","swing_sources.py","swing_models.py",
                         "swing_carry.py","swing_score.py"],forward_target_joins=0)
    eq,eq_proof = s.equity()
    refs,ref_proof = {},{}
    for market in s.c.source.MARKETS:
        x,d,r,meta = s.reference(market)
        refs[market] = (x,d,r)
        ref_proof[market] = meta
    s.save("SOURCE_TRACES.json",{"equity_identities":eq_proof,"reference_sources":ref_proof})
    forecast, oof, note,models=m.fit_forecasts(eq,refs)
    s.write("FORECAST_CALLS.parquet",forecast)
    s.write("OOF_ENTRY_CALLS.parquet",oof)
    s.save("FORECAST_FIT.json",note)
    m.serialize("FORECAST_MODELS.joblib",models)
    s.seal("FORECAST_LOCK.json",["DESIGN.json","SOURCE_TRACES.json","FORECAST_CALLS.parquet",
                                "OOF_ENTRY_CALLS.parquet","FORECAST_FIT.json","FORECAST_MODELS.joblib"],
           finished_earlier_only_issuance=True,forward_target_joins=0)
    prior,seams = c.reserve_market(oof,refs,"earlier")
    held, note=c.fit_held(seams)
    s.write("OOF_POSITIONS.parquet",prior)
    s.write("OOF_SEAMS.parquet",seams)
    s.save("EXIT_FIT.json",note)
    m.serialize("EXIT_MODELS.joblib",held)
    s.seal("EXIT_LOCK.json",["FORECAST_LOCK.json","OOF_POSITIONS.parquet","OOF_SEAMS.parquet",
                            "EXIT_FIT.json","EXIT_MODELS.joblib"],forward_target_joins=0)
    score.run(forecast,eq,refs,prior,seams,held)
    print("graded",s.verified("SCORE_SEAL.json")["forecast_rows"],"forecast rows",flush=True)


def verify():
    import swing_verify
    swing_verify.run()


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("run","verify"))
    {"run":run,"verify":verify}[parser.parse_args().phase]()
