"""Run the ordinary-level study and its independently reproduced readback."""
from argparse import ArgumentParser
import level_data as d
import level_models as m
import level_score as s


def run():
    d.put("SOURCE_BINDINGS.json",d.sources())
    d.seal("DESIGN.json",["PROTOCOL.md","levels.py","level_data.py","level_models.py","level_score.py",
                         "SOURCE_BINDINGS.json"],evaluation_payoff_reads=0)
    for market in d.c.source.MARKETS:
        file=f"PREFIX_{market}.json"
        if (d.ROOT/file).exists():
            d.verify(file)
        else:
            d.run_inputs(market)
    emitted=["DESIGN.json",*[f"PREFIX_{market}.json" for market in d.c.source.MARKETS]]
    for market in d.c.source.MARKETS:
        for frame in d.c.FRAMES:
            file=f"ISSUED_{market}_{frame}.json"
            if (d.ROOT/file).exists():
                d.verify(file)
            else:
                m.forecast_cell(market,frame)
            emitted.append(file)
    d.seal("FORECAST_LOCK.json",emitted,evaluation_payoff_reads=0)
    for market in d.c.source.MARKETS:
        file=f"MARKED_{market}.json"
        if (d.ROOT/file).exists():
            d.verify(file)
        else:
            d.run_inputs(market,mark=True)
    s.run()


def verify():
    import level_readback
    level_readback.run()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("run","verify"))
    {"run":run,"verify":verify}[parser.parse_args().phase]()
