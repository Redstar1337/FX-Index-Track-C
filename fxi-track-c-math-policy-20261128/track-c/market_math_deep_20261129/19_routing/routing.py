"""Run the frozen staged experiment or independently verify its delivery."""
from argparse import ArgumentParser
import route_input as d
import route_paths as paths
import route_learning as learn
import route_score as score


def run():
    if not (d.ROOT/"WATCH_LOCK.json").exists():
        d.obj("SOURCE_BINDINGS.json",d.source_bindings())
        w,roster,days,tape=d.make_roster()
        d.save("WATCHES.parquet",w)
        d.save("ROSTERS.parquet",roster)
        d.save("SESSIONS.csv",days[["date_id","year","phase","session","open_minute","close_minute","flatten_minute"]])
        d.seal("WATCH_LOCK.json",["WATCHES.parquet","ROSTERS.parquet","SESSIONS.csv","SOURCE_BINDINGS.json",
                                  "PROTOCOL.md","route_input.py","route_paths.py"],archive=tape,forward_route_label_reads=0)
    d.verify("WATCH_LOCK.json")
    if not (d.ROOT/"EARLIER_MARKED.json").exists():
        paths.mark("EARLIER")
    d.verify("EARLIER_MARKED.json")
    if not (d.ROOT/"FORECAST_LOCK.json").exists():
        learn.fit_and_issue()
    d.verify("FORECAST_LOCK.json")
    d.seal("ASSESSMENT_LOCK.json",["FORECAST_LOCK.json","route_score.py","routing.py"],
           exited_before_evaluation_outcomes=True)
    if not (d.ROOT/"LATER_MARKED.json").exists():
        paths.mark("LATER")
    score.run()


def verify():
    import route_readback
    route_readback.run()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("run","verify"))
    {"run":run,"verify":verify}[parser.parse_args().phase]()
