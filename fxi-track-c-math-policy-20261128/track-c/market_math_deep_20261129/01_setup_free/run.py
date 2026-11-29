"""Run each sealed phase or verify all published evidence without replaying the feeds."""
from argparse import ArgumentParser

import study_data as d
import study_models as m
import study_paths as p
import pandas as pd


def names(prefix, suffix):
    return [f"{prefix}_{market}_{frame}.{suffix}" for market in d.wave.MARKETS for frame in d.wave.FRAMES]


def prepare():
    for market in d.wave.MARKETS:
        d.prepare(market)


def issue_entry():
    d.save("SOURCE_BINDINGS.json", d.source_bindings())
    d.stage("ENTRY_DESIGN.json", ["PROTOCOL.md", "FEATURE_SOURCE.md", "SOURCE_BINDINGS.json", "study_data.py",
                                "study_models.py"], forward_payoff_opens=0)
    for market in d.wave.MARKETS:
        for frame in d.wave.FRAMES:
            m.stage_entry(market, frame)
    d.stage("ENTRY_LOCK.json", ["ENTRY_DESIGN.json", *names("ENTRY_ISSUED", "json")], forward_payoff_opens=0)


def issue_exit():
    d.verified("ENTRY_LOCK.json")
    d.stage("EXIT_DESIGN.json", ["ENTRY_LOCK.json", "PROTOCOL.md", "FEATURE_SOURCE.md", "study_paths.py"],
            forward_payoff_opens=0)
    for market in d.wave.MARKETS:
        source = d.source_reader(market)
        for frame in d.wave.FRAMES:
            x, signed = p.marked(market, frame, "prior")
            positions, states, trace = p.generate_held(market, frame, x, signed, source, "prior")
            name = f"{market}_{frame}"
            pp, ss = f"EARLIER_POSITIONS_{name}.parquet", f"EARLIER_STATES_{name}.parquet"
            d.write(pp, positions)
            d.write(ss, states)
            p.fit_held(market, frame, x, states)
            d.stage(f"HELD_PRIOR_{name}.json", [pp, ss, f"EXIT_ISSUED_{name}.json"],
                    positions=len(positions), states=len(states), quote_trace=trace)
    d.stage("EXIT_LOCK.json", ["EXIT_DESIGN.json", *names("HELD_PRIOR", "json")], forward_payoff_opens=0)


def run_score():
    import study_score as s

    d.verified("ENTRY_LOCK.json")
    d.verified("EXIT_LOCK.json")
    d.stage("EVALUATION_LOCK.json", ["EXIT_LOCK.json", "ENTRY_LOCK.json", "study_score.py", "run.py"],
            forward_payoff_opens=0)
    s.run()


def verify():
    import readback
    readback.run()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "entry", "exit", "score", "verify"))
    phase = parser.parse_args().phase
    {"prepare": prepare, "entry": issue_entry, "exit": issue_exit, "score": run_score, "verify": verify}[phase]()
