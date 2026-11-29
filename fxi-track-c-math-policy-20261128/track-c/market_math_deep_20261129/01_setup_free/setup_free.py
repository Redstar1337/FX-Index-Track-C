"""Reproduce or verify the setup-free experiment and its held exit counterfactual."""
from argparse import ArgumentParser
import runpy

from run import prepare, issue_entry, issue_exit
import study_data as d
import grade


def score():
    if not (d.ROOT / "EVALUATION_LOCK.json").exists():
        d.verified("ENTRY_LOCK.json")
        d.verified("EXIT_LOCK.json")
        d.stage("EVALUATION_LOCK.json", ["EXIT_LOCK.json", "ENTRY_LOCK.json", "study_score.py", "run.py"],
                forward_payoff_opens=0)
    grade.run()


def verify():
    runpy.run_path(str(d.ROOT / "readback.py"), run_name="__main__")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = {"prepare": prepare, "entry": issue_entry, "exit": issue_exit, "score": score, "verify": verify}
    parser.add_argument("phase", choices=tuple(actions))
    actions[parser.parse_args().phase]()
