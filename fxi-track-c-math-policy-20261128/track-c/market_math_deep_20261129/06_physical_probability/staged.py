"""Use relative minutes for the registered roster and restore the absolute clock as int64."""

import sys

import experiment as e


def use_safe_clock():
    original = e.m.roster_input

    def roster(day, scale, *quotes):
        first = int(day.open_minute)
        relative = day._replace(open_minute=0, close_minute=int(day.close_minute)-first,
                                flatten_minute=int(day.flatten_minute)-first)
        frame = original(relative, scale, *quotes)
        frame["decision"] = frame.t.to_numpy("int64")+first
        return frame

    e.m.roster_input = roster


def main():
    e.verify("REGISTRATION.json")
    stage = sys.argv[1]
    if stage == "fit":
        e.seal("PRE_FIT_FIX.json", ["REGISTRATION.json","staged.py"], forward_targets_joined=0,
               fit_artifacts_before_fix=0, reason="Pandas rejected adding a UTC integer to an int16 elapsed-minute series.")
    else:
        e.verify("PRE_FIT_FIX.json")
    use_safe_clock()
    original = e.seal

    def bound(name, files, **meta):
        original(name, [*files,"PRE_FIT_FIX.json"], **meta)

    e.seal = bound
    {"fit":e.fit, "issue":e.issue, "grade":e.grade}[stage]()


if __name__ == "__main__":
    main()
