"""Keep registered code and the first repair while excluding null scenario keys."""

import sys

import experiment as e
import staged


def use_safe_expansion():
    original = e.m.expand

    def expand(base, basis, possible_only=False):
        result = original(base, basis)
        return result[result.scenario] if possible_only else result

    e.m.expand = expand


def main():
    e.verify("REGISTRATION.json")
    e.verify("PRE_FIT_FIX.json")
    stage = sys.argv[1]
    if stage == "fit":
        e.seal("PRE_FIT_FIX_V2.json", ["PRE_FIT_FIX.json","staged_v2.py"], forward_targets_joined=0,
               fit_artifacts_before_fix=0,
               reason="Filter after assigning scenario columns to avoid pandas reindexing an empty scenario into null-key rows.")
    else:
        e.verify("PRE_FIT_FIX_V2.json")
    staged.use_safe_clock()
    use_safe_expansion()
    original = e.seal

    def bound(name, files, **meta):
        original(name, [*files,"PRE_FIT_FIX_V2.json"], **meta)

    e.seal = bound
    {"fit":e.fit, "issue":e.issue, "grade":e.grade}[stage]()


if __name__ == "__main__":
    main()
