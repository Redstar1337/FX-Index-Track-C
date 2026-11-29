"""Restore the explicitly eligible roster field required by the inherited bar builder."""
import sys
import numpy as np
import euler_product as experiment

h = experiment.h
native_session_bars = h.session_bars


def session_bars_from_eligible_rows(tape, roster, frame):
    parent = h.fdata(tape.market, frame)
    expected = parent.loc[parent.eligible, "decision_ms"].to_numpy()
    np.testing.assert_array_equal(expected, roster.decision_ms.to_numpy())
    return native_session_bars(tape, roster.assign(eligible=True), frame)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        assert not list(h.ROOT.glob("EULER_CALL_*.parquet"))
        experiment.est.dated_seal("EULER_ADAPTER_REGISTRATION.json", ["euler_run.py", "EULER_REGISTRATION.json"],
            {"reason": "The inherited session-bar builder requires an eligible column. The input file already contains only eligible rows. Their exact identity and order are now checked against the sealed parent roster.",
             "initial_error": "AttributeError: 'DataFrame' object has no attribute 'eligible'", "new_calls_written": 0})
    else:
        h.verify_seal("EULER_ADAPTER_REGISTRATION.json")
        h.session_bars = session_bars_from_eligible_rows
        experiment.prepare(sys.argv[1])
