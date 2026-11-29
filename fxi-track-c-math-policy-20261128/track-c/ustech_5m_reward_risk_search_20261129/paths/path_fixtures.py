"""Constructed bracket fixtures. No recorded market values are opened."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import brackets as b
from bind_source import digest
from release_paths import table_for


HERE = Path(__file__).resolve().parent


def line(n=75, side=1):
    x = np.empty((n, 7))
    x[:, :6] = side * 100. - .375
    x[:, 6] = side * 100. + .375
    return x


def open_to(x, j, mid, side=1):
    x[j, :6] = side * mid - .375
    x[j, 6] = side * mid + .375


def outcome(x, side=1, t=5, adr=10., target=.10, stop=.20, expiry=30, eligible=True):
    i = np.empty(len(b.INT_FIELDS), dtype=np.int32)
    r = np.empty(len(b.REAL_FIELDS), dtype=np.float64)
    b.one(x, side, t, adr, target, stop, expiry, eligible, i, r)
    return dict(zip(b.INT_FIELDS, i)), dict(zip(b.REAL_FIELDS, r))


def fixtures():
    passed = []
    for side in (-1, 1):
        x = line(side=side)
        i, r = outcome(x, side=side)
        entry, finish = 100. + side * .375, 100. - side * .375
        assert (i["status"], i["release_t"], i["event_mask"], i["reason"]) == (b.PRICED, 35, b.EXPIRY, b.AT_EXPIRY)
        assert (r["entry_price"], r["exit_price"], r["target_price"], r["stop_price"]) == (entry, finish, entry + side, entry - 2 * side)
        np.testing.assert_allclose(
            [r["gross_bps"], r["sided_bps"], r["net_bps"], r["stress_bps"]],
            [0., -7500. / entry, -13600. / entry, -16100. / (entry + side * .125)], rtol=0., atol=1e-12,
        )
        assert r["reward_risk"] == .5 and r["risk_points"] == 2.
    passed.append("mirrored expiry and exact gross, sided, normal and stress cash")

    x = line()
    open_to(x, 8, 102.)
    i, r = outcome(x)
    assert (i["reason"], i["event_t"], i["release_t"], i["event_mask"]) == (b.AT_OPEN, 8, 8, b.TARGET)
    assert r["exit_price"] == 101.625 and r["target_first_lo"] == r["target_first_hi"] == 1.
    assert r["target_gap_bps"] > 0.
    x = line()
    open_to(x, 8, 98.)
    i, r = outcome(x)
    assert (i["reason"], i["event_t"], i["release_t"], i["event_mask"]) == (b.AT_OPEN, 8, 8, b.STOP)
    assert r["exit_price"] == 97.625 and r["stop_gap_bps"] > 0.
    passed.append("first observed opening crossing and sided slippage")

    x = line()
    x[8, b.POSSIBLE_LOW:b.KNOWN_LOW + 1] = 97.
    x[8, b.KNOWN_HIGH:b.POSSIBLE_HIGH + 1] = 103.
    open_to(x, 9, 96.)
    i, r = outcome(x)
    assert (i["reason"], i["event_t"], i["release_t"], i["event_mask"], i["trigger_mask"]) == (b.NEXT_OPEN, 8, 9, 3, 3)
    assert r["exit_price"] == 95.625 and r["target_first_lo"] == 0. and r["target_first_hi"] == 1.
    assert r["stop_gap_bps"] > 0. > r["target_gap_bps"]
    passed.append("same-minute order ambiguity and exact next-open economic settlement")

    x = line()
    x[8, b.POSSIBLE_HIGH] = 103.
    i, r = outcome(x)
    assert i["event_mask"] == 5 and i["trigger_mask"] == b.TARGET and i["release_t"] == 9
    assert r["target_first_lo"] == 0. and r["target_first_hi"] == 1.
    open_to(x, 12, 98.)
    i, r = outcome(x)
    assert i["event_mask"] == 3 and i["trigger_mask"] == b.TARGET and i["release_t"] == 9
    open_to(x, 12, 103.)
    i, r = outcome(x)
    assert i["event_mask"] == b.TARGET and i["release_t"] == 9 and r["target_first_lo"] == 1.
    passed.append("possible-only touch retains survival until later assured target, stop or expiry")

    x = line()
    x[5, b.POSSIBLE_LOW] = 99.
    i, r = outcome(x, stop=-1.)
    assert (i["status"], i["reason"], i["event_t"], i["release_t"]) == (b.CANCELLED, b.LATENCY_POSSIBLE, 5, 6)
    assert r["stop_price"] == 99.375 and np.isnan(r["entry_price"])
    assert r["net_bps"] == r["stress_bps"] == r["target_first_hi"] == 0.
    x[5, b.KNOWN_LOW] = 99.
    x[6] = np.nan
    i, r = outcome(x, stop=-1.)
    assert i["status"] == b.CANCELLED and i["reason"] == b.LATENCY_CERTAIN and i["release_t"] == 6
    x = line(side=-1)
    x[5] = np.nan
    open_to(x, 6, 101., side=-1)
    i, r = outcome(x, side=-1, stop=-1.)
    assert i["reason"] == b.PREFILL_OPEN and i["event_t"] == i["release_t"] == 6 and r["stop_price"] == 100.625
    passed.append("structural possible or certain cancellation, including a missing competing observation")

    x = line()
    x[5] = np.nan
    i, r = outcome(x)
    assert i["status"] == b.PRICED
    i, r = outcome(x, stop=-1.)
    assert (i["status"], i["reason"], i["settlement_gap_t"], i["release_t"]) == (b.ENTRY_UNKNOWN, b.MISSING_LATENCY, 5, 74)
    assert r["target_first_hi"] == 1. and np.isnan(r["net_bps"])
    x[6] = np.nan
    i, r = outcome(x)
    assert i["reason"] == b.MISSING_ENTRY and i["settlement_gap_t"] == 6 and i["status"] == b.ENTRY_UNKNOWN
    i, r = outcome(x, stop=-1.)
    assert i["reason"] == b.MISSING_LATENCY_AND_ENTRY and i["release_t"] == 74
    passed.append("unknown prefill state distinct from fixed geometry and confirmed cancellation")

    x = line()
    x[8] = np.nan
    i, r = outcome(x)
    assert (i["status"], i["reason"], i["event_mask"], i["event_gap_t"], i["release_t"]) == (b.EXIT_UNKNOWN, b.MISSING_MONITOR, 7, 8, 74)
    assert r["entry_price"] == 100.375 and np.isnan(r["net_bps"]) and r["target_first_hi"] == 1.
    x[7, b.KNOWN_HIGH:b.POSSIBLE_HIGH + 1] = 103.
    i, r = outcome(x)
    assert (i["status"], i["reason"], i["event_mask"], i["event_gap_t"], i["settlement_gap_t"]) == (b.EXIT_UNKNOWN, b.MISSING_EXIT, b.TARGET, -1, 8)
    assert r["target_first_lo"] == r["target_first_hi"] == 1. and np.isnan(r["net_bps"])
    passed.append("known event survives missing settlement and an earlier path gap broadens order")

    x = line(n=9)
    x[8, b.KNOWN_HIGH:b.POSSIBLE_HIGH + 1] = 103.
    i, r = outcome(x, expiry=60)
    assert i["expiry_t"] == i["release_t"] == 8 and i["event_mask"] == b.EXPIRY
    open_to(x, 8, 103.)
    i, r = outcome(x, expiry=60)
    assert i["release_t"] == 8 and i["event_mask"] == b.TARGET
    i, r = outcome(x, t=7)
    assert i["status"] == b.UNAVAILABLE and i["reason"] == b.OUTSIDE_CLOCK
    passed.append("last cash open cap, opening priority and rejection of entry at the flatten")

    x = line()
    i, r = outcome(x, eligible=False)
    assert i["status"] == b.UNAVAILABLE and i["release_t"] == -1 and np.isnan(r["target_first_hi"])
    i, r = outcome(x, adr=np.nan)
    assert i["status"] == b.UNAVAILABLE and i["reason"] == b.BAD_ADR
    x[0] = np.nan
    i, r = outcome(x)
    assert i["status"] == b.UNAVAILABLE and i["reason"] == b.INCOMPLETE_BAR
    passed.append("separate unavailable decision reasons retain absent payoff and event bounds")

    ids = (0, 15, 55)
    assert (b.GRID[0], b.GRID[15], b.GRID[55]) == ((.05, .05, 30), (.10, "struct", 60), (.40, "struct", 60))
    p = pd.DataFrame({"date": ["2018-01-02"] * 2, "date_id": [17533] * 2,
                      "t": [12005, 12010], "offset": [5, 10], "eligible": [True, False], "adr": [10., 10.]})
    ex = np.stack((line(), line(side=-1)))
    table, statuses, reasons = table_for(p, ex, 12000, 12075, ids, b.geometry_inputs(ids), 2018)
    assert table["t"].to_pylist() == [12005] * 6 + [12010] * 6
    assert table["side"].to_pylist() == [-1] * 3 + [1] * 3 + [-1] * 3 + [1] * 3
    assert table["config_id"].to_pylist() == list(ids) * 4
    assert table["entry_t"].to_pylist() == [12006] * 6 + [-1] * 6
    assert statuses[b.UNAVAILABLE] == 6 and statuses[b.PRICED] == 6 and reasons.sum() == 12
    passed.append("canonical full-roster output, absolute times and selected subset ordering")
    return passed


if __name__ == "__main__":
    results = fixtures()
    receipt = HERE / "FIXTURES.json"
    code = ["brackets.py", "bind_source.py", "release_paths.py", "path_fixtures.py"]
    outcome = {"fixtures_passed": len(results), "checks": results, "market_files_opened": 0,
               "files": {f"paths/{name}": digest(HERE / name) for name in code}}
    data = (json.dumps(outcome, indent=2) + "\n").encode()
    if receipt.exists():
        if receipt.read_bytes() != data:
            raise ValueError("Fixture receipt differs from its immutable bytes")
    else:
        with receipt.open("xb") as stream:
            stream.write(data)
    print(f"{len(results)} constructed path fixtures passed")
