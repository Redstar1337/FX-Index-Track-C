"""Reconstruct the USTech gate and frozen calls using only forecast inputs."""

import numpy as np
import pandas as pd

from source_readback import CONFIRM, HERE, epoch_minute, join_inputs, read_json, write_json, write_once

UINT64_MAX = (1 << 64) - 1


def tie_hash(decision):
    hashed = (int(decision) + 291129 + 0x9E3779B97F4A7C15) & UINT64_MAX
    hashed = ((hashed ^ (hashed >> 30)) * 0xBF58476D1CE4E5B9) & UINT64_MAX
    hashed = ((hashed ^ (hashed >> 27)) * 0x94D049BB133111EB) & UINT64_MAX
    return hashed ^ (hashed >> 31)


def gate_calls(roster, boundary):
    settings = read_json(CONFIRM / "FROZEN_SETTINGS.json")["simple_reference"]
    quartiles = settings["volatility30_quartiles"]
    available = roster["score_available"] & roster["_merge"].eq("both")
    assert roster.loc[available, "time_third"].between(0, 2).all()
    vol = roster.volatility30.to_numpy()
    interval = np.where(np.isfinite(vol), np.searchsorted(quartiles, vol, side="right"), 4)
    rate = np.asarray(settings["cell_rates"])[5 * roster.time_third + interval]
    roster = roster.assign(
        simple_score=np.where(available, rate, np.nan),
        common=available & np.isfinite(rate),
        tie_hash=roster.decision.map(tie_hash),
    )
    roster["score_admits"] = roster.common & roster.score.ge(boundary)
    roster["ordinary_admits"] = False
    selection = roster.loc[roster.common & roster.decision.ge(epoch_minute("2017-07-08"))
                           & roster.decision.lt(epoch_minute("2017-12-17"))]
    thresholds = []
    for third in range(3):
        group = selection.loc[selection.time_third.eq(third)]
        budget = int(group.score_admits.sum())
        assert 0 < budget < len(group), "All three ordinary cuts must be identified on this archive."
        rank = ["simple_score", "tie_hash", "pid"]
        bottom = group.sort_values(rank, ascending=False).iloc[budget - 1]
        probability, digest_value, pid = float(bottom.simple_score), int(bottom.tie_hash), int(bottom.pid)
        tied_above = roster.simple_score.eq(probability) & (
            roster.tie_hash.gt(digest_value) | (roster.tie_hash.eq(digest_value) & roster.pid.ge(pid))
        )
        passes = roster.common & roster.time_third.eq(third) & (roster.simple_score.gt(probability) | tied_above)
        roster.loc[passes, "ordinary_admits"] = True
        assert int(passes.loc[group.index].sum()) == budget
        thresholds.append({
            "time_third": third, "common_selection_watches": len(group), "match_budget": budget,
            "simple_score_cutoff": probability, "tie_hash_cutoff": str(digest_value), "pid_cutoff": pid,
        })
    return roster, thresholds


def cohort_counts(roster):
    window = roster.decision.ge(epoch_minute("2017-07-08")) & roster.decision.lt(epoch_minute("2017-12-17"))
    cohorts = {"2017_selection": roster.loc[window], "2018_2021": roster.loc[roster.year.ge(2018)]}
    cohorts.update({str(year): roster.loc[roster.year.eq(year)] for year in range(2018, 2022)})
    rows = {}
    for key, frame in cohorts.items():
        rows[key] = {
            "watches": len(frame),
            "common": int(frame.common.sum()),
            "score_admits": int(frame.score_admits.sum()),
            "ordinary_admits": int(frame.ordinary_admits.sum()),
            "both_admit": int((frame.score_admits & frame.ordinary_admits).sum()),
        }
    return rows


def reconstruction():
    roster, forecast = join_inputs()
    roster, thresholds = gate_calls(roster, forecast["score_threshold"])
    counts = cohort_counts(roster)
    return roster, thresholds, counts


def main():
    roster, thresholds, counts = reconstruction()
    columns = [
        "pid", "date_id", "year", "decision", "side", "time_third", "score", "volatility30", "simple_score",
        "tie_hash", "common", "score_admits", "ordinary_admits",
    ]
    keep = roster.year.ge(2018) | (roster.decision.ge(epoch_minute("2017-07-08"))
                                   & roster.decision.lt(epoch_minute("2017-12-17")))
    frame = roster.loc[keep, columns]
    write_once(HERE / "INDEPENDENT_CALLS.csv", frame.to_csv(index=False, lineterminator="\n").encode())
    write_json(HERE / "GATE_READBACK.json", {
        "calibration_cutoffs": thresholds, "participation_before_position_limit": counts,
        "payoff_bodies_opened": 0, "frozen_ordinary_rates_reused": True,
    })
    for key, counts in counts.items():
        print(key, counts)


if __name__ == "__main__":
    main()
