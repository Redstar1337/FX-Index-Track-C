"""Describe the event and ordinary halves of the frozen #08 matched forecast sample."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLUMNS = ["market", "event_date", "geometry", "roster", "phase", "date_type",
           "expansion", "expansion__price__1", "expansion__calendar__1"]


def main():
    assessed = pd.read_parquet(ROOT / "08_events" / "DATED_ASSESSMENT.parquet", columns=COLUMNS)
    selected = assessed[(assessed.phase == "forward") & (assessed.geometry == "pre_05")]
    prior = json.loads((ROOT / "reviews" / "08_RECOUNT.json").read_bytes())
    expected = {item["market"]: item for item in prior}
    rows = []
    for (market, roster), sample in selected.groupby(["market", "roster"]):
        sample = sample.dropna(subset=["expansion", "expansion__price__1", "expansion__calendar__1"])
        date = sample.pivot(index="event_date", columns="date_type", values="expansion").dropna()
        paired = sample[sample.event_date.isin(date.index)].copy()
        assert len(paired) == 2 * len(date)
        both = (date.event == 1) & (date.ordinary == 1)
        one = (date.event == 1) & (date.ordinary == 0)
        other = (date.event == 0) & (date.ordinary == 1)
        value = {"market": market, "roster": roster, "complete_pairs": len(date),
                 "both_expanded": int(both.sum()), "only_event_expanded": int(one.sum()),
                 "only_control_expanded": int(other.sum())}
        gains = []
        for side, cohort in paired.groupby("date_type"):
            base = (cohort.expansion - cohort.expansion__price__1).pow(2).mean()
            calendar = (cohort.expansion - cohort.expansion__calendar__1).pow(2).mean()
            gains.append(base - calendar)
            value[side] = {"observed_expansion": float(cohort.expansion.mean()),
                           "mean_price_forecast": float(cohort.expansion__price__1.mean()),
                           "mean_calendar_forecast": float(cohort.expansion__calendar__1.mean()),
                           "price_brier": float(base), "calendar_brier": float(calendar),
                           "brier_gain": float(base-calendar)}
        value["matched_brier_gain"] = float(np.mean(gains))
        if roster == "calendar":
            assert abs(value["matched_brier_gain"] - expected[market]["gain"]) < 1e-14
        rows.append(value)
    report = {"scope": "Post-score descriptive split of the existing matched dates. No population prevalence estimate or new fit.",
              "rows": rows}
    data = (json.dumps(report, indent=2) + "\n").encode()
    path = ROOT / "reviews" / "08_MATCHED_POPULATIONS.json"
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    for row in rows:
        if row["market"] in ("USTech", "EURUSD"):
            print(row["market"], row["roster"], row["complete_pairs"],
                  row["only_event_expanded"], row["only_control_expanded"],
                  row["event"]["brier_gain"], row["ordinary"]["brier_gain"])


if __name__ == "__main__":
    main()
