"""Independently derive the previously omitted held-instrument-clock contrast."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "17_combinations"


def main():
    fields = ["market", "t", "date_id", "year", "feature_supported"]
    for model in ("full", "additive"):
        fields.extend(f"{model}_p{i}" for i in range(3))
    calls = pd.read_parquet(STUDY / "CALLS_USTech_held.parquet", columns=fields,
                            filters=[("stage", "==", "forward"), ("frame", "==", 15)])
    outcome = pd.read_parquet(STUDY / "FORWARD_USTech.parquet", columns=["market", "t", "label"])
    matched = calls[calls.feature_supported].merge(outcome, on=["market", "t"], validate="one_to_one")
    known = matched[matched.label.notna()].copy()
    observed = np.eye(3)[known.label.to_numpy(int)]
    for model in ("full", "additive"):
        prob = known[[f"{model}_p{i}" for i in range(3)]].to_numpy()
        np.testing.assert_allclose(prob.sum(1), 1., atol=2e-7, rtol=0)
        known[model] = ((observed - prob)**2).sum(1)
    daily = known.groupby(["year", "date_id"])[["full", "additive"]].mean()
    delta = daily.additive - daily.full
    paired = pd.read_csv(STUDY / "PAIRED_BRIER.csv")
    row = paired.query("scope == 'held' and market == 'USTech' and frame == 15 and population == 'all' "
                       "and test == 'full' and control == 'additive' and assignment == 'resolved' and stage == 'forward'").iloc[0]
    assert len(known) == row.graded_rows and len(delta) == row.days
    np.testing.assert_allclose(delta.mean(), row.gain, atol=1e-12)
    annual = delta.groupby(level="year").mean()
    np.testing.assert_allclose(annual.to_numpy(), [row["y" + str(yr)] for yr in annual.index], atol=1e-12)
    result = {"market": "USTech", "clock_minutes": 15, "training_excluded": ["USA500", "15m"],
              "issued": len(matched), "resolved": len(known), "dates": len(delta),
              "full_brier": daily.full.mean(), "additive_brier": daily.additive.mean(),
              "full_minus_additive_gain": delta.mean(), "original_simultaneous_interval": [row.low, row.high],
              "gain_by_year": {str(yr): val for yr, val in annual.items()}}
    raw = (json.dumps(result, indent=2) + "\n").encode()
    path = ROOT / "reviews" / "17_HELD_USTECH_RECOUNT.json"
    if path.exists():
        assert path.read_bytes() == raw
    else:
        with path.open("xb") as output:
            output.write(raw)
    print(result)


if __name__ == "__main__":
    main()
