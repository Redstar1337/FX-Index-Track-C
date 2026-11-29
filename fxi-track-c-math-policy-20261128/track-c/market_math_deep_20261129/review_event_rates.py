"""Compare the sealed Fed calendar model with an earlier calendar-state frequency."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EVENTS = ROOT / "08_events"
REVIEWS = ROOT / "reviews"
KEY = ["market", "date", "geometry"]


def earlier_rates():
    pairs = pd.read_csv(EVENTS / "CALENDAR_MATCHES.csv")
    fits = pairs[pairs.year.between(2013, 2016)]
    assert len(fits) == 31
    dates = set(fits.event_date) | set(fits.control_date)
    headers = pd.read_parquet(EVENTS / "PREFIX.parquet", columns=KEY + ["feature_support"])
    settled = pd.read_parquet(EVENTS / "EARLY_PATHS.parquet",
                              columns=KEY + ["part", "scheduled", "label_maturity", "target_state", "range_bps"])
    thresholds = pd.read_csv(EVENTS / "THRESHOLDS.csv")[["market", "geometry", "expansion_cutoff_bps"]]
    fit = settled[(settled.part == "fit") & (settled.geometry == "pre_05")
                  & settled.date.isin(dates) & (settled.target_state == "resolved")]
    fit = fit.merge(headers, on=KEY, validate="one_to_one").query("feature_support")
    fit = fit.merge(thresholds, on=["market", "geometry"], validate="many_to_one")
    assert (fit.date.isin(fits.event_date).astype(int) == fit.scheduled).all()
    assert (pd.to_datetime(fit.label_maturity, unit="m") < pd.Timestamp("2016-12-17")).all()
    fit["expanded"] = fit.range_bps >= fit.expansion_cutoff_bps
    counts = fit.groupby(["market", "scheduled"]).expanded.agg(["sum", "count"])
    counts["probability"] = (counts["sum"] + 1.) / (counts["count"] + 2.)
    return counts


def main():
    spec = REVIEWS / "08_EVENT_RATE_DESIGN.md"
    counts = earlier_rates()
    columns = ["market", "event_date", "date_type", "roster", "phase", "geometry", "scheduled",
               "expansion", "expansion__price__1", "expansion__calendar__1"]
    table = pd.read_parquet(EVENTS / "DATED_ASSESSMENT.parquet", columns=columns)
    forward = table[(table.phase == "forward") & (table.geometry == "pre_05")].copy()
    dates = sorted(forward.event_date.unique())
    assert len(dates) == 31
    physical = pd.DatetimeIndex(dates)
    outputs = []
    differences = []
    for (market, roster), group in forward.groupby(["market", "roster"]):
        group = group.dropna(subset=["expansion", "expansion__price__1", "expansion__calendar__1"]).copy()
        mapping = counts.loc[market, "probability"]
        group["frequency_loss"] = (group.expansion - group.scheduled.map(mapping)) ** 2
        group["model_loss"] = (group.expansion - group.expansion__calendar__1) ** 2
        group["gain"] = group.frequency_loss - group.model_loss
        pair = group.pivot(index="event_date", columns="date_type", values="gain").dropna()
        group = group[group.event_date.isin(pair.index)]
        deltas = pair.mean(axis=1).reindex(dates).to_numpy()
        assert np.isfinite(deltas).sum() == len(pair)
        differences.append(deltas)
        outputs.append({"market": market, "roster": roster, "complete_pairs": len(pair),
                        "empirical_rate_brier": float(group.frequency_loss.mean()),
                        "price_plus_calendar_brier": float(group.model_loss.mean()),
                        "gain": float(np.nanmean(deltas))})
    gains = np.column_stack(differences)
    rng = np.random.default_rng(29112908)
    samples = np.column_stack([rng.choice(np.flatnonzero(physical.year == yr),
                                           (10000, int((physical.year == yr).sum())), replace=True)
                               for yr in sorted(set(physical.year))])
    draws = np.nanmean(gains[samples], axis=1)
    means = np.nanmean(gains, axis=0)
    se = draws.std(axis=0, ddof=1)
    multiplier = np.quantile(np.max(np.abs((draws - means) / se), axis=1), .95)
    for i, entry in enumerate(outputs):
        entry.update(simultaneous_lower=float(means[i] - multiplier * se[i]),
                     simultaneous_upper=float(means[i] + multiplier * se[i]))
    src = {name: sha256((EVENTS / name).read_bytes()).hexdigest()
           for name in ("FORECAST_LOCK.json", "SCORE_LOCK.json", "THRESHOLDS.csv")}
    result = {"design_sha256": sha256(spec.read_bytes()).hexdigest(), "source_pins": src,
              "earlier_counts": json.loads(counts.reset_index().to_json(orient="records")),
              "rows": outputs, "dates": len(dates), "same_week_draws": 10000,
              "simultaneous_multiplier": float(multiplier), "post_score_sensitivity": True}
    raw = (json.dumps(result, indent=2) + "\n").encode()
    outfile = REVIEWS / "08_EVENT_RATE_COMPARISON.json"
    if outfile.exists():
        assert outfile.read_bytes() == raw
    else:
        with outfile.open("xb") as stream:
            stream.write(raw)
    for item in outputs:
        print(item["market"], item["roster"], item["gain"], item["simultaneous_lower"], item["simultaneous_upper"])


if __name__ == "__main__":
    main()
