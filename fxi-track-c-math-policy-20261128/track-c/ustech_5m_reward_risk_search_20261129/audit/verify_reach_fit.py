"""Use only released development labels and sealed forecasts to verify the reach fit."""

from datetime import datetime, timezone
import json
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from audit_methods import outcome_reach, paths_by_side
from verify_development import verify_bound
from verify_paths import PACKET, file_sha, write_once

FIELDS = ["p_price", "absolute_price_side", "absolute_return5", "absolute_return15", "volatility30",
          "current_range_bps", "prior_range_bps", "prior_position", "spread_bps", "elapsed_sin",
          "elapsed_cos", "adr_bp"]


def prepare_fit(x, pred):
    m = np.isfinite(x)
    m_pred = np.isfinite(pred)
    center = np.asarray([np.median(v[mask]) if mask.any() else 0 for v, mask in zip(x.T, m.T, strict=True)])
    ready = np.c_[np.where(m, x, center), ~m]
    issue = np.c_[np.where(m_pred, pred, center), ~m_pred]
    mean = ready.mean(axis=0)
    scale = ready.std(axis=0)
    scale[scale < 1e-12] = 1.
    return (ready-mean) / scale, (issue-mean) / scale


def main():
    lock = verify_bound("reach/REACH_FORECAST_SEAL.json")
    prefix = pd.read_parquet(PACKET / "inputs/PREFIX.parquet")
    prefix = prefix.assign(absolute_price_side=prefix.p_price_up_minus_down.abs(),
                           absolute_return5=prefix.return5.abs(), absolute_return15=prefix.return15.abs(),
                           adr_bp=10000*prefix.adr/prefix.mid_decision).sort_values("t").set_index("t", drop=False)
    fit = prefix.loc[prefix.year.lt(2020)]
    release = prefix.loc[prefix.year.ge(2020)]
    eligible_release = release[release.eligible]
    keys = ("date_id", "t", "side", "config_id", "status", "entry_t", "release_t",
            "net_bps", "stress_bps", "target_first_lo", "target_first_hi")
    ids = lock["selected_config_ids"]
    parts = []
    for year in (2018, 2019):
        verify_bound(f"paths/PATHS_{year}.json")
        frame = pd.read_parquet(PACKET / f"paths/PATHS_{year}.parquet", columns=list(keys),
                                filters=[("config_id", "in", ids)])
        assert frame.t.isin(fit.t[fit.year.eq(year)]).all()
        parts.append(frame)
    paths = pd.concat(parts, ignore_index=True)
    forecasts = pd.read_parquet(PACKET / "reach/REACH_FORECASTS.parquet")
    reference_support = pd.read_csv(PACKET / "reach/TRAIN_SUPPORT.csv").set_index("config_id")
    checks = {}
    for config in ids:
        sides = paths_by_side(paths[paths.config_id.eq(config)])
        event = outcome_reach(fit, sides[-1], sides[1])
        train = event[event.lo.eq(event.hi)]
        weights = 1. / train.groupby("date_id").lo.transform("size").to_numpy()
        weights /= weights.mean()
        y = train.lo.to_numpy(np.int64)
        summarized = {"known_training_rows": len(y), "positive": int(y.sum()),
                      "sessions": int(train.date_id.nunique()), "eligible_training_rows": len(event)}
        assert summarized == reference_support.loc[config].to_dict()
        errors = {}
        for arm, fields in (("ordinary", FIELDS), ("augmented", [*FIELDS, "p_move"])):
            x, future = prepare_fit(fit.loc[train.index, fields].to_numpy(), eligible_release[fields].to_numpy())
            if len(np.unique(y)) == 1:
                estimated = np.full(len(future), (weights@y+.5) / (weights.sum()+1))
            else:
                model = LogisticRegression(solver="lbfgs", C=1, max_iter=2000, tol=1e-6)
                model.fit(x, y, sample_weight=weights)
                estimated = model.predict_proba(future)[:, 1]
            issued = forecasts.loc[forecasts.config_id.eq(config)].set_index("t").sort_index()
            assert issued.index.equals(release.index) and issued.eligible.equals(release.eligible)
            assert issued.loc[~issued.eligible, arm].isna().all()
            q = issued.loc[issued.eligible, arm].to_numpy()
            np.testing.assert_allclose(estimated, q, rtol=0, atol=1e-12)
            errors[arm] = float(np.max(np.abs(estimated - q)))
        checks[str(config)] = {"training": summarized, "probabilities_compared": 2 * len(eligible_release),
                               "max_absolute_probability_difference": errors}
    receipt = {"finished_utc": datetime.now(timezone.utc).isoformat(), "forecast_seal_sha256":
               file_sha(PACKET / "reach/REACH_FORECAST_SEAL.json"), "configs": checks,
               "audit_code_sha256": file_sha(PACKET / "audit/verify_reach_fit.py"),
               "2020_2021_labels_read_by_this_script": 0}
    write_once("REACH_REFIT_READBACK.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
