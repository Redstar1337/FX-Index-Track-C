"""Repair duplicate side-key selection in the pre-outcome same-clock audit."""

import run as r
import numpy as np


def duplicate_audit(five, fifteen, market, bundle):
    features = r.PRICE + r.PATH + r.INDICATORS
    payload = [name for name in features if name not in r.KEY]
    f5 = five[five.offset.eq(0)]
    matched = f5[r.KEY + ["year", "issued", "seen", "decision"]].merge(
        fifteen[r.KEY + ["issued", "seen", "decision"]], on=r.KEY, validate="one_to_one",
        suffixes=("_five", "_fifteen"),
    )
    assert len(matched) == len(f5) == len(fifteen)
    assert matched.decision_five.equals(matched.decision_fifteen)
    shared = f5.loc[f5.issued, r.KEY + ["year"] + payload].merge(
        fifteen.loc[fifteen.issued, r.KEY + payload], on=r.KEY, validate="one_to_one",
        suffixes=("_five", "_fifteen"),
    )
    views = {}
    for label in ("five", "fifteen"):
        columns = [name if name in r.KEY else f"{name}_{label}" for name in features]
        views[label] = shared[columns].set_axis(features, axis=1)
    changes = {}
    for name in ("hazard_price", "hazard_indicators"):
        p = r.predict(name, bundle["models"][name], views["five"])
        q = r.predict(name, bundle["models"][name], views["fifteen"])
        changes[name] = np.max(np.abs(p - q), axis=(1, 2))
    out = []
    for year, pair in matched.groupby("year"):
        paired = shared.year.eq(year).to_numpy()
        five_open, fifteen_open = pair.issued_five, pair.issued_fifteen
        native_differs = ~np.isclose(shared.bar_return_five, shared.bar_return_fifteen,
                                     rtol=0, atol=1e-12, equal_nan=True)
        out.append({
            "market": market, "year": int(year), "shared_side_views": len(pair),
            "both_issued": int((five_open & fifteen_open).sum()),
            "five_only": int((five_open & ~fifteen_open).sum()),
            "fifteen_only": int((~five_open & fifteen_open).sum()),
            "native_bar_return_differs": int((paired & native_differs).sum()),
            **{f"{m}_differ": int((paired & (v > 1e-8)).sum()) for m, v in changes.items()},
            **{f"{m}_max_abs_delta": float(v[paired].max()) if paired.any() else None for m, v in changes.items()},
        })
    return out


def main():
    r.verify("FIT_LOCK.json")
    r.seal("ISSUE_REPAIR.json", ["FIT_LOCK.json", "issue.py"], forward_labels_joined=0,
           reason="The earlier same-clock join selected the side column twice. Select it once and reuse it in both native feature views.")
    original_seal = r.seal

    def seal(name, files, **metadata):
        original_seal(name, [*files, "ISSUE_REPAIR.json"], **metadata)

    r.seal = seal
    r.duplicate_audit = duplicate_audit
    r.issue()


if __name__ == "__main__":
    main()
