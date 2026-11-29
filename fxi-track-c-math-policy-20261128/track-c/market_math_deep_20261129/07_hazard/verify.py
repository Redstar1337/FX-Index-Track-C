"""Reproduce headline scores from sealed calls and verify the release."""

import sys
import numpy as np
import pandas as pd
import run as r


def independent_timing():
    ledger = pd.read_csv(r.ROOT / "PAIRED_TIMING.csv")
    readback = []
    for market in r.MARKETS:
        columns = r.KEY + ["decision", "offset", "issued"]
        for name in ("hazard_price", "direct_price"):
            columns += [f"{name}_15_{c}" for c in range(3)]
        call = r.read_parquet(r.ROOT / f"CALLS_{market}.parquet", columns=columns)
        label = r.read_parquet(r.ROOT / f"LABELS_{market}.parquet", columns=r.KEY + r.LABELS)
        raw = call.merge(label, on=r.KEY, validate="one_to_one")
        assert len(raw) == len(call) == len(label)
        assert raw[raw.issued].decision.max() < int(pd.Timestamp("2021-12-21", tz="UTC").timestamp() // 60)
        filled = raw[raw.mask_60.gt(0)].copy()
        # Independent explicit trajectories through the seven masks for the 15-minute endpoint.
        possibilities = np.zeros((len(filled), 3), dtype=bool)
        masks = filled[r.LABELS].to_numpy(np.uint8)
        for when in range(len(r.DEADLINES) + 1):
            for hit in (0, 1) if when < len(r.DEADLINES) else (2,):
                states = [(1 << 2) if age < when else (1 << hit) for age in range(len(r.DEADLINES))]
                keep = np.all((masks & states) != 0, axis=1)
                possibilities[keep, hit if when <= 2 else 2] = True
        fixed = possibilities.sum(axis=1) == 1
        support = filled.loc[fixed, ["date_id", "offset"]].copy()
        y = np.eye(3)[possibilities[fixed].argmax(axis=1)]
        losses = {}
        for name in ("hazard_price", "direct_price"):
            p = filled[[f"{name}_15_{c}" for c in range(3)]].to_numpy(dtype="float64")[fixed]
            p /= p.sum(axis=1, keepdims=True)
            losses[name] = ((p - y)**2).sum(axis=1)
        support["gain"] = losses["direct_price"] - losses["hazard_price"]
        for offset, data in support.groupby("offset"):
            measured = data.groupby("date_id").gain.mean().mean()
            row = ledger.loc[
                ledger.market.eq(market) & ledger.offset.eq(offset) & ledger.target.eq("15")
                & ledger.scenario.eq("resolved") & ledger.challenger.eq("hazard_price")
                & ledger.control.eq("direct_price")
            ]
            assert len(row) == 1 and int(row.rows.iloc[0]) == len(data)
            np.testing.assert_allclose(measured, row.gain.iloc[0], atol=1e-13, rtol=0)
            readback.append({"market": market, "offset": int(offset), "graded": len(data), "gain": float(measured)})
    return readback


def independent_cash():
    metrics = pd.read_csv(r.ROOT / "PAIRED_ECONOMICS.csv")
    readback = []
    for market in r.MARKETS:
        rows = r.read_parquet(r.ROOT / f"EXPIRY_forward_{market}.parquet")
        assert not rows.duplicated(["date_id", "t"]).any() and (rows.t.mod(60) == 30).all()
        cutoff = r.read_json(r.ROOT / "TRAINING.json")[market]["choices"]["selected"]["hazard_indicators"]["cutoff"]
        np.testing.assert_array_equal(rows.expiry_learned_expiry, np.where(rows.wait_score_hazard < cutoff, 15, 60))
        candidate = rows.issued & rows.expiry_learned_expiry.eq(15)
        resolved = candidate & rows.net_15.notna() & rows.net_60.notna()
        known = float((rows.loc[resolved, "net_15"] - rows.loc[resolved, "net_60"]).sum())
        result = metrics.loc[
            metrics.market.eq(market) & metrics.cost.eq("net") & metrics.band.eq("all")
            & metrics.challenger.eq("learned_expiry") & metrics.control.eq("fixed_60")
        ]
        assert len(result) == 1
        np.testing.assert_allclose(known, result.known_subtotal_delta_bps.iloc[0], atol=1e-9, rtol=0)
        readback.append({"market": market, "short_policy_issued": int(candidate.sum()),
                         "both_expiries_priced": int(resolved.sum()), "known_delta_bps": known})
    return readback


def main():
    for stage in ("REGISTRATION", "FIT_LOCK", "FORECAST_LOCK", "LABEL_LOCK", "SCORE_LOCK"):
        r.verify(f"{stage}.json")
    source = r.read_json(r.ROOT / "SOURCE_TRACE.json")
    for m in r.MARKETS:
        assert source[m]["safe_source"]["latest_decoded_normalized_minute"] < "2022-01-01"
        assert source[m]["matched_archive_label_rows_per_deadline"] > 10000
        for row in source[m]["tracers"]:
            assert row["last_completed_minute"] == row["decision_utc_minute"] - 1
            assert row["fill_utc_minute"] == row["decision_utc_minute"] + 1
            assert row["numeric_replay"]["fill"] > 0
    output = {"timing": independent_timing(), "cash": independent_cash(), "reserve_decoded": False}
    if sys.argv[1:] == ["record"]:
        r.write_json("VERIFICATION.json", output)
    if (r.ROOT / "DELIVERY.json").exists():
        r.verify("DELIVERY.json")
    print(output)


if __name__ == "__main__":
    main()
