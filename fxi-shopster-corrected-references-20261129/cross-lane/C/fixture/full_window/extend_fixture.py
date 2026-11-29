"""Extend the sealed Experiment 20 native visit calculation through 20 Dec 2021."""

from datetime import date
from hashlib import sha256
import json
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import macd_fixture as prior


ANALYSIS_STOP = int(np.datetime64("2021-12-21", "m").astype(int))
OLD_DELIVERY = "7dcc3a01c26b95ff828cad4814f894c00f96b86912733ef4381a90132a266912"
EVAL_LOCK = "f0251c95a62081dec4935cc3d39dc03cb1cb1982df3416eb239a539e4fb24ff2"
OUTPUT = ("VISITS.parquet", "SUMMARY.csv", "ECONOMIC_READBACK.csv", "WITNESSES.csv", "RESULT.json")
NATIVE = ["v1_main", "v1_signal", "v1_gap", "v2_main", "v2_signal", "v2_gap",
          "main_change1", "main_change2", "gap_change1", "gap_change2", "native_bid1", "native_bid2"]


def cfd_tail(original, vendor, expected):
    root = Path("H:/FX-Index-Research/data/raw/jforex-cache") / vendor["source_symbol"]
    snapshot = prior.receipt(root / "SNAPSHOT.json", vendor["snapshot_sha256"])
    assert snapshot["symbol"] == "USA500IDXUSD" and vendor["quote_scale"] == 1000
    entries = {item["path"]: item for item in snapshot["files"]}
    dtype = np.dtype([(field, ">i4") for field in ("second", "open", "close", "low", "high")] + [("volume", ">f4")])
    blocks = []
    days = expected["raw_side_hashes"]
    assert sorted(days) == pd.date_range("2021-11-01", "2021-12-20").strftime("%Y-%m-%d").tolist()
    for session, pins in sorted(days.items()):
        day = date.fromisoformat(session)
        stem = f"{day.year:04d}/{day.month-1:02d}/{day.day:02d}"
        interval = int(np.datetime64(session, "ms").astype(int))
        paired = []
        for side, pin in zip(("BID", "ASK"), pins, strict=True):
            name = f"{stem}/{side}_candles_min_1.bi5"
            entry = entries[name]
            assert entry["sha256"] == pin and entry["bytes"] == 1440 * dtype.itemsize
            payload = prior.pin(root / name, pin).read_bytes()
            assert sha256(payload).hexdigest() == pin
            bars = np.frombuffer(payload, dtype=dtype)
            np.testing.assert_array_equal(bars["second"], np.arange(0, 86400, 60))
            assert (np.isfinite(bars["volume"]) & (bars["volume"] >= 0)).all()
            paired.append(bars)
        bid, ask = paired
        keep = (bid["volume"] > 0) & (ask["volume"] > 0)
        keep &= (bid["open"] <= ask["open"]) & (bid["close"] <= ask["close"])
        block = {"minute_ms": interval + 1000 * bid["second"][keep].astype(np.int64)}
        for side, quote in zip(("bid", "ask"), paired, strict=True):
            for field in ("open", "high", "low", "close"):
                block[f"{side}_{field}"] = quote[field][keep].astype(float) / vendor["quote_scale"]
            block[f"{side}_volume"] = quote["volume"][keep].astype(np.float32)
        blocks.append(pd.DataFrame(block))
    end_original = int(original.minute_ms.max())
    assert end_original == int(pd.Timestamp(expected["last_original"]).value // 1_000_000)
    reconstructed = pd.concat(blocks, ignore_index=True).set_index("minute_ms", verify_integrity=True)
    overlap = original.set_index("minute_ms").loc[reconstructed.index.min():]
    pd.testing.assert_frame_equal(reconstructed.loc[overlap.index, overlap.columns], overlap, check_exact=True)
    tail = reconstructed.loc[reconstructed.index > end_original, overlap.columns].reset_index()
    assert len(overlap) == expected["overlap_minutes"] and len(tail) == expected["added_paired_minutes"]
    assert len(days) == expected["raw_days"] and tail.minute_ms.max() < ANALYSIS_STOP * prior.MIN
    return pd.concat([original, tail], ignore_index=True), {"days": len(days), "overlap_minutes": len(overlap), "paired_tail_rows": len(tail)}


def late_tape(market, archive, expected_tail, rows):
    path = prior.pin(Path(archive["archive"]), archive["sha256"])
    vendor = prior.receipt(Path(archive["manifest"]), archive["manifest_sha256"])
    assert vendor["archive"]["sha256"] == archive["sha256"]
    parquet = pq.ParquetFile(path)
    col = parquet.schema.names.index("minute_ms")
    stats = [parquet.metadata.row_group(i).column(col).statistics for i in range(parquet.num_row_groups)]
    lower = int((rows.open_minute - 96 * rows.frame).min()) * prior.MIN
    upper = (ANALYSIS_STOP if expected_tail else int(rows.decision_minute.max())) * prior.MIN
    reserve = prior.RESERVE * prior.MIN
    selected = [i for i, r in enumerate(stats) if r.max < reserve and r.max >= lower and r.min < upper]
    skipped = [i for i, r in enumerate(stats) if r.min < reserve <= r.max]
    assert selected and set(selected).isdisjoint(skipped)
    is_fx = market in prior.FX
    extra = ("open_ms", "same_ms_price_conflict") if is_fx else ("bid_volume", "ask_volume")
    data = parquet.read_row_groups(selected, columns=["minute_ms", *prior.OHLC, *extra], use_threads=False).to_pandas()
    max_decoded = int(data.minute_ms.max())
    assert max_decoded < reserve
    tail_receipt = None
    if expected_tail:
        assert market == "USA500"
        data, tail_receipt = cfd_tail(data, vendor, expected_tail)
    data = data[data.minute_ms.ge(lower) & data.minute_ms.lt(ANALYSIS_STOP * prior.MIN)]
    minute = data.minute_ms.to_numpy()
    assert (minute % prior.MIN == 0).all() and (np.diff(minute) > 0).all()
    assert rows.decision_minute.max() - 1 <= minute[-1] // prior.MIN
    quotes = data[list(prior.OHLC)].to_numpy()
    bo, bh, bl, bc, ao, ah, al, ac = quotes.T
    valid = np.isfinite(quotes).all(axis=1) & (bo <= ao) & (bc <= ac)
    valid &= (bl > 0) & (bl <= np.minimum(bo, bc)) & (bh >= np.maximum(bo, bc))
    valid &= (al > 0) & (al <= np.minimum(ao, ac)) & (ah >= np.maximum(ao, ac))
    if is_fx:
        valid &= ~data.same_ms_price_conflict.to_numpy() & (data.open_ms >= minute) & (data.open_ms < minute + prior.MIN)
    else:
        valid &= (bo < ao) & (data.bid_volume > 0) & (data.ask_volume > 0)
    raw = {"decoded_groups": selected, "straddlers_excluded": skipped, "last_parquet_minute_decoded": int(max_decoded // prior.MIN),
           "last_used_tape_minute": int(minute[-1] // prior.MIN), "usa500_dated_tail": tail_receipt}
    return minute // prior.MIN, quotes, np.asarray(valid), raw


def reconstruct(full, raw):
    clock, quotes, valid, _ = raw
    blocks = []
    max_error = 0.0
    for (opening, width), subset in full.groupby(["open_minute", "frame"]):
        start = int(opening - 96 * width)
        bars = prior.bar_prefix(clock, quotes, valid, start, int(subset.decision_minute.max()), int(width))
        osc, age = prior.oscillator(bars[:, 3])
        for row in subset.itertuples():
            a, b = int(row.k1 + 96), int(row.k2 + 96)
            clock_pair = (start + (a + 1) * width, start + (b + 1) * width)
            assert clock_pair == (row.first_minute, row.decision_minute)
            assert prior.contacts(bars[:b + 1], row) == (row.k1, row.k2, row.release_k, row.last_zone_k, row.segment_k)
            sign = row.direction / row.adr14
            price = sign * (bars[[a, b], 3] - bars[[a - 3, b - 3], 3])
            change = sign * (osc[[a, b]] - osc[[a - 3, b - 3]])
            np.testing.assert_array_equal(age[[a - 3, b - 3]], [row.warm_run, row.second_run])
            observed = np.r_[price, change[:, 0], sign * osc[b, 0]]
            sealed = [row.p1, row.p2, row.m1, row.m2, row.macd_now]
            np.testing.assert_allclose(observed, sealed, atol=1e-9, rtol=0, err_msg=f"{row.market} episode {row.eid}")
            assert row.flag == prior.expected_flag(change[1, 0], change[0, 0], price[1], price[0])
            max_error = max(max_error, float(np.max(np.abs(observed - sealed))))
            blocks.append((row.eid, *osc[a], *osc[b], *change[:, 0], *change[:, 2], *bars[[a, b], 3]))
    result = pd.DataFrame(blocks, columns=["eid", *NATIVE]).set_index("eid", verify_integrity=True)
    assert set(result.index) == set(full.index) and np.isfinite(result.to_numpy()).all()
    return result, max_error


def replace_derived(full):
    full["native_rebuilt"] = full.gap_change2.notna()
    assert full.native_rebuilt.all() and full.gap_change1.notna().all()
    full["gap_flag"] = prior.expected_flag(full.gap_change2, full.gap_change1, full.p2, full.p1)
    original = full.m2.gt(0) & full.m2.gt(full.m1)
    full["stronger_changed"] = (full.gap_change2.gt(0) & full.gap_change2.gt(full.gap_change1)).ne(original)
    donor = full.donor_id.map(full.gap_change1)
    full["donor_gap_supported"] = donor.notna()
    full["donor_gap_flag"] = prior.expected_flag(full.gap_change2, donor, full.p2, full.p1)
    full["donor_flag_changed"] = full.donor_gap_supported & full.donor_gap_flag.ne(full.donor_flag)
    full["shift_gap_supported"] = full.shift_eid.map(full.gap_change1).notna()
    full["shift_flag_changed"] = full.shift_gap_supported & full.shift_eid.map(full.gap_flag).ne(full.shift_eid.map(full.flag))


def publish(payload):
    for name, content in payload.items():
        with (HERE / name).open("xb") as target:
            target.write(content)


def run():
    for name in OUTPUT:
        if (HERE / name).exists():
            raise FileExistsError(HERE / name)
    base = prior.receipt(HERE.parent / "DELIVERY.json", OLD_DELIVERY)
    for name, digest in base["files"].items():
        prior.pin(HERE.parent / name, digest)
    prior.verify()
    prior.pin(prior.TRACK / "ustech_5m_reward_risk_search_20261129/EVAL_CALL_LOCK.json", EVAL_LOCK)
    c_files = prior.receipt(prior.EXPT / "DELIVERY.json", "5d317423fdbaa1210efba84e63f8a325326de17e33b0e90c31b0df1e9098bd43")["files"]
    archives = prior.receipt(prior.TRACK / "multi_market_ew/SOURCES.json", "204bf7247ccd48efe5fd638b3466efe5aae19dfe963943cf2edc1c09ee7b4fff")["archives"]
    before = prior.table(HERE.parent / "VISITS.parquet")
    all_rows, summary, economics, samples, record = [], [], [], [], {}
    for market, g in before.groupby("market", sort=False):
        f = g.set_index("eid", drop=False).rename_axis("archive_row")
        features = prior.receipt(prior.EXPT / f"FEATURES_{market}.json", c_files[f"FEATURES_{market}.json"])
        assert features["tape"]["archive_sha256"] == archives[market]["sha256"]
        input_rows = prior.table(prior.saved(f"EPISODES_{market}.parquet", c_files)).set_index("eid", drop=False)
        assert set(f.index) == set(input_rows.index)
        need = input_rows.loc[f.index[~f.native_rebuilt]]
        operands = ["p1", "p2", "m1", "m2", "flag"]
        pd.testing.assert_frame_equal(input_rows.loc[f.index, operands].rename_axis("archive_row"), f[operands], check_exact=True)
        source = late_tape(market, archives[market], features["tape"]["raw_tail"], need)
        values, error = reconstruct(need, source)
        f.loc[values.index, NATIVE] = values
        frozen_observations = g.set_index("eid", drop=False).rename_axis("archive_row")
        kept = frozen_observations.native_rebuilt
        pd.testing.assert_frame_equal(f.loc[kept, NATIVE], frozen_observations.loc[kept, NATIVE], check_exact=True)
        replace_derived(f)
        for name in ("gap_flag", "stronger_changed"):
            np.testing.assert_array_equal(f.loc[kept, name].to_numpy(dtype=bool), frozen_observations.loc[kept, name].to_numpy(dtype=bool))
        paid, labels = prior.paid_readback(market, f, c_files)
        economics.extend(paid)
        samples.extend(prior.witnesses(market, f))
        summary.extend(prior.summarise(f))
        all_rows.append(f)
        record[market] = {"saved_episode_rows": len(f), "prior_native_rows": int(kept.sum()), "added_native_rows": len(values),
                          "native_max_error_added": error, "replayed_tape": source[-1], "published_labels": labels}
        print(market, "verified", len(values), "additional native visit pairs", flush=True)
    full = pd.concat(all_rows, ignore_index=True)
    primary = full[full.frame.eq(5) & full["mode"].eq("interior") & full["shift"].eq(0) & full.year.ge(2018) & full["view"].ne("GBPUSD")]
    assert len(full) == 29_295 and full.native_rebuilt.all()
    assert len(primary) == 1_107 and primary.native_rebuilt.all() and primary.flag.sum() == 130
    stream = BytesIO()
    full.to_parquet(stream, index=False, compression="zstd")
    payload = {"VISITS.parquet": stream.getvalue()}
    for name, rows in (("SUMMARY.csv", summary), ("ECONOMIC_READBACK.csv", economics), ("WITNESSES.csv", samples)):
        payload[name] = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode()
    result = {"sources": prior.SOURCE_PINS, "source_code_sha256": prior.checksum(Path(__file__)),
              "output_sha256": {name: sha256(body).hexdigest() for name, body in payload.items()},
              "cutoff_exclusive": "2022-01-01", "last_studied_session": "2021-12-20",
              "saved_episode_rows": len(full), "verified_native_rows": int(full.native_rebuilt.sum()),
              "primary_forward_native_rows": len(primary), "primary_original_flags": int(primary.flag.sum()),
              "primary_gap_flags": int(primary.gap_flag.sum()), "new_fits": 0, "new_grade_rows": 0, "markets": record}
    for path, digest in result["sources"].items():
        assert prior.checksum(Path(path)) == digest, path
    payload["RESULT.json"] = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    publish(payload)


def verify(*, seal=False):
    result = json.loads((HERE / "RESULT.json").read_bytes())
    for path, digest in result["sources"].items():
        assert prior.checksum(Path(path)) == digest, path
    for name, digest in result["output_sha256"].items():
        assert prior.checksum(HERE / name) == digest, name
    assert result["source_code_sha256"] == prior.checksum(Path(__file__))
    if seal:
        delivery = {"files": {name: prior.checksum(HERE / name) for name in (*OUTPUT, "REPORT.md", Path(__file__).name)},
                    "prior_fixture_delivery_sha256": OLD_DELIVERY}
        publish({"DELIVERY.json": (json.dumps(delivery, indent=2) + "\n").encode()})
    print("Verified full-window fixture and source hashes.", flush=True)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["build"]:
            run()
        case ["verify"]:
            verify()
        case ["seal"]:
            verify(seal=True)
        case _:
            raise SystemExit("usage: python -B extend_fixture.py build|verify|seal")
