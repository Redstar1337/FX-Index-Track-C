from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "zeta_sat_transfer"
PARENT_DIGEST = "bdb6af6456c0baceb98544e0c4e51fe55d1ff05d20abd9787e9f7646de4983e8"
MARKETS = ["EURUSD", "GBPUSD", "USA500", "USTech"]
FRAMES = [5, 15]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_text(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")


def read_json(name):
    return json.loads(read_text(name))


def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_files(base, hashes):
    for name, recorded in hashes.items():
        if digest(base / name) != recorded:
            raise ValueError(f"{base / name} differs from the recorded checksum")


def check_report(watches):
    report = read_text("REPORT.md")
    for doc in [report, read_text("OPUS_ACTIONS.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", doc):
            if not (ROOT / link).is_file():
                raise FileNotFoundError(link)

    for row in watches:
        assert f"{float(row['principal_gain']):+.6f}" in report
        assert f"{float(row['minimum_joint_low']):+.6f}" in report

    economics = {(v["market"], v["frame"], v["side"]): v
                 for v in table("ECONOMICS.csv") if v["period"] == "all" and v["arm"] == "split"}
    weeks = {(v["market"], v["frame"], v["side"]): v["active_weeks"]
             for v in table("REHEARSAL_SCORES.csv") if v["arm"] == "split"}
    for market in MARKETS:
        for frame in map(str, FRAMES):
            sides = [(market, frame, side) for side in ("long", "short")]
            expected = [market, frame + "m", weeks[sides[0]], "/", weeks[sides[1]]]
            for key in sides:
                row = economics[key]
                avg = row["net_bps_per_priced"]
                expected += [row["orders"] + "/" + row["priced"], f"{float(avg):+.3f}" if avg else "—"]
            assert any(line.split() == expected for line in report.splitlines()), expected


def main():
    registration = read_json("REGISTRATION.json")
    assert registration["parent_delivery_sha256"] == digest(PARENT / "DELIVERY.json") == PARENT_DIGEST
    parent_files = json.loads((PARENT / "DELIVERY.json").read_text(encoding="utf-8-sig"))["files_sha256"]
    check_files(PARENT, parent_files)
    assert registration["reserved_years_decoded"] == registration["new_forward_outcomes_joined"] == 0
    assert registration["markets"] == MARKETS and registration["frames"] == FRAMES
    assert registration["forward_years"] == [2018, 2019, 2020, 2021]
    assert registration["fill_slots"] == [1, 16]
    for name in ["REGISTRATION.json", "IMPLEMENTATION.json", "FORWARD_SEAL.json", "SUPPLEMENT_SEAL.json"]:
        check_files(ROOT, read_json(name)["files"])

    implementation = read_json("IMPLEMENTATION.json")
    for market in MARKETS:
        assert len(list(ROOT.glob(f"PRED_{market}_*.npz"))) == len(FRAMES)
        for stage, tag in [("INPUT", "inputs"), ("PRIOR", "prior"), ("FORWARD", None)]:
            receipt = f"{stage}_SEAL_{market}.json"
            if tag:
                assert digest(ROOT / receipt) == implementation[tag][market]
            item = read_json(receipt)
            check_files(ROOT, {item["file"]: item["sha256"]})

    for filename in ["VERIFICATION.json", "SUPPLEMENT_VERIFICATION.json", "REVIEW_VERIFICATION.json"]:
        assert read_json(filename)["status"] == "PASS"
    review = read_json("REVIEW_VERIFICATION.json")
    assert (review["forward_longs"], review["forward_shorts"], review["priced_longs"],
            review["priced_shorts"], review["natural_two_sided_cells"]) == (422, 364, 421, 364, 7)
    opus = read_json("OPUS_RECEIPTS.json")["reviews"]
    assert [r["stage"] for r in opus] == ["design", "implementation", "final"]
    assert all(r["status"] == "completed" and r["model"] == "claude-opus-5" for r in opus)
    check_files(ROOT, {r["file"]: r["sha256"] for r in opus})

    results = read_json("RESULTS.json")
    registry = table("REGISTRY.csv")
    counts = Counter(row["tier"] for row in registry)
    assert counts == results["dispositions"] == {"not_selected": 86, "unsupported_or_incomplete": 22, "watch": 4}
    assert len(registry) == results["cell_claims"] == 112 and results["paired_comparisons"] == 520
    watches = [row for row in registry if row["tier"] == "watch"]
    assert all(row["frame"] == "5" and float(row["minimum_joint_low"]) <= 0 for row in watches)
    supported = [(v["market"], v["frame"], v["claim"]) for v in registry
                 if v["family"] == "economics" and v["tier"] != "unsupported_or_incomplete"]
    assert set(supported) == {("GBPUSD", "5", "net_long"), ("GBPUSD", "15", "net_long")}
    check_report(watches)
    assert (ROOT / "ASYMMETRIC_FORECAST.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    output = ROOT / "DELIVERY.json"
    hashes = {path.name: digest(path) for path in sorted(ROOT.iterdir()) if path.is_file() and path != output}
    record = {
        "status": "complete", "track": "C", "thread": "01a222f1-7ceb-76c0-99be-99f706acd2b5",
        "question": "Does allocating the local 15-minute range separately to upside and downside improve direction or normal-cost outcomes?",
        "markets": MARKETS, "chart_frames_minutes": FRAMES, "forecast_horizon_minutes": 15,
        "development": ["2013-01-01", "2021-12-20"], "forward": ["2018-01-01", "2021-12-20"],
        "predecessor_sha256": PARENT_DIGEST, "predecessor_files_checked": len(parent_files),
        "report": "REPORT.md", "registry": "REGISTRY.csv", "opus": "OPUS_ACTIONS.md",
        "opus_runs": [r["run"] for r in opus], "adjusted_leads": 0, "dispositions": dict(counts),
        "watches": [{key: v[key] for key in ["market", "frame", "claim", "principal_control",
                                               "principal_gain", "minimum_joint_low"]} for v in watches],
        "execution": {key: review[key] for key in ["forward_longs", "priced_longs", "forward_shorts",
                                                    "priced_shorts", "natural_two_sided_cells"]},
        "supported_economics": "Only GBPUSD longs on 5m and 15m met the rehearsal, forward, and completeness requirements. Both lost after normal costs.",
        "files_sha256": hashes,
    }
    if output.exists():
        existing = read_json(output.name)
        existing.pop("sealed_utc")
        if record != existing:
            raise ValueError("Current files differ from the existing delivery")
    else:
        record["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    check_files(ROOT, read_json(output.name)["files_sha256"])
    print(f"PASS. {len(hashes)} study files and {len(parent_files)} predecessor files. Delivery SHA256 {digest(output)}")


if __name__ == "__main__":
    main()
