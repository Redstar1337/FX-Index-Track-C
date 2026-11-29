"""Verify both frozen branch decisions and seal the combined Track C result."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parent
LOCKS = {
    "DESIGN_LOCK.json": "858afd44e1717b79d8692c9081d9434739a880c820720b02e4cb6956a4d1e976",
    "gbpusd/RESULT_LOCK.json": "2988d2019ca7c68c616226cb439ca8b3a7cb504478e9715cf1b368b296bcf1e5",
    "verify_gbpusd/VERIFICATION.json": "6011844ce186a60c8eda748953aa5452820976e97a469d700e2c55433a255287",
    "ustech/DELIVERY.json": "2a758d236970cbd46ad08d9ce740585852c8030859bd2df9668c4b0c2dca72c0",
    "verify_ustech/DELIVERY.json": "380ed2d76fe16db3014668110beedfbe14f258bf2f107b92a45664eebe0a0c33",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def branch_path(receipt, name):
    raw = name.replace("\\", "/")
    anchor = "/" + ROOT.name + "/"
    if anchor in raw:
        return (ROOT / raw.split(anchor, 1)[1]).resolve()
    return (receipt.parent / raw).resolve()


def main():
    for name, expected in LOCKS.items():
        receipt = ROOT / name
        assert digest(receipt) == expected, name
        for member, bound in read(receipt).get("files", {}).items():
            path = branch_path(receipt, member)
            assert path.is_relative_to(ROOT) and digest(path) == bound, member
    design = read(ROOT / "DESIGN_LOCK.json")
    assert digest(ROOT / "PROTOCOL.md") == design["protocol_sha256"]
    for path, expected in design["sources"].items():
        assert digest(ROOT.parent / path) == expected
    gbp = pd.read_csv(ROOT / "gbpusd/CONTRASTS.csv")
    idx = pd.read_csv(ROOT / "ustech/CONTRASTS.csv")
    idx = idx[idx.family.eq("stress_gate")]
    assert len(gbp) == 3 and len(idx) == 4
    assert set(gbp.loc[gbp.lower_95 > 0, "control"]) == {"price"}
    assert (idx.simultaneous_low_bps < 0).all()
    assert read(ROOT / "gbpusd/RESULT_LOCK.json")["disposition"] == "STOP"
    assert read(ROOT / "verify_gbpusd/VERIFICATION.json")["disposition"] == "STOP"
    assert read(ROOT / "ustech/DELIVERY.json")["disposition"] == "stop_this_specification"
    assert read(ROOT / "verify_ustech/DELIVERY.json")["disposition"] == "stop_this_specification"
    for link in re.findall(r"\]\(([^)]+)\)", (ROOT / "REPORT.md").read_text(encoding="utf-8")):
        assert (ROOT / link).is_file(), link
    output = ROOT / "DELIVERY.json"
    paths = [f for f in sorted(ROOT.rglob("*")) if f.is_file() and "__pycache__" not in f.parts and f != output]
    members = {f.relative_to(ROOT).as_posix(): digest(f) for f in paths}
    assert members == {f.relative_to(ROOT).as_posix(): digest(f) for f in paths}
    facts = {
        "study": "Two costed tests on frozen forecasts", "report": "REPORT.md",
        "reserve_from": "2023-01-01", "last_development_date": "2021-12-20",
        "price_or_outcome_body_from_2022_onward_used": False,
        "gbpusd_decision": "stop_this_specification", "ustech_decision": "stop_this_specification",
        "gbpusd_stressed_book_contrasts": gbp[["control", "paired_complete_sessions", "stress_paired_mean_bps", "lower_95", "upper_95"]].to_dict(orient="records"),
        "ustech_stressed_contrasts": idx[["control", "denominator", "known_gain_bps", "simultaneous_low_bps", "simultaneous_high_bps"]].to_dict(orient="records"),
        "verified_branch_receipts": LOCKS, "files": members,
    }
    if output.exists():
        stored = read(output)
        assert {k: v for k, v in stored.items() if k != "utc"} == facts
    else:
        with output.open("x", encoding="utf-8") as stream:
            json.dump({"utc": datetime.now(timezone.utc).isoformat(), **facts}, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Verified {len(members)} files, {sum(f.stat().st_size for f in paths):,} bytes. Delivery {digest(output)}")


if __name__ == "__main__":
    main()
