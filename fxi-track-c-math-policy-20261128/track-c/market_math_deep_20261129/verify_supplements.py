"""Bind the Opus-triggered capacity, calendar and solver checks to their frozen studies."""
from pathlib import Path
import json
from review_packets import dates_on_disk, digest, pins_in

ROOT = Path(__file__).resolve().parent
STUDIES = {
    6: ("06_physical_probability", "physical_capacity_review"),
    8: ("08_events", "event_calendar_review"),
    17: ("17_combinations", "stack_solver_review"),
}


def main():
    studies = {}
    for number, (original, name) in STUDIES.items():
        base = ROOT / name
        receipt = base / "DELIVERY.json"
        pin = digest(receipt)
        doc = json.loads(receipt.read_bytes())
        declared = pins_in(base, doc)
        assert declared, f"No local hashes resolved in {receipt}"
        for rel, expected in declared.items():
            assert digest(base / rel) == expected, (name, rel)
        for path in (base / "REPORT.md", receipt):
            assert path.is_file(), path
        plans = [base / f for f in ("PROTOCOL.md", "BRIEF.md", "DESIGN.md") if (base / f).exists()]
        assert plans
        with (ROOT / "reviews" / f"{number:02d}_AUDIT.json").open("rb") as stream:
            original_hash = json.load(stream)["delivery_sha256"]
        assert original_hash == digest(ROOT / original / "DELIVERY.json")
        dated, not_dated = dates_on_disk(base)
        assert digest(receipt) == pin
        studies[number] = {"original": original, "original_delivery_sha256": original_hash,
                           "directory": name, "delivery_sha256": pin, "direct_local_hashes": len(declared),
                           "report_sha256": digest(base / "REPORT.md"), "design_sha256": digest(plans[0]),
                           "parquet_with_interpreted_dates": len(dated),
                           "parquet_without_interpreted_dates": not_dated}
    raw = (json.dumps(studies, indent=2) + "\n").encode()
    target = ROOT / "reviews" / "POST_REVIEW_CHECKS.json"
    if target.exists():
        assert target.read_bytes() == raw
    else:
        with target.open("xb") as out:
            out.write(raw)
    print({n: x["delivery_sha256"] for n, x in studies.items()})


if __name__ == "__main__":
    main()
