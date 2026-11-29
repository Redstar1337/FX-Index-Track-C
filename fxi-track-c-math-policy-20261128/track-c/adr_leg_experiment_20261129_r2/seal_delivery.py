"""Check the final Track C handback against frozen inputs and independently verified ledgers."""
from datetime import datetime, timezone
from pathlib import Path
import re

import pandas as pd

import leg_sources as source


ROOT = source.ROOT
RECEIPTS = ("DESIGN_REVIEW", "IMPLEMENTATION_REVIEW", "DELTA_REVIEW", "AUXILIARY_REVIEW", "RESULTS_REVIEW")
PREFORWARD_HASH = "d3f8e09739f21ada9d944c2b8e4bce0f982a92f40f1f5e48651c28543f95ec05"
DELIVERY = "DELIVERY.json"


def check_digests(directory, bindings):
    for name, expected in bindings.items():
        if source.digest(directory / name) != expected:
            raise ValueError(f"Digest differs for {name}")


def advisory_receipts():
    reviews = [source.load(ROOT / f"{name}.json") for name in RECEIPTS]
    assert len({review["run"] for review in reviews}) == 5
    for review in reviews:
        assert review["state"] == "completed" and review["model"] == "claude-opus-5"
        check_digests(ROOT, {review["file"]: review["sha256"]})
    source.save(ROOT / "ADVISORY_RECEIPTS.json", {"reviews": reviews})
    return [review["run"] for review in reviews]


def check_custody():
    receipts = ("DESIGN_SEAL", "DATA_CODE", "MODEL_CODE", "FORWARD_LOCK",
                "AUXILIARY_REGISTRATION", "AUX_CALL_SEAL", "FINAL_PREFORWARD")
    for name in receipts:
        source.verify(f"{name}.json")
    final_lock = ROOT / "FINAL_PREFORWARD.json"
    assert source.digest(final_lock) == PREFORWARD_HASH
    lock = source.load(final_lock)
    assert lock["forward_market_outcomes_joined"] == 0
    lock_time = datetime.fromisoformat(lock["utc"])
    reserve = datetime(2022, 1, 1, tzinfo=timezone.utc)
    check_digests(ROOT, source.load(ROOT / "SOURCES.json"))
    archives = source.load(source.LANE / "multi_market_ew" / "SOURCES.json")["archives"]
    for market, archive in archives.items():
        check_digests(ROOT, {archive["archive"]: archive["sha256"], archive["manifest"]: archive["manifest_sha256"]})
        for phase in ("PRIOR", "FORWARD"):
            receipt = source.verify(f"{phase}_SEAL_{market}.json")
            check_digests(ROOT, receipt["source"])
            assert receipt["tape"] == archive["sha256"]
            assert datetime.fromisoformat(receipt["max_decoded_minute"]) < reserve
            if phase == "FORWARD":
                assert lock_time < datetime.fromisoformat(receipt["utc"])
        sessions = pd.read_parquet(ROOT / f"SESSIONS_{market}.parquet", columns=["session"]).session
        assert str(sessions.min())[:10] >= source.FIRST and str(sessions.max())[:10] <= source.LAST
    earlier = source.LANE / "adr_leg_experiment_20261129"
    earlier_codes = {
        "DATA_CODE.json": "d5ffb9212a637f5ced8443536bcc1834670f1dbdd6dbd67d8b086935c77f7191",
        "MODEL_CODE.json": "6e78c485c973c56af63e4c24881535345ceb580c6212385336530aab970c4246",
    }
    check_digests(earlier, earlier_codes)
    assert not any(earlier.glob("FORWARD_*.parquet"))
    return earlier_codes


def check_report():
    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    lines = [" ".join(line.split()) for line in report.splitlines()]
    books = pd.read_csv(ROOT / "ECONOMICS.csv").query(
        "policy == 'structure' and accounting == 'one_position' and period == 'all' and side == 'both'"
    )
    counts = ["parents", "instructions", "fills", "priced_fills", "known_nonfills", "unresolved"]
    assert books[counts].sum().tolist() == [74115, 7507, 4792, 4691, 2683, 133]
    assert (books.known_stress_bps_per_session < 0).all()
    registry = pd.read_csv(ROOT / "REGISTRY.csv")
    contrasts = pd.read_csv(ROOT / "PRIMARY_CONTRASTS.csv")
    assert len(registry) == 8 and len(contrasts) == 16
    assert registry.tier.eq("no_economic_lead").all()
    assert ((registry.cash_net < 0) & (registry.price_lift < 0)).all()
    assert ((contrasts.joint_low < 0) & (contrasts.joint_high > 0)).sum() == 13
    for row in registry.itertuples():
        ref = contrasts.query("market == @row.market and frame == @row.frame and control == 'cash'").iloc[0]
        expected = (f"{row.market} {row.frame}m {row.priced:,} {row.unknown} {row.cash_net:.3f} "
                    f"{ref.joint_low:+.3f} to {ref.joint_high:+.3f} {row.price_lift:+.3f}")
        assert expected in lines, expected
    incidence = pd.read_csv(ROOT / "QUALIFIED_INCIDENCE.csv")
    qualified = incidence.query("frame == 5 and definition == 'clean_close'")
    sources = {("EURUSD", "primary"): "EURUSD paired NY17",
               ("GBPUSD", "primary"): "GBPUSD strict paired NY17",
               ("GBPUSD", "bid_only"): "GBPUSD Bid-only sensitivity",
               ("USA500", "primary"): "USA500 strict cash-session M1",
               ("USTech", "primary"): "USTech qualified cash H1/M1"}
    for group, label in sources.items():
        cell = qualified[(qualified.market == group[0]) & (qualified.domain == group[1])].set_index("tag")
        mid = cell.loc[25]
        expected = (f"{label} {mid.scale_known} / {mid.scheduled:,} {cell.loc[20].lower_rate_on_supported:.1%} "
                    f"{mid.certified_days} ({mid.lower_rate_on_supported:.1%}) {cell.loc[30].lower_rate_on_supported:.1%}")
        assert expected in lines, expected
    attr = pd.read_csv(ROOT / "MISSED_DAY_ATTRIBUTION.csv").query("frame == 5")
    for row in attr.itertuples():
        label = f"{row.market} " + ("Bid-only" if row.ruler == "bid_only" else "paired")
        values = [row.broad_days, row.any_route_on_broad, row.model_selected_shadow_on_broad,
                  row.one_position_clean_on_broad, row.positive_exit_on_broad, row.same_leg_positive_on_broad]
        assert " ".join([label, *map(str, values)]) in lines
    prob = pd.read_csv(ROOT / "PROBABILITY_CONTRASTS.csv", dtype={"tag": str})
    leads = prob[prob.favorable]
    assert len(prob) == 70 and leads.tag.value_counts().to_dict() == {"025": 14, "clean025": 2}
    assert (leads.brier_structure < leads.brier_climatology).sum() == 13
    clean = leads[leads.tag == "clean025"]
    assert (clean.brier_structure > clean.brier_climatology).all()
    auxiliary = pd.read_csv(ROOT / "AUXILIARY_CONTRASTS.csv")
    assert len(auxiliary) == 60 and not auxiliary.favorable.any()
    assert len(auxiliary.groupby(["market", "frame", "domain", "method"])) == 30
    held = source.load(ROOT / "HELD_GATE.json")["cells"]
    assert len(held) == 8 and not any(gate["entry_gate"] for gate in held.values())
    exits = pd.read_csv(ROOT / "HELD_COMPARISONS.csv").query("alternative == 'held_now' and control == 'net'")
    assert exits[["matched_priced", "observable_held"]].sum().tolist() == [3150, 3236]
    assert (exits.mean_delta_bps > 0).sum() == 5
    for name in ("VERIFICATION", "INCIDENCE_VERIFICATION", "PROBABILITY_VERIFICATION",
                 "ENGINEERING_CHECKS", "RELEASE_CHECKS"):
        assert source.load(ROOT / f"{name}.json")["status"] == "PASS"
    for document in ROOT.glob("*.md"):
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            if target != DELIVERY and not target.startswith(("https://", "http://", "#")):
                assert (document.parent / target.split("#")[0]).is_file(), (document.name, target)
    return {key: int(books[key].sum()) for key in counts}


def main():
    reviews = advisory_receipts()
    earlier = check_custody()
    totals = check_report()
    files = sorted(p.name for p in ROOT.iterdir() if p.is_file() and p.name != DELIVERY)
    source.seal(DELIVERY, files, {
        "status": "complete", "track": "C", "source_thread": "01a222f1-7ceb-76c0-99be-99f706acd2b5",
        "report": "REPORT.md", "decision_ledger": "REGISTRY.csv", "forward_sessions": ["2018-01-01", source.LAST],
        "preforward_sha256": PREFORWARD_HASH, "older_prior_code_receipts": earlier,
        "review_runs": reviews, "structural_book_totals": totals,
        "decision": "No executable economic lead in eight cells. Retain the EURUSD ordinary-touch probability benchmark.",
        "reserve_start": "2022-01-01",
    })
    source.verify(DELIVERY)
    print(f"{DELIVERY}: {source.digest(ROOT / DELIVERY)}, {len(files)} verified files, {len(reviews)} reviews")


if __name__ == "__main__":
    main()
