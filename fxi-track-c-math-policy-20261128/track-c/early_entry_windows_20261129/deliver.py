"""Verify source custody, scored counts, report tables, review bytes and the final file inventory."""
from datetime import datetime,timezone
import re
import common as c
import pandas as pd


def main():
    assert c.digest(c.OLD/"DELIVERY.json")==c.OLD_DIGEST
    inp=c.verify("INPUTS.json")
    for name,sha in inp["external_files"].items():assert c.digest(name)==sha,name
    for name,sha in inp["inherited"].items():assert c.digest(c.OLD/name)==sha,name
    c.verify("MODEL_DESIGN.json")
    lock=c.verify("FORWARD_LOCK.json")
    assert lock["new_forward_payoffs_joined"]==0 and lock["reserve_start"]=="2022-01-01"
    summary=[]
    primary=pd.read_csv(c.ROOT/"CONTRASTS_forward.csv")
    timing=pd.concat([pd.read_csv(c.ROOT/f"PHYSICAL_TIMING_{m}.csv") for m in c.MARKETS])
    capture=pd.read_csv(c.ROOT/"CAPTURE_forward.csv");days=pd.read_csv(c.ROOT/"DAY_RESULT_forward.csv")
    gate=c.load(c.ROOT/"DECISION_gate.json")
    assert gate["comparisons"]==8 and not any(gate["passed"].values())
    independent=c.load(c.ROOT/"INDEPENDENT_SCORES.json")
    assert independent["status"]=="PASS" and independent["economic_intervals"]==12 and independent["probability_intervals"]==8
    for m in c.MARKETS:
        for stage in ("FEATURES","PRIOR","CALL","FORWARD"):
            a=c.verify(f"{stage}_SEAL_{m}.json")
            if stage=="FORWARD":
                assert datetime.fromisoformat(a["utc"])>datetime.fromisoformat(lock["utc"])
            if stage!="CALL":assert datetime.fromisoformat(a["max_decoded_minute"])<datetime(2022,1,1,tzinfo=timezone.utc)
        for ph in ("prior","forward"):assert c.load(c.ROOT/f"AUDIT_{ph}_{m}.json")["status"]=="PASS"
        for ph in ("gate","forward"):assert c.load(c.ROOT/f"AUDIT_DELAY_{ph}_{m}.json")["status"]=="PASS"
        phys=pd.read_csv(c.ROOT/f"PHYSICAL_CAPTURE_forward_{m}.csv")
        for fr in c.FRAMES:
            row=primary[(primary.market==m)&(primary.frame==fr)&(primary.control=="cash")].iloc[0]
            eco=pd.read_csv(c.ROOT/f"ECON_forward_{m}_{fr}.csv").query("policy=='full' and accounting=='one_position' and side=='both' and period=='all'").iloc[0]
            cap=capture[(capture.market==m)&(capture.frame==fr)&(capture.tag==25)].iloc[0]
            p=phys[(phys.frame==fr)&(phys.tag==25)].iloc[0]
            d=days[(days.market==m)&(days.frame==fr)&(days.policy=="full")&(days.domain=="all")].iloc[0]
            assert int(eco.instructions)==int(eco.priced+eco.nonfills+eco.unresolved)
            assert abs(row.gain-eco.known_total/eco.sessions)<1e-11
            assert int(d.exact_net_positive+d.exact_net_zero+d.exact_net_negative+d.unknown_days)==row.sessions
            summary.append(dict(market=m,frame=fr,eligible=int(row.sessions),priced=int(eco.priced),unresolved=int(eco.unresolved),
                known_bps_per_session=float(row.gain),clean_days=int(cap.broad_certified_days),scaled=int(cap.scaled),
                same_leg_positive=int(p.same_leg_positive_days),net_positive_sessions=int(d.exact_net_positive)))
    reviews=[]
    for stage in ("DESIGN","IMPLEMENTATION","RESULTS"):
        v=c.load(c.ROOT/f"REVIEW_{stage}.json");assert v["terminal_reason"]=="completed"
        assert c.digest(c.ROOT/f"OPUS_{stage}.txt")==v["normalized_sha256"]
        reviews.append(v)
    c.save(c.ROOT/"ADVISORY_RECEIPTS.json",{"reviews":reviews})
    report=(c.ROOT/"REPORT.md").read_text("utf-8")
    lines=[" ".join(line.split()) for line in report.splitlines()]
    for r in summary:
        line=(f"{r['market']} {r['frame']}m {r['priced']:,} {r['unresolved']} {r['known_bps_per_session']:+.3f} "
              f"{r['net_positive_sessions']} / {r['eligible']:,} {r['same_leg_positive']} / {r['clean_days']}")
        assert line in lines,line
    for doc in c.ROOT.glob("*.md"):
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)",doc.read_text("utf-8")):
            if target!="DELIVERY.json" and not target.startswith(("https://","http://","#")):
                assert (doc.parent/target.split("#")[0]).is_file(),(doc.name,target)
    files=sorted(p.name for p in c.ROOT.iterdir() if p.is_file() and p.name!="DELIVERY.json")
    c.seal("DELIVERY.json",files,status="complete",study="early executable entries",source_tip=lock["source_tip"],
        preforward_sha256=c.digest(c.ROOT/"FORWARD_LOCK.json"),governed_predecessor_sha256=c.OLD_DIGEST,
        report="REPORT.md",forward_period=["2018-01-01",c.old.LAST],preserved_from="2022-01-01",book_summary=summary,
        prior_gate=gate["passed"],economic_results=c.load(c.ROOT/"DECISION_forward.json")["passed"],opus_runs=[x["run"] for x in reviews])
    c.verify("DELIVERY.json")
    print(len(files),c.digest(c.ROOT/"DELIVERY.json"),flush=True)


if __name__=="__main__":main()
