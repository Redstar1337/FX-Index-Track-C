"""Verify the written handback against the scored tables and bind its contents."""
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import pandas as pd
from PIL import Image
import history as h


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    for name in ("REGISTRATION.json","IMPLEMENTATION.json","FORECAST_SEAL.json","EULER_REGISTRATION.json",
                 "EULER_ADAPTER_REGISTRATION.json","EULER_CALL_SEAL.json"):
        h.verify_seal(name)
    reg=h.load(h.ROOT/"REGISTRATION.json")
    parent=h.load(h.PREV/"DELIVERY.json")
    check(h.digest(h.PREV/"DELIVERY.json")==reg["parent_delivery_sha256"],"Predecessor identity changed")
    check(all(h.digest(h.PREV/n)==v for n,v in parent["files_sha256"].items()),"Predecessor output changed")
    for m in h.MARKETS:
        for stage in ("INPUT","PRIOR","FORWARD"):
            rec=h.load(h.ROOT/f"{stage}_{m}.json")
            check(h.digest(h.ROOT/rec["file"])==rec["sha256"],"Data receipt mismatch")
    for name in ("VERIFICATION.json","EULER_VERIFICATION.json"):
        check(h.load(h.ROOT/name)["status"]=="PASS",name)
    for rec in h.load(h.ROOT/"ADVISORY_RECEIPTS.json"):
        check(rec["status"]=="completed" and h.digest(h.ROOT/rec["file"])==rec["sha256"],"Advisory mismatch")
    for name in ("REPORT.md","RESEARCH_LIST.md","REVIEWS.md","PROTOCOL.md","EULER_PROTOCOL.md"):
        body=(h.ROOT/name).read_text("utf-8")
        for match in re.findall(r"\]\(([^)]+)\)",body):
            if not match.startswith("https://"):
                check((h.ROOT/match).is_file(),"Unresolved link "+match)
    report=(h.ROOT/"REPORT.md").read_text("utf-8")
    contrasts=pd.read_csv(h.ROOT/"CONTRASTS.csv")
    scores=pd.read_csv(h.ROOT/"FORECAST_SCORES.csv")
    for m in h.MARKETS:
        for fr in h.FRAMES:
            c=contrasts[contrasts.market.eq(m)&contrasts.frame.eq(fr)&contrasts.metric.eq("brier")]
            n=int(scores[scores.market.eq(m)&scores.frame.eq(fr)&scores.period.eq("all")].iloc[0].n)
            fields=[m,str(fr)+"m",f"{n:,}"]
            for a,ctrl in (("gbm0","local"),("collatz","scramble"),("zeta","grid"),("standard_benford","standard_empirical")):
                gain=c[c.arm.eq(a)&c.control.eq(ctrl)].iloc[0].gain
                fields.append(f"{gain:.6f}")
            check(any(line.split()==fields for line in report.splitlines()),"Reported cell differs: "+" ".join(fields))
    neutral=pd.read_csv(h.ROOT/"NEUTRAL_BENCHMARKS.csv")
    neutral=neutral[neutral.market.eq("USA500")&neutral.frame.eq(5)]
    for arm in ("fitted_local","equal_odds","martingale_gbm","equal_odds_2016_ties"):
        check(f"{neutral.loc[neutral.comparison.eq(arm),'brier'].iloc[0]:.6f}" in report,"Neutral Brier transcription")
    r=h.load(h.ROOT/"RESULTS.json")
    e=h.load(h.ROOT/"EULER_RESULTS.json")
    leads=pd.read_csv(h.ROOT/"REGISTRY.csv").query("tier == 'lead'")
    check(len(leads)==1 and leads.iloc[0].idea=="gbm_martingale" and leads.iloc[0].market=="USA500" and leads.iloc[0].frame==5,"Unexpected primary lead")
    check(len(contrasts)==576 and r["registered_claims"]==128 and e["contrasts"]==64 and e["provisional_replications"]==0,"Study counts")
    with Image.open(h.ROOT/"GBM_COMPARISON.png") as img:
        check(img.width>=1600 and img.height>=700,"Chart dimensions")
        img.verify()
    out=h.ROOT/"DELIVERY.json"
    files={p.name:h.digest(p) for p in sorted(h.ROOT.iterdir()) if p.is_file() and p!=out}
    data=dict(status="complete",track="C",thread="01a222f1-7ceb-76c0-99be-99f706acd2b5",
              markets=list(h.MARKETS),native_next_bar_minutes=list(h.FRAMES),
              forward_development=["2018-01-01","2021-12-20"],reserved_observations_decoded=0,
              study_report="REPORT.md",research_list="RESEARCH_LIST.md",main_registry="REGISTRY.csv",
              supplementary_registry="EULER_REGISTRY.csv",parent_sha256=reg["parent_delivery_sha256"],
              primary_results=r,euler_extension=e,benchmark="Neutral directional reference on USA500 5m. No qualified trading edge.",
              advisory_receipts="ADVISORY_RECEIPTS.json",files_sha256=files)
    if out.exists():
        old=h.load(out)
        old.pop("sealed_utc")
        check(data==old,"Changed delivered result")
    else:
        h.save(out,{**data,"sealed_utc":datetime.now(timezone.utc).isoformat()})
    check(all(h.digest(h.ROOT/n)==v for n,v in h.load(out)["files_sha256"].items()),"Delivery checksum mismatch")
    print(f"PASS. {len(files)} files, {len(parent['files_sha256'])} predecessor files, SHA256 {h.digest(out)}")


if __name__=="__main__":
    main()
