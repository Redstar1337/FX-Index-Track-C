"""Bind the primary and sensitivity decisions and verify their handback."""
from pathlib import Path
import re
import pandas as pd
from PIL import Image
import replication_data as d


def require(test, text):
    if not test:
        raise ValueError(text)


def main():
    d.check_base()
    for s in ("IMPLEMENTATION.json","FORECAST_SEAL.json"):
        d.verify(s)
    for m in d.MARKETS:
        for stage in ("PRIOR","FORWARD"):
            n=f"{stage}_SEAL_{m}.json"
            d.verify(n)
            t=pd.Timestamp(d.load(d.ROOT/n)["latest_decoded_normalized_minute"])
            require(t.year<=2021,"Reserve intrusion")
    original=d.load(d.SOURCE/"DELIVERY.json")
    require(all(d.digest(d.SOURCE/n)==v for n,v in original["files_sha256"].items()),"Discovery archive differs")
    proof=d.load(d.ROOT/"VERIFICATION.json")
    require(proof["status"]=="PASS" and proof["simultaneous_intervals_reproduced"]==72,"Independent verification")
    reviews=d.load(d.ROOT/"ADVISORY_RECEIPTS.json")
    require(len(reviews)==3 and all(r["state"]=="completed" and d.digest(d.ROOT/r["file"])==r["sha256"] for r in reviews),"Reviews")
    report=(d.ROOT/"REPORT.md").read_text("utf-8")
    for filename in ("REPORT.md","REVIEWS.md","PROTOCOL.md"):
        text=(d.ROOT/filename).read_text("utf-8")
        for link in re.findall(r"\]\(([^)]+)\)",text):
            require((d.ROOT/link).is_file(),"Missing "+link)
    reg=pd.read_csv(d.ROOT/"REGISTRY.csv")
    primary=reg[reg.version.eq("frozen")&reg.schedule.eq("separate")]
    refit=reg[reg.version.eq("refit")&reg.schedule.eq("separate")].set_index(["market","claim"])
    require(primary.tier.value_counts().to_dict()=={"nominal":3,"did_not_replicate":1},"Primary dispositions")
    require(not reg.tier.eq("replicated").any() and len(reg)==16,"Secondary dispositions")
    for row in primary.itertuples():
        bottom=refit.loc[(row.market,row.claim),"new_gain"]
        numbers=[f"{row.known:,}",f"{row.original_gain:+.6f}",f"{row.new_gain:+.6f}",
                 f"{row.joint_low:+.6f}","to",f"{row.joint_high:+.6f}",f"{bottom:+.6f}"]
        require(any(line.startswith(row.market) and line.split()[-7:]==numbers for line in report.splitlines()),str(numbers))
    econ=pd.read_csv(d.ROOT/"ECONOMICS.csv")
    primary_shorts=econ[econ.schedule.eq("separate")&econ.version.eq("frozen")&econ.arm.eq("split")&
                         econ.side.eq("short")&econ.year.eq("all")]
    forward=primary_shorts[primary_shorts.period.eq("forward")].set_index("market")
    for m in ("USA500","USTech"):
        r=forward.loc[m]
        require(r.orders==r.priced and f"{r.net_bps_per_priced:+.3f}".replace("-","−") in report,m+" short returns")
        require(int(primary_shorts[primary_shorts.market.eq(m)&primary_shorts.period.eq("rehearsal")].orders.iloc[0])==0,"Rehearsal shorts")
    bands=pd.read_csv(d.ROOT/"BANDS.csv")
    for m in d.MARKETS:
        r=bands[bands.market.eq(m)&bands.version.eq("frozen")&bands.schedule.eq("separate")&
                bands.budget.eq("retained")&bands.arm.eq("equal")].iloc[0]
        require(f"{100*r.whole_path_coverage:.1f}%" in report,"Path coverage")
    with Image.open(d.ROOT/"FOUR_WATCHES.png") as img:
        require(img.width>=1500 and img.height>=800,"Chart size")
        img.verify()
    files=[p.name for p in sorted(d.ROOT.iterdir()) if p.is_file() and p.name!="DELIVERY.json"]
    d.seal("DELIVERY.json",files,dict(status="complete",track="C",thread="01a222f1-7ceb-76c0-99be-99f706acd2b5",
        objective="Retest four 5m watches on distinct pre-2022 intraday windows while keeping the symmetric 15-minute band.",
        source_delivery_sha256=d.OLD_HASH,source_files_verified=len(original["files_sha256"]),
        report="REPORT.md",registry="REGISTRY.csv",results=d.load(d.ROOT/"RESULTS.json"),proof=proof,
        window=["2018-01-01","2021-12-20"],reserved_observations_decoded=0,decision="Keep symmetric width as reference. No claim passed all controls."))
    d.verify("DELIVERY.json")
    print(f"PASS. {len(files)} replication files and {len(original['files_sha256'])} discovery files. Delivery SHA256 {d.digest(d.ROOT/'DELIVERY.json')}")


if __name__=="__main__":
    main()
