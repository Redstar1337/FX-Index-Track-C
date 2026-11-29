"""Bind the reviewed deliverables after numerical and report checks."""

from datetime import datetime,timezone
from pathlib import Path
import re
import pandas as pd
from study_data import HERE, digest, load, save


def main():
    assert (HERE/"OPUS_FINAL.txt").stat().st_size>100
    opinion=load(HERE/"OPUS_RECEIPTS.json")
    assert len(opinion["reviews"])==3 and all(v["completed"] for v in opinion["reviews"])
    for v in opinion["reviews"]:
        assert digest(HERE/v["local_file"])==v["local_sha256"]
    for receipt in ("MODEL_CODE_SEAL.json","FORWARD_SEAL.json"):
        for n,h in load(HERE/receipt)["files"].items():assert digest(HERE/n)==h
    assert load(HERE/"VERIFICATION.json")["weekly_intervals_reproduced"]==532
    assert load(HERE/"MODEL_REPLAY.json")["range_model_cell_replays"]==112
    audited=load(HERE/"REVIEW_CLOSEOUT_CHECK.json")
    assert audited["registered_tiers_reconstructed"]==160 and audited["source_long_orders"]==0
    reg=pd.read_csv(HERE/"POTENTIAL_REGISTRY.csv")
    score=pd.read_csv(HERE/"SCORECARD.csv")
    cov=pd.read_csv(HERE/"COVERAGE.csv")
    assert len(reg)==160 and sum(reg.tier.eq("watch"))==2
    assert reg.loc[reg.metric.eq("net"),"tier"].eq("not_selected").all()
    assert reg.loc[reg.claim.eq("local_har_band_baseline"),"tier"].eq("benchmark_strong_complete_window").all()
    report=(HERE/"REPORT.md").read_text(encoding="utf-8")
    rows=re.findall(r'^(EURUSD|GBPUSD|USA500|USTech)\s+(\d+)m\s+([\d,]+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+) bps$',report,re.M)
    assert len(rows)==8
    for m,frame,n,gain,coverage,width in rows:
        t=score[(score.market==m)&score.frame.eq(int(frame))].set_index("model")
        a,b=t.loc["L.v.base"],t.loc["L.v.slot"]
        assert int(n.replace(",",""))==cov[(cov.market==m)&cov.frame.eq(int(frame))].complete15.iloc[0]
        assert f"{100*(1-a.pinball15/b.pinball15):.2f}"==gain
        assert f"{100*a.coverage15:.1f}"==coverage and f"{a.mean_halfwidth_bps15:.2f}"==width
    for n in ("REPORT.md","OPUS_ACTIONS.md"):
        for ref in re.findall(r'\[[^\]]+\]\(([^)]+)\)',(HERE/n).read_text(encoding="utf-8")):
            assert (HERE/ref).is_file(),(n,ref)
    files={p.name:digest(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.name!="DELIVERY.json"}
    assert all(digest(HERE/n)==h for n,h in files.items())
    path=HERE/"DELIVERY.json"
    if path.exists():
        assert load(path)["files_sha256"]==files
    else:
        save(path,{"status":"complete","track":"C","source_thread":"01a222f1-7ceb-76c0-99be-99f706acd2b5",
              "sealed_utc":datetime.now(timezone.utc).isoformat(),"report":"REPORT.md","potential_registry":"REVIEWED_POTENTIAL.csv",
              "retained":"Local range benchmark in 8/8 cells; two source-only nominal watches.",
              "new_transfer_candidates_passing":0,"short_flat_after_cost_candidates_passing":0,
              "two_sided_economics":"unresolved; source-calibrated policies issued zero longs",
              "customer_scope":"2018-01-01 through 2021-12-20 forward development; four markets, 5m and 15m",
              "opus_review":"OPUS_ACTIONS.md","prior_packet":load(HERE/"REGISTRATION.json")["prior_delivery_sha256"],
              "files_sha256":files})
    print("Bound",len(files),"files; delivery",digest(path))


if __name__=="__main__":main()
