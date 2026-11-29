"""Compact ledger of date exposure, implementation custody and market-specific boundaries."""
from pathlib import Path
import common as c
def run():
    days={m:{"admitted_2018_2021":int(c.days(m).query("admitted and year>=2018").shape[0])} for m in c.source.MARKETS}
    for m in c.MARKETS:
        b=c.verify(f"FORWARD_{m}.json")
        days[m].update(archive_sha256=b["tape"],max_physically_decoded_normalized=b["max_decoded"],
                       analysis_through=c.LAST)
        assert b["max_decoded"][:10]<"2022-01-01"
    desc=c.verify("GCC_RECEIPT.json")
    reg=c.ROOT.parent.parent/"ROLE.md";assert c.digest(reg)=="8882d76642cf036830e742aaddddce42fd8860d43b4b45e2f6c56fb2a681fada"
    note=c.EV/"fxi-track-c-adr-design-discussion-20261129"/"COORDINATOR_NOTE.md"
    adds=c.EV/"fxi-track-c-agenda-additions-20261129"/"SHOPSTER_PROPOSALS.md"
    assert c.digest(note)=="23d76d30d786861ff9cc0a3515bda769b4c0c69726616f8cc972c3f13db0a5a6"
    assert c.digest(adds)=="5defff4959cd788a746f8d15a0f50cd4dc6ec2653f9fe431dceef92ba632960f"
    inputs=c.load(c.ROOT/"DAILY_pilot_SOURCE.json")
    c.save(c.ROOT/"SOURCE_LIMITS.json",dict(source_git="10e4cf1c032222a519db8f633043fbed235f8baf",role_sha256=c.digest(reg),
      shopster_design=c.digest(note),shopster_19_20=c.digest(adds),fx_index=days,train_first_T="2013-01-01",fit_U_strictly_before="2016-12-19",
      rehearsal_U_strictly_before="2017-12-18",development=["2018-01-01","2021-12-20"],calendar_days_inclusive=1450,
      us={"source_through":"2020-12-31","named":inputs,"paired_raw_adjusted_range_checks":759,"larger_2021_universe":"receipt metadata only"},
      gcc={"folder":desc["source"],"release_manifest":desc["manifest_sha256"],"range_min":desc["release_min"],"range_max":desc["release_max"],
           "authorized_next_pairs_during_experiment":0,"mixed_price_panels_opened_by_track_c":0},
      tick_hours_verified=len(c.load(c.ROOT/"ROUTE_forward_HOURS.json")["hours"]),reserve_starts="2022-01-01",
      permissions="Historical research in Track C output. GCC regional owner applied the one-way pre-2022 projection."))
if __name__=="__main__":run()
