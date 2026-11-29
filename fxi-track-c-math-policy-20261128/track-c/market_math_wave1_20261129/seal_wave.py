"""Finalize the recipient deliverable after both reviews and all downstream checks."""
import common as c
def run():
    refs=[(c.EARLY,c.EARLY_SHA),(c.OLD,c.BASE_SHA),(c.LANE/"market_math_research_agenda_shopster_20261129",c.AGENDA_SHA),
          (c.EV/"fxi-track-c-feature-handoff-20261129","a5a2d7d214a4555708993c0e5d9a8d70f76928d9fed227cb0af34bd3fb882b5b")]
    parents={str(folder/"DELIVERY.json"):v for folder,v in refs}
    for s in ("stochastic_math","five_minute_replication","market_math_research_agenda_20261129"):
        f=c.LANE/s/"DELIVERY.json";parents[str(f)]=c.digest(f)
    for p,v in parents.items():assert c.digest(p)==v
    for n in ("RESULTS_REVIEW.md","OPUS_RESULTS.json","QA.json","REGISTRY_20.csv","REPORT.md","REPRODUCE.md","SOURCE_LIMITS.json"):assert (c.ROOT/n).is_file()
    names=sorted(x.name for x in c.ROOT.iterdir() if x.is_file() and x.name!="DELIVERY.json")
    c.seal("DELIVERY.json",names,scope="Track C wave one; 20 dispositions, pre-2022 historical development research",
           economic_cells_passed=0,reserve_begins="2022-01-01",ancestor_manifests=parents)
    from verify_delivery import verify
    verify()
if __name__=="__main__":run()
