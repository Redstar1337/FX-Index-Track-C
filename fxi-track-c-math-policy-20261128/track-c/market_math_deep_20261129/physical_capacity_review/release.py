"""Seal the capacity sensitivity without touching experiment 06."""

import sys

import capacity as c

sys.path.insert(0,str(c.ROOT))
import verify


def main():
    stages=[x+".json" for x in verify.STAGES]
    for k in stages:
        c.verify(k)
    context=["PROTOCOL.md","REPORT.md","REPRODUCE.md","capacity.py","score.py","verify.py","release.py",
             "PARITY.csv","PARITY_SOURCE.json","FITS.json","LABEL_RECEIPT.json","VERIFICATION.json",
             "GAINS_BY_YEAR.csv","SCORECARD.csv","COVERAGE.csv","WITHIN_HEAD.csv","PRIMARY_ADVERSE.csv",
             "PRIMARY_RESOLVED.csv","CAPACITY_EFFECT.csv"]
    detail=[]
    for market in c.e.m.MARKETS:
        detail.append(f"CALLS_{market}.parquet")
        detail.extend(f"MODEL_{market}_{arm}.ubj" for arm in c.ARMS)
    c.seal("DELIVERY.json",[*stages,*context,*detail],experiment=6,status="completed_post_review_sensitivity",
           post_inspection=True,reference=c.ORIGINAL_PIN,threads=1,reserve_start="2022-01-01")
    print(c.digest(c.ROOT/"DELIVERY.json"))


if __name__=="__main__":
    main()
