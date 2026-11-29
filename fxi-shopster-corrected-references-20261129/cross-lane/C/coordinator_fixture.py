"""Publish compact, row-verifiable MACD semantics for the coordinator."""
from pathlib import Path
from hashlib import file_digest
from datetime import datetime,timezone
import csv,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def dump(name,data):
    with (ROOT/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def summary():
    names=["DONOR_READBACK.json","inventory/DELIVERY.json","fixture/DELIVERY.json","fixture/full_window/DELIVERY.json","visuals/DELIVERY.json"]
    hashes=[sha(ROOT/n) for n in names]
    expected=["92534e4fa88e1091e189e36278bb8d01fe38c2978d8fc00816114b20d103c6f5",
              "5edf5f08cd1bab5f5342a60aedbad0d2ba779c2561e0f6eac5f278e237823ebb",
              "7dcc3a01c26b95ff828cad4814f894c00f96b86912733ef4381a90132a266912",
              "a2aecc3d054562457bc9b501d458b52e3feeaef8e485cf4b52db092c9ee33a88",
              "f0ba081480173dedb8b66475c5bd774d59fb178c2d972ba3e96cc1e36982693d"]
    assert hashes==expected
    for n in names[1:]:
        receipt=ROOT/n
        for rel,h in read(receipt)["files"].items():
            assert sha(receipt.parent/rel)==h,(n,rel)
    d=read(ROOT/names[0])
    inputs=d["expanded_partitions"]
    saved=read(ROOT/"fixture/RESULT.json")
    tape=saved["markets"]["USTech"]["donated_B_readbacks"]["5"]["witness"]
    f=pd.read_parquet(ROOT/"fixture/full_window/VISITS.parquet")
    primary=f[(f.frame==5)&(f["mode"]=="interior")&(f["shift"]==0)&(f.window=="forward")&
              f["view"].isin(["EURUSD","GBPUSD_bid","USA500","USTech"])].copy()
    assert primary.native_rebuilt.all() and primary.market.nunique()==4 and len(primary)==1107
    def counts(q):
        old=q.flag.astype(bool); new=q.gap_flag.astype(bool)
        return {"pairs":len(q),"actual_main_flags":int(old.sum()),"counterfactual_gap_flags":int(new.sum()),
                "kept":int((old&new).sum()),"added":int((~old&new).sum()),"removed":int((old&~new).sum()),
                "flipped":int((old!=new).sum()),"stronger_predicate_changes":int(q.stronger_changed.sum()),
                "level_sign_opposite_V1":int((q.v1_main*q.v1_gap<0).sum()),
                "level_sign_opposite_V2":int((q.v2_main*q.v2_gap<0).sum()),
                "delta_sign_opposite_V1":int((q.main_change1*q.gap_change1<0).sum()),
                "delta_sign_opposite_V2":int((q.main_change2*q.gap_change2<0).sum())}
    checked=(primary.m2.gt(0)&primary.m2.gt(primary.m1)&primary.p2.lt(primary.p1))
    alternative=(primary.gap_change2.gt(0)&primary.gap_change2.gt(primary.gap_change1)&primary.p2.lt(primary.p1))
    assert np.array_equal(checked,primary.flag) and np.array_equal(alternative,primary.gap_flag)
    row=primary[(primary.market=="USTech")&(primary.flag!=primary.gap_flag)].sort_values("decision_minute").iloc[0]
    assert row.eid==441
    witness={"market":"USTech","episode":int(row.eid),"frame_minutes":5,"side_toward_level":int(row.direction),
           "utc_visit_1":pd.to_datetime(int(row.first_minute),unit="m",utc=True).isoformat(),
           "utc_visit_2":pd.to_datetime(int(row.decision_minute),unit="m",utc=True).isoformat(),
           "V1_native_main_signal_gap":[float(row[k]) for k in ("v1_main","v1_signal","v1_gap")],
           "V2_native_main_signal_gap":[float(row[k]) for k in ("v2_main","v2_signal","v2_gap")],
           "price_progress_as_fraction_ADR14":[float(row.p1),float(row.p2)],
           "signed_main_changes_as_fraction_ADR14":[float(row.m1),float(row.m2)],
           "signed_gap_changes_as_fraction_ADR14":[float(row.gap_change1),float(row.gap_change2)],
           "main_flag":bool(row.flag),"gap_flag":bool(row.gap_flag)}
    totals={k:sum(cell[k] for cell in inputs) for k in ["observed_decisions","known_components","nonzero_opposite",
        "exact_imported_prefix_rows","forward_issued","forward_jointly_known","forward_opposite_main_gap"]}
    assert totals["exact_imported_prefix_rows"]==850512 and counts(primary)["flipped"]==199 and counts(f)["flipped"]==5077
    num={"source_first_semantics":d["author_and_implementations"],"donated_TR20_normalized_clock":tape,
         "donated_archive_and_17_import":totals,"real_raw_predicate_disagreement":witness,
         "primary_2018_21":counts(primary),"primary_by_market":{m:counts(v) for m,v in primary.groupby("market")},
         "all_saved_including_shifted_and_modes":counts(f),"donated_float32_identity_max_abs":max(x["max_float32_rounding_residual"] for x in inputs),
         "cold_start_fixture":"fixture/SYNTHETIC.csv","raw_table_source":"fixture/full_window/VISITS.parquet",
         "source_checksums":dict(zip(names,hashes)),"new_models_or_economic_labels":0}
    dump("NUMERICAL_FIXTURE.json",num)
    print("Published",len(primary),"primary clocks;",counts(primary)["flipped"],"counterfactual rule changes.")


if __name__=="__main__":
    summary()
