"""Pre-price worked examples and exact issue inventories."""
import numpy as np
import pandas as pd
import leg_sources as s


def freeze():
    assert not list(s.ROOT.glob("FORWARD_*.parquet"))
    records=[]
    for m in s.MARKETS:
        for fr in s.FRAMES:
            c=pd.read_parquet(s.ROOT/f"CALL_{m}_{fr}.parquet")
            allc=c[c.year.ge(2018)].sort_values("decision")
            domain="bid_only" if m=="GBPUSD" else "adr"
            valid=allc[allc[domain].notna()]
            watch=pd.read_parquet(s.ROOT/f"PARENTS_{m}_{fr}.parquet").set_index("pid")
            p=pd.read_parquet(s.ROOT/f"PCALL_{m}_{fr}_{domain}.parquet").set_index("pid")
            for case,q in (("first_qualified",valid),("first_qualified_structural_instruction",valid[valid.structure.ge(0)])):
                if q.empty:continue
                row=q.iloc[0];pid=int(row.pid);f=watch.loc[pid]
                action=int(row.structure)
                route=s.ROUTES[action] if action>=0 else "break"
                out=dict(market=m,frame=fr,case=case,pid=pid,date_id=int(row.date_id),decision_minute=int(row.decision),
                    direction=int(f.side),prebreak_low=f.blow,prebreak_high=f.bhigh,source_mask=domain,adr_scale=float(row[domain]),
                    current_proposed_break_stop=float(f.stop_break)*int(f.side),structural_action=action,
                    route_illustrated=route,break_value=row["structure.break"],fade_value=row["structure.fade"],
                    retest_value=row["structure.retest"],fill_p=p.loc[pid,route+".fill.joint.structure"])
                for tag in ("010","020","025","030","050","clean025"):
                    out["joint_p_"+tag]=p.loc[pid,route+"."+tag+".joint.structure"]
                records.append(out)
    s.save_csv(s.ROOT/"ISSUED_EXAMPLES.csv",pd.DataFrame(records))


def readback():
    ex=pd.read_csv(s.ROOT/"ISSUED_EXAMPLES.csv")
    records=[]
    for (m,fr),g in ex.groupby(["market","frame"]):
        y=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet").set_index(["pid","route_id"])
        b=pd.read_parquet(s.ROOT/f"BOOK_{m}_{fr}_structure.parquet")
        booked=set(b.loc[b.selected,"pid"])
        for q in g.itertuples(index=False):
            r=y.loc[(q.pid,s.ROUTES.index(q.route_illustrated))]
            records.append(dict(market=m,frame=fr,case=q.case,pid=q.pid,actually_issued=q.pid in booked,status=r.status,
                route=q.route_illustrated,entry=r.entry_px,initial_stop=r.stop_px,net_bps=r.net,net_r=r.net_r,
                ordinary025_definite=bool(r.mfe_lo>=.25*q.adr_scale) if r.status in (1,2) else False,
                clean025_definite=bool(r.clean_lo_025==1) if r.status in (1,2) else False))
    s.save_csv(s.ROOT/"EXAMPLE_READBACK.csv",pd.DataFrame(records))


if __name__=="__main__":
    import sys
    if sys.argv[1]=="freeze":freeze()
    else:readback()
