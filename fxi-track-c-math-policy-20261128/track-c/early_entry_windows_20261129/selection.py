"""Explain missed clean starts and entry participation without changing a forecast."""
import sys
import common as c
import numpy as np
import pandas as pd


def main(phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    prefix="FORWARD" if phase=="forward" else "PRIOR"
    counts=[];day_counts=[];risk=[];examples=[]
    for m in c.MARKETS:
        base=c.load(c.ROOT/f"FIT_{m}.json")["rate"]
        for fr in c.FRAMES:
            days=c.roster(m,phase)
            if phase=="gate":days=days[days.date_id<c.cutoff(2017)]
            calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet")
            calls=calls[calls.date_id.isin(days.date_id)]
            ys=pd.read_parquet(c.ROOT/f"{prefix}_{m}_{fr}.parquet")
            y=ys[ys.date_id.isin(days.date_id)]
            orders=pd.read_parquet(c.ROOT/f"ORDERS_{phase}_{m}_{fr}.parquet")
            selected=orders[orders.selected].set_index(c.KEY)
            parts=[]
            for sign,side in ((1,"long"),(-1,"short")):
                slim=calls[["date_id","t","full","seen","adr",f"full_net_{side}",f"full_p_{side}",f"risk_{side}"]].copy()
                slim.columns=["date_id","t","action","seen","adr","ev","prob","risk"]
                slim["side"]=sign
                parts.append(slim.merge(y[y.side==sign],on=c.KEY,validate="one_to_one"))
            a=pd.concat(parts,ignore_index=True)
            a=a[a.seen&a.adr.notna()].copy()
            a["booked"]=pd.MultiIndex.from_frame(a[c.KEY]).isin(selected.index)
            a["correct_pick"]=a.action.eq(a.side)
            a["ev_ok"]=a.ev.gt(0);a["prob_ok"]=a.prob.gt(base)
            a["reason"]=np.select([a.booked,a.correct_pick,a.ev_ok&a.prob_ok,~a.ev_ok&~a.prob_ok,~a.ev_ok],
                                  ["booked","occupied","other_side_or_tie","both_heads_below_gate","net_below_gate"],"clean_probability_below_gate")
            for tag in (20,25,30):
                clean=a[a[f"lo{tag}"]==1]
                for label,g in clean.groupby("reason"):
                    counts.append(dict(market=m,frame=fr,phase=phase,tag=tag,reason=label,clean_sided_clocks=len(g),
                                     days=g.date_id.nunique(),share_of_clean_clocks=len(g)/len(clean)))
                for label,mask in (("clean",np.ones(len(clean),bool)),("positive_expected_net",clean.ev_ok),
                        ("above_clean_rate",clean.prob_ok),("both_gates",clean.ev_ok&clean.prob_ok),
                        ("win_side_choice",clean.correct_pick),("booked",clean.booked),("booked_positive",clean.booked&clean.net.gt(0))):
                    g=clean[mask];day_counts.append(dict(market=m,frame=fr,phase=phase,tag=tag,condition=label,
                        clocks=len(g),days=g.date_id.nunique(),eligible_sessions=len(days),days_with_certified_start=clean.date_id.nunique()))
            idx=orders[orders.selected].copy()
            idx["actual_initial_risk_adr"]=idx.risk_px/idx.adr
            for side,g in (("both",idx),("long",idx[idx.side==1]),("short",idx[idx.side==-1])):
                priced=g[g.status==1]
                risk.append(dict(market=m,frame=fr,phase=phase,side=side,instructions=len(g),priced=len(priced),
                    median_decision_risk_adr=g.native_risk_ratio.median(),median_actual_initial_risk_adr=priced.actual_initial_risk_adr.median(),
                    median_actual_initial_risk_bps=(1e4*priced.risk_px/priced.entry_px).median(),
                    median_hold_minutes=(priced.exit_i-priced.entry_i).median(),mean_R=priced.net_r.mean(),
                    p05_R=priced.net_r.quantile(.05),median_net_bps=priced.net.median(),
                    p05_net_bps=priced.net.quantile(.05),mean_net_bps=priced.net.mean()))
            if phase=="forward":
                locks=pd.read_csv(c.ROOT/"ISSUED_EXAMPLES.csv")
                for ex in locks[(locks.market==m)&(locks.frame==fr)].itertuples():
                    g=y[(y.date_id==ex.date_id)&(y.t==ex.t)&(y.side==ex.side)]
                    z=g.iloc[0] if len(g) else None
                    examples.append(dict(market=m,frame=fr,choice=ex.choice,utc=ex.utc,side=ex.side,was_booked=(ex.date_id,ex.t,ex.side) in selected.index,
                        planned_stop=ex.prospective_stop,entry=(z.entry_px if z is not None else np.nan),
                        exit_price=(z.exit_px if z is not None else np.nan),net_bps=(z.net if z is not None else 0.),
                        clean_quarter=(z.lo25 if z is not None else np.nan),status=(z.status if z is not None else -1)))
    for name,contents in (("MISSED_STARTS",counts),("MISSED_DAYS",day_counts),("RISK_AND_RETURN",risk)):
        c.save_csv(c.ROOT/f"{name}_{phase}.csv",pd.DataFrame(contents))
    if examples:c.save_csv(c.ROOT/"EXAMPLE_OUTCOMES.csv",pd.DataFrame(examples))


if __name__=="__main__":main(sys.argv[1])
