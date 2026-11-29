"""Physical-leg attribution with pivot closes, executable openings and passages on wall time."""
import sys
import common as c
import numpy as np
import pandas as pd
from windows import assign_legs,make_windows


def physical(m,phase):
    prefix="FORWARD" if phase=="forward" else "PRIOR"
    legs=pd.read_parquet(c.bound(f"{prefix}_LEGS_{m}.parquet"))
    # A pivot on minute index i is a closing observation at session-open + i + 1.
    # The opening at index i occurs a minute earlier.
    legs[["start_i","end_i"]]=legs[["start_i","end_i"]]+1
    return legs


def attach(rows,legs,tag):
    f=rows.copy();f[f"first{tag}"]+=1
    return assign_legs(f,legs,tag)


def run(m,phase):
    if phase=="forward":c.verify("FORWARD_LOCK.json")
    legs=physical(m,phase)
    windows=[];capture=[];examples=[];matched=[]
    for fr in c.FRAMES:
        yfile=("FORWARD" if phase=="forward" else "PRIOR")+f"_{m}_{fr}.parquet"
        if phase=="train":
            days=c.roster(m,phase)
            y=pd.read_parquet(c.ROOT/yfile,columns=c.KEY+["entry_i","net","lo20","lo25","lo30","first20","first25","first30"])
            y=y[y.date_id.isin(days.date_id)]
            p=pd.read_parquet(c.bound(f"PARENTS_{m}_{fr}.parquet"),columns=c.KEY)
            for tag in (20,25,30):
                f=attach(y[y[f"lo{tag}"]==1],legs,tag)
                windows.extend(make_windows(m,fr,tag,f,p,True))
                examples.append(dict(market=m,frame=fr,tag=tag,all_certified=len(f),physical_matched=int(f.start_i.ge(0).sum())))
        else:
            orders=pd.read_parquet(c.ROOT/f"ORDERS_{phase}_{m}_{fr}.parquet")
            for tag in (20,25,30):
                clean=orders[orders.selected & orders[f"lo{tag}"].eq(1)]
                f=attach(clean,legs,tag)
                good=f[(f.start_i>=0)&f.net.gt(0)]
                within=good[good.exit_i<=good.end_i]
                capture.append(dict(market=m,frame=fr,phase=phase,tag=tag,clean_days=clean.date_id.nunique(),
                    confirmed_same_leg_days=f.loc[f.start_i>=0,"date_id"].nunique(),
                    same_leg_positive_days=good.date_id.nunique(),same_leg_within_positive_days=within.date_id.nunique(),
                    positive_unique_legs=len(good.drop_duplicates(["date_id","side","start_i","end_i"]))))
                if len(good):matched.append(good[["date_id","side","start_i","end_i","t","entry_i","exit_i","net"]].assign(market=m,frame=fr,tag=tag))
    if phase=="train":
        out=pd.DataFrame(windows)
        c.save_frame(c.ROOT/f"PHYSICAL_WINDOWS_{m}.parquet",out)
        c.save_csv(c.ROOT/f"PHYSICAL_COVERAGE_{m}.csv",pd.DataFrame(examples))
        agg=out.groupby(["market","frame","tag","category"]).agg(windows=("first_t","size"),days=("date_id","nunique"),
            median_clocks=("clocks","median"),median_span_minutes=("span_minutes","median"),median_late_minutes=("nearest_late_lag","median")).reset_index()
        c.save_csv(c.ROOT/f"PHYSICAL_TIMING_{m}.csv",agg)
        # Direct daily payoff of the frozen full policy on each mutually exclusive timing population.
        dayperf=[]
        broad=pd.read_parquet(c.ROOT/f"WINDOW_DAYS_{m}.parquet")
        for fr in c.FRAMES:
            daily=pd.read_parquet(c.ROOT/f"DAILY_train_{m}_{fr}.parquet").query("policy=='full'")
            for tag in (20,25,30):
                wide=set(broad[(broad.frame==fr)&(broad.tag==tag)].date_id)
                inside=set(out[(out.frame==fr)&(out.tag==tag)&(out.category=="inside")].date_id)
                for label,ds in (("no_certified_window",set(daily.date_id)-wide),("window_no_inside_old_break",wide-inside),
                                 ("old_break_inside_a_matched_window",inside)):
                    g=daily[daily.date_id.isin(ds)]
                    dayperf.append(dict(market=m,frame=fr,tag=tag,group=label,days=len(g),instructions=g.orders.sum(),
                        priced=g.priced.sum(),unknown=g.unknown.sum(),known_net_bps_per_group_day=g.known.mean()))
        c.save_csv(c.ROOT/f"PHYSICAL_WINDOW_DAY_NET_{m}.csv",pd.DataFrame(dayperf))
    else:
        c.save_csv(c.ROOT/f"PHYSICAL_CAPTURE_{phase}_{m}.csv",pd.DataFrame(capture))
        cols=["date_id","side","start_i","end_i","t","entry_i","exit_i","net","market","frame","tag"]
        c.save_frame(c.ROOT/f"PHYSICAL_PAID_{phase}_{m}.parquet",pd.concat(matched,ignore_index=True) if matched else pd.DataFrame(columns=cols))


if __name__=="__main__":run(*sys.argv[1:])
