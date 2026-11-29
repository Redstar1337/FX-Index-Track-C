"""Grade only guides already active at the preceding closed prefix."""

from hashlib import sha256
import sys

import pre as p
import native
import numpy as np
import pandas as pd
import study as s

TOUCH_COLUMNS=["key","market","frame","phase","session","guide","ratio","kind","level","ahead",
               "observation","limit_or_B_first","ordering_unknown","next_bar_close","next_open","next_high","next_low"]


def crossing(o,h,l,b,level,sign):
    """Prior level versus B invalidation, on one completed candle."""
    if sign*(o-level)>=0:
        return 1,False
    if sign*(o-b)<0:
        return -1,False
    touched=h>=level if sign>0 else l<=level
    invalid=l<b if sign>0 else h>b
    if touched and invalid:
        return 0,True
    if touched:
        return 1,False
    if invalid:
        return -1,False
    return 0,False


def inputs():
    p.verify("FORECAST_LOCK.json")
    roster,engine=s.engine_inventory()
    prior={item["key"]:item for item in native.read_lines("PREFIXES.jsonl") if item["kind"]=="primary"}
    ready={k:r["state"] for k,r in engine["primary"].items() if r["status"]=="ok" and r["state"]["active_c"]}
    tally=[]
    touches=[]
    with (p.ROOT/"APPEND_PREFIXES.jsonl").open("xb") as dest:
        for market,rows in roster[roster.key.isin(ready)].groupby("market"):
            tape=p.wave.source.Tape(market)
            for r in rows.itertuples(index=False):
                state=ready[r.key]
                full,_=p.read_bar(tape,int(r.decision+r.frame),r.frame,1)
                tally.append({"key":r.key,"market":market,"frame":r.frame,"phase":r.phase,"session":r.session,
                              "guides":len(state["active_c"]),"next_bar_observed":full is not None})
                if full is not None:
                    bars=prior[r.key]["bars"]+full
                    payload={"key":r.key,"kind":"append","phase":r.phase,"bars":bars,
                             "input_sha256":sha256(p.canonical(bars)).hexdigest()}
                    dest.write(p.canonical(payload)+b"\n")
                for guide in state["active_c"]:
                    prices,sign,_,stop=s.guide_prices(guide)
                    for kind,level in prices.items():
                        ahead=sign*(level-r.bid_close)>0
                        proof={"key":r.key,"market":market,"frame":r.frame,"phase":r.phase,"session":r.session,
                               "guide":guide["id"],"ratio":guide["ratio"],"kind":kind,"level":level,"ahead":ahead}
                        if full is not None:
                            timestamp,op,hi,lo,_=full[0]
                            o,h,l=map(float,(op,hi,lo))
                            code,unknown=crossing(o,h,l,stop,level,sign) if ahead else (np.nan,False)
                            proof.update(observation="graded" if ahead else "not_ahead",limit_or_B_first=code,
                                         ordering_unknown=unknown,next_bar_close=timestamp,next_open=o,next_high=h,next_low=l)
                        else:
                            proof["observation"]="missing_next"
                        touches.append(proof)
    p.write_frame("ACTIVE_WATCHES.csv",pd.DataFrame(tally,columns=[
        "key","market","frame","phase","session","guides","next_bar_observed"]))
    p.write_frame("LEVEL_TOUCHES.csv",pd.DataFrame(touches,columns=TOUCH_COLUMNS))
    p.seal("APPEND_INPUT_LOCK.json",["FORECAST_LOCK.json","APPEND_PREFIXES.jsonl","ACTIVE_WATCHES.csv","LEVEL_TOUCHES.csv"],
           prior_active_clocks=len(tally),next_bars=sum(x["next_bar_observed"] for x in tally))
    print("active C watches",len(tally),"appended",sum(x["next_bar_observed"] for x in tally),flush=True)


def readback():
    p.verify("APPEND_RESULT_LOCK.json")
    earlier={r["key"]:r["state"] for r in native.read_lines("NATIVE_RESULTS.jsonl")
             if r["kind"]=="primary" and r["status"]=="ok" and r["state"]["active_c"]}
    roster=pd.read_csv(p.ROOT/"ACTIVE_WATCHES.csv")
    guides=pd.read_csv(p.ROOT/"LEVEL_TOUCHES.csv")
    appended={r["key"]:r for r in native.read_lines("APPEND_RESULTS.jsonl")}
    data=[]
    for clock in roster.itertuples(index=False):
        post=appended.get(clock.key)
        state=post["state"] if post and post["status"]=="ok" else None
        prior=earlier[clock.key]
        actual_ids={g["id"] for g in state["active_c"]} if state else set()
        for g in prior["active_c"]:
            row=guides[(guides.key==clock.key)&(guides.guide==g["id"])&(guides.kind=="native")]
            assert len(row)==1
            basis=[s.wire(x) for x in g["basis_anchors"]]
            candidates=[f["anchors"] for fr in state["frames"] for f in fr["following_four"]] if state else []
            completed=any(len(x)==4 and [s.wire(y) for y in x[:3]]==basis for x in candidates)
            continued=g["id"] in actual_ids
            touched=row.limit_or_B_first.iloc[0]==1
            possible=touched or row.ordering_unknown.iloc[0]==True
            data.append({"key":clock.key,"market":clock.market,"frame":clock.frame,"phase":clock.phase,
                         "session":clock.session,"guide":g["id"],"ratio":g["ratio"],
                         "appended_state":post["status"] if post else "missing_next",
                         "prior_only_confirmed_touch":touched,"possible_touch":possible,
                         "same_guide_at_next_close":continued if state else None,
                         "disappeared_without_possible_touch":not continued and not possible if state else None,
                         "all_scenario_candidate_same_first_three":completed if state else None})
    names=["key","market","frame","phase","session","guide","ratio","appended_state","prior_only_confirmed_touch",
           "possible_touch","same_guide_at_next_close","disappeared_without_possible_touch","all_scenario_candidate_same_first_three"]
    p.write_frame("GUIDE_TRANSITIONS.csv",pd.DataFrame(data,columns=names))
    p.seal("WATCH_LOCK.json",["APPEND_RESULT_LOCK.json","GUIDE_TRANSITIONS.csv"],
           adjacent_guide_records=len(data),confirmation_basis="prior-close active, four-scenario root")


if __name__=="__main__":
    {"input":inputs,"readback":readback}[sys.argv[1]]()
