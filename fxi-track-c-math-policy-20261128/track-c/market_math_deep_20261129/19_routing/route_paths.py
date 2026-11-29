"""Sided execution branches with one absolute bracket and explicit evidence limits."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import route_input as d


@dataclass(frozen=True,slots=True)
class Fill:
    price: int
    minute: int
    utc_ms: int | None
    evidence: str


@dataclass(frozen=True,slots=True)
class End:
    quote: int | None
    minute: int
    reason: str


@dataclass(slots=True)
class Wait:
    fills: list
    nofill_minute: int | None
    unobserved: bool
    order_ambiguous: bool
    equality: bool
    reason: str


def breached(mark, lower, upper):
    return mark<=lower or mark>=upper


def held_exit(minutes, quote, lo, hi, lower, upper):
    """Every admissible fill precedes the same first protection or cap."""
    pending=False
    for minute,q,low,high in zip(minutes,quote,lo,hi,strict=True):
        if q is None:
            return End(None,int(minute),"missing_exit_open" if pending else "missing_held_minute")
        if pending:
            return End(q.exit_open,int(minute),"opening_after_protection")
        if breached(q.exit_open,lower,upper):
            return End(q.exit_open,int(minute),"opening_gap")
        if minute==minutes[-1]:
            return End(q.exit_open,int(minute),"time_cap")
        pending=low<=lower or high>=upper
    raise AssertionError("A held route did not release")


def waiting(minutes, quote, lo, hi, lower, upper, limit, expiry, rule):
    fills=[]
    ambiguous,equality=False,False
    for minute,q,low,high in zip(minutes,quote,lo,hi,strict=True):
        minute=int(minute)
        if minute>=expiry:
            return Wait(fills,minute,False,ambiguous,equality,"post_timeout")
        if q is None:
            return Wait(fills,None,True,ambiguous,equality,"missing_pending_minute")
        if breached(q.exit_open,lower,upper):
            return Wait(fills,minute,False,ambiguous,equality,"opening_invalidation")
        if limit<=lower:
            if low<=lower or high>=upper:
                return Wait(fills,minute+1,False,ambiguous,equality,"protection_before_feasible_fill")
            continue
        e=q.entry_open
        if e<limit:
            fills.append(Fill(e,minute,q.open_ms,"improving_open"))
            return Wait(fills,None,False,ambiguous,equality,"post_open")
        if e==limit:
            equality=True
            if rule!="strict":
                fills.append(Fill(e,minute,q.open_ms,"equal_open"))
                if rule=="touch":
                    return Wait(fills,None,False,ambiguous,equality,"post_open")
        hit=low<=lower or high>=upper
        if q.ticks is not None:
            t, entries, marks=q.ticks
            breach=np.flatnonzero((marks<=lower)|(marks>=upper))
            stop=int(breach[0]) if len(breach) else len(t)
            sample=entries[1:stop]
            equal_ids=np.flatnonzero(sample==limit)+1
            through_ids=np.flatnonzero(sample<limit)+1
            if len(equal_ids): equality=True
            eq=int(equal_ids[0]) if len(equal_ids) else len(t)
            through=int(through_ids[0]) if len(through_ids) else len(t)
            if eq<through and rule!="strict":
                fills.append(Fill(int(limit),minute,int(t[eq]),"ordered_touch"))
                if rule=="touch":
                    return Wait(fills,None,False,ambiguous,equality,"post_inside_minute")
            if through<len(t):
                fills.append(Fill(int(limit),minute,int(t[through]),"ordered_through"))
                return Wait(fills,None,False,ambiguous,equality,"post_inside_minute")
        else:
            reach=q.entry_possible
            if reach==limit: equality=True
            if reach<limit or (reach==limit and rule!="strict"):
                fills.append(Fill(int(limit),minute,None,"m1_possible_before_protection" if hit else "m1_quote_range"))
                if hit:
                    ambiguous=True
                elif reach<limit or rule=="touch":
                    return Wait(fills,None,False,ambiguous,equality,"post_inside_minute")
        if hit:
            return Wait(fills,minute+1,False,ambiguous,equality,"intraminute_invalidation")
    raise AssertionError("An eligible pending order did not release")


def own_net(entry,exit_,ref):
    signed=1e4*(exit_-entry)/ref
    fee=1e4*.00005*(abs(entry)+abs(exit_))/ref
    stress=1e4*20./ref
    return signed-fee,signed-fee-stress,signed,fee


def summarize(w,end,ref,flat):
    possible=[own_net(x.price,end.quote,ref) for x in w.fills] if end.quote is not None else []
    if w.nofill_minute is not None:
        possible.append((0.,0.,0.,0.))
    unknown=w.unobserved or (len(w.fills)>0 and end.quote is None)
    vals=np.asarray(possible).reshape((-1,4))
    if not unknown:
        assert len(vals)
    lo,hi=(np.min(vals,axis=0),np.max(vals,axis=0)) if not unknown else (np.full(4,np.nan),np.full(4,np.nan))
    can_fill=bool(w.fills) or w.unobserved
    must_fill=bool(w.fills) and w.nofill_minute is None and not w.unobserved
    release=max([w.nofill_minute or 0,*([end.minute] if w.fills else [])]) if not unknown else flat
    stamp=[x.utc_ms for x in w.fills if x.utc_ms is not None]
    return {
        "lo":lo[0],"hi":hi[0],"stress_lo":lo[1],"stress_hi":hi[1],"gross_lo":lo[2],"gross_hi":hi[2],
        "fee_lo":lo[3],"fee_hi":hi[3],"unbounded":unknown,"fill_min":int(must_fill),"fill_max":int(can_fill),
        "release":release,"entry_micro_min":min((abs(x.price) for x in w.fills),default=np.nan),
        "entry_micro_max":max((abs(x.price) for x in w.fills),default=np.nan),
        "entry_first_minute":min((x.minute for x in w.fills),default=np.nan),
        "entry_last_minute":max((x.minute for x in w.fills),default=np.nan),
        "entry_first_ms":min(stamp,default=np.nan),"exit_micro":abs(end.quote) if w.fills and end.quote is not None else np.nan,
        "exit_minute":end.minute if w.fills and end.quote is not None else np.nan,
        "wait_reason":w.reason,"exit_reason":end.reason if w.fills else "no_position",
        "order_ambiguous":w.order_ambiguous,"equal_quote_seen":w.equality,
        "saw_m1_fill":any(x.evidence.startswith("m1") for x in w.fills),
        "saw_ordered_fill":any(x.evidence.startswith("ordered") for x in w.fills),
    }


def nofill(at,cause):
    return Wait([],at,False,False,False,cause)


def unpriced(cause):
    return Wait([],None,True,False,False,cause)


def quote_block(tape,start,last,side):
    minutes=np.arange(start,last+1,dtype=np.int64)
    index=np.searchsorted(tape.clock,minutes)
    covered=(index<len(tape.clock))&(tape.clock[np.minimum(index,len(tape.clock)-1)]==minutes)
    low,high=np.full(len(minutes),np.nan),np.full(len(minutes),np.nan)
    raw=tape.candles[index[covered]]
    if side==1:
        low[covered],high[covered]=raw[:,2],raw[:,1]
    else:
        low[covered],high[covered]=-raw[:,5],-raw[:,6]
    quotes=[tape.at(int(m),int(side)) if ok else None for m,ok in zip(minutes,covered,strict=True)]
    return minutes,quotes,low,high


def evaluate(row,tape):
    out={"watch_id":int(row.watch_id),"fixed_window_minutes":int(row.expiry-row.utc+1),
         "paired_window_minutes":0,"ordered_window_minutes":0,"ordered_activation_minutes":0,
         "expected_activation_minutes":int(min(row.utc+6,row.expiry)-row.utc),"fully_ordered":False}
    if not row.candidate:
        x=nofill(int(row.utc),"no_causal_side_or_ruler")
        alternatives={"cross":x,"post":x,"strict":x,"touch":x}
        exit_=End(None,int(row.utc),"no_position")
    else:
        t,quote,lo,hi=quote_block(tape,row.utc,row.expiry,row.side)
        upper,lower=row.protect_up,row.protect_down
        valid=np.array([q is not None for q in quote])
        exact=np.array([q is not None and q.ticks is not None for q in quote])
        out.update(paired_window_minutes=int(valid.sum()),ordered_window_minutes=int(exact.sum()),
                   ordered_activation_minutes=int(exact[:out["expected_activation_minutes"]].sum()),fully_ordered=bool(exact.all()))
        if quote[0] is None or quote[1] is None:
            # A verified latency breach cancels before a potentially missing submit opening.
            cancelled=quote[0] is not None and (lo[0]<=lower or hi[0]>=upper)
            x=nofill(int(row.utc)+1,"latency_invalidation") if cancelled else unpriced("missing_latency_or_cross_open")
            alternatives={"cross":x,"post":x,"strict":x,"touch":x}
            exit_=End(None,int(row.expiry),"missing")
        elif lo[0]<=lower or hi[0]>=upper or breached(quote[1].exit_open,lower,upper):
            status="latency_invalidation" if lo[0]<=lower or hi[0]>=upper else "opening_invalidation"
            x=nofill(int(row.utc)+1,status)
            alternatives={"cross":x,"post":x,"strict":x,"touch":x}
            exit_=End(None,int(row.expiry),"cancelled")
        else:
            exit_=held_exit(t[1:],quote[1:],lo[1:],hi[1:],lower,upper)
            immediate=Fill(quote[1].entry_open,int(t[1]),quote[1].open_ms,"cross_exact_open")
            alternatives={"cross":Wait([immediate],None,False,False,False,"crossed")}
            for name,rule in (("post","bound"),("strict","strict"),("touch","touch")):
                alternatives[name]=waiting(t[1:],quote[1:],lo[1:],hi[1:],lower,upper,int(row.limit_signed),
                                           min(row.utc+6,row.expiry),rule)
    for route,option in alternatives.items():
        a=summarize(option,exit_,row.ref_micro,int(row.flat_utc))
        out.update({route+"_"+k:v for k,v in a.items()})
    for scenario in ("post","strict","touch"):
        # Rely on quote-through only as a conditional fill model. Zero is always feasible without priority.
        for field,clip in (("lo",min),("hi",max),("stress_lo",min),("stress_hi",max)):
            a=out[f"{scenario}_{field}"]
            out[f"{scenario}_queue_{field}"]=clip(0.,a) if np.isfinite(a) else np.nan
    return out


def mark(which):
    tape=d.quotes()
    watch=d.read("WATCHES.parquet")
    x=watch[watch.phase.eq("fit")] if which=="EARLIER" else watch[watch.phase.ne("fit")]
    data=pd.DataFrame([evaluate(row,tape) for row in x.itertuples(index=False)])
    assert len(data)==len(x) and data.watch_id.is_unique
    assert (data.ordered_window_minutes<=data.paired_window_minutes).all()
    file=f"{which}_OUTCOMES.parquet";d.save(file,data)
    old=d.ordered_hours()
    known={int(h):v["sha256"] for h,v in tape.hour_receipts.items() if v.get("sha256")}
    for h in known.keys() & old.keys():
        assert known[h]==old[h]
    hours=f"{which}_TICK_HOURS.json"
    d.obj(hours,{"safe_archive":tape.safe,"read_hours":{str(h):v for h,v in sorted(tape.hour_receipts.items())},
                 "overlap_unchanged":len(known.keys() & old.keys()),"known_local_hours":len(known),
                 "provider_requests":0})
    d.seal(f"{which}_MARKED.json",[file,hours],observations=len(data))
    print("replayed",which,len(data),"unique clocks",int(data.fully_ordered.sum()),"fully ordered",flush=True)
