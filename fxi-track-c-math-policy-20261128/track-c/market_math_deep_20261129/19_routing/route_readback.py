"""Independent ordered-tick replay, cash bounds and scheduling checks."""
from types import SimpleNamespace as N
import numpy as np
import pandas as pd
import route_input as d
import route_paths as x


def fixtures():
    n=np.array([10,11,12])

    def q(e,o,m,ticks=None):
        return N(entry_open=e,exit_open=o,entry_possible=m,open_ms=600000,ticks=ticks)

    tail=q(107,106,106)
    ordinary=q(105,104,100)
    safe=x.waiting(n,[ordinary,tail,tail],[97,104,104],[110,107,107],90,120,101,12,"bound")
    assert safe.fills[0].price==101 and safe.nofill_minute is None
    ambiguous=x.waiting(n,[ordinary,tail,tail],[89,104,104],[110,107,107],90,120,101,12,"bound")
    end=x.held_exit(n,[ordinary,tail,tail],[89,104,104],[110,107,107],90,120)
    assert ambiguous.order_ambiguous and ambiguous.nofill_minute==11 and end.minute==11
    y=x.summarize(ambiguous,end,100.,19)
    assert y["fill_min"]==0 and y["fill_max"]==1 and y["lo"]==0 and y["hi"]>0
    impossible=x.waiting(n,[ordinary,tail,tail],[89,104,104],[110,107,107],90,120,89,12,"bound")
    assert not impossible.fills and impossible.nofill_minute==11
    ordered=q(105,104,101,(np.array([600000,600005]),np.array([105,101]),np.array([104,100])))
    strict=x.waiting(n,[ordered,tail,tail],[100,104,104],[110,107,107],90,120,101,12,"strict")
    touch=x.waiting(n,[ordered,tail,tail],[100,104,104],[110,107,107],90,120,101,12,"touch")
    assert not strict.fills and strict.nofill_minute==12 and touch.fills[0].utc_ms==600005
    simultaneous=q(105,104,101,(np.array([600000,600005]),np.array([105,100]),np.array([104,88])))
    nofill=x.waiting(n,[simultaneous,tail,tail],[88,104,104],[110,107,107],90,120,101,12,"touch")
    assert not nofill.fills and nofill.nofill_minute==11
    missing=x.held_exit(n,[ordinary,None,tail],[89,np.nan,104],[110,np.nan,107],90,120)
    y=x.summarize(safe,missing,100.,20)
    assert y["fill_min"]==1 and y["unbounded"] and y["release"]==20
    return 7


def exact_replay(data):
    from verify_routing import ticket
    tape=d.quotes()
    fully=data[data.fully_ordered & data.candidate]
    g=fully.sort_values("utc").groupby(["phase","roster","year"],sort=True).head(6).drop_duplicates("watch_id")
    facts={"replayed_clocks":len(g),"physical_route_replays":0,"exact_samples":[]}
    checked_examples=set()
    for r in g.itertuples(index=False):
        side=int(r.side)
        anchor=N(side=side,decision_utc_minute=int(r.utc),expiry_utc_minute=int(r.expiry),
                 target_micro=side*r.protect_up,stop_micro=side*r.protect_down,limit_micro=side*r.limit_signed,
                 ref_micro=r.ref_micro)
        vals={}
        for name,action,touch in (("cross","cross",False),("strict","post",False),("touch","post",True)):
            net,entry,stamp,equals,simultaneous=ticket(tape,anchor,action,touch)
            np.testing.assert_allclose([net,net],[getattr(r,name+"_lo"),getattr(r,name+"_hi")],rtol=1e-10,atol=1e-8)
            assert int(entry is not None)==getattr(r,name+"_fill_min")
            if entry is not None:
                assert entry==getattr(r,name+"_entry_micro_min") and stamp==getattr(r,name+"_entry_first_ms")
            vals[name]={"net_bps":float(net),"entry_micro":int(entry) if entry is not None else None,
                       "entry_open_ms":int(stamp) if stamp is not None else None,
                       "equals_skipped":int(equals),"first_trigger_same_tick":int(simultaneous)}
            facts["physical_route_replays"]+=1
        mode=(r.phase,r.roster)
        if mode not in checked_examples:
            checked_examples.add(mode)
            facts["exact_samples"].append({"roster":r.roster,"phase":r.phase,"utc_minute":int(r.utc),
                                         "side":side,"quote_bracket":[anchor.stop_micro,anchor.target_micro],"arms":vals})
    custody={}
    for name in ("EARLIER_TICK_HOURS.json","LATER_TICK_HOURS.json"):
        custody.update(d.c.load(d.ROOT/name)["read_hours"])
    for hour,receipt in tape.hour_receipts.items():
        if receipt.get("sha256"):
            assert custody[str(hour)]["sha256"]==receipt["sha256"]
    assert len(g)>0
    return facts


def generation_check(watch,roster,calls):
    s=d.session_list()
    known=roster[roster.roster.eq("broad")]
    expected=[]
    for day in s.itertuples(index=False):
        every=[list(range(j*int(day.n)//6+1,(j+1)*int(day.n)//6+1)) for j in range(6)]
        for j,bars in enumerate(every):
            centre=(bars[0]+bars[-1])//2
            expected.append((day.date_id,5*min(bars[-1],max(bars[0],centre+d.hashed_slot(day.date_id,j)))))
    assert expected==list(known[d.ID].itertuples(index=False,name=None))
    assert len(watch)==roster.watch_id.nunique()
    assert (watch.entry_fit_end_year<watch.year).all() and watch.year.max()==2021
    assert watch.loc[watch.candidate,"side"].isin([-1,1]).all()
    check=watch.set_index("watch_id")
    positive=check.loc[roster[roster.roster.eq("positive")].watch_id]
    assert positive.side_score.gt(0).all()
    assert (positive.expiry<=positive.flat_utc).all()
    match=["phase","roster","side","slot","wide","fast","candidate"]
    for _,piece in calls.groupby(match):
        assert sorted(piece.direct)==sorted(piece.same_mix)
        assert sorted(piece.forced)==sorted(piece.forced_mix)
    direct=np.where(calls.hgb_cross.gt(0)&calls.hgb_cross.gt(calls.hgb_post),"cross",
                    np.where(calls.hgb_post.gt(0)&calls.hgb_post.gt(calls.hgb_cross),"post","cash"))
    assert np.array_equal(calls.direct,direct)


def score_readback(marks,books):
    primary=books[(books.roster=="broad")&(books.phase=="forward")].copy()
    raw=marks[(marks.roster=="broad")&(marks.phase=="forward")].copy()
    keys=["watch_id","phase","roster","date_id","t","year"]
    bounds=[f"{a}_{b}" for a in ("cross","post") for b in ("lo","hi")]
    raw=raw[keys+["utc","direct","best_fixed","forced","forced_mix","cross_release","post_release",*bounds]]
    raw=raw.rename(columns={key:"archive_"+key for key in bounds})
    compare=pd.read_csv(d.ROOT/"CONTRASTS.csv")
    checks=0
    for mode,pane in primary.groupby("mode"):
        pool=pane.merge(raw,on=keys,validate="one_to_one")
        for arm in ("direct","best_fixed","forced","forced_mix"):
            active_t=0
            last=0
            for item in pool.itertuples(index=False):
                if item.date_id!=last:
                    active_t=0
                    last=item.date_id
                original=getattr(item,arm)
                side="cash" if mode=="one_live_instruction" and item.utc<=active_t else original
                assert side==getattr(item,arm+"_effective")
                if side!="cash":
                    active_t=getattr(item,side+"_release")
                price_lo=0. if side=="cash" else getattr(item,"archive_"+side+"_lo")
                price_hi=0. if side=="cash" else getattr(item,"archive_"+side+"_hi")
                np.testing.assert_allclose([price_lo,price_hi],[getattr(item,arm+"_lo"),getattr(item,arm+"_hi")],
                                           rtol=0,atol=0,equal_nan=True)
                checks+=1
        same=pool.direct_effective.eq(pool.best_fixed_effective)
        gain=(pool.direct_lo-pool.best_fixed_hi).mask(same,0.)
        expected=compare[(compare.phase=="forward")&(compare.roster=="broad")&(compare["mode"]==mode)&
                         (compare.scenario=="quote")&(compare.test=="direct")&(compare.base=="best_fixed")&
                         (compare.statistic=="lower")].iloc[0]
        np.testing.assert_allclose([gain.sum()/len(gain),gain.groupby(pool.date_id).mean().mean()],
                                   [expected.known_lower_per_original,expected.gain],atol=1e-10)
        assert int(gain.isna().sum())==expected.paired_unbounded
    return checks


def run():
    for phase in ("WATCH_LOCK","EARLIER_MARKED","FORECAST_LOCK","ASSESSMENT_LOCK","LATER_MARKED","SCORE_SEAL"):
        d.verify(phase+".json")
    assert d.source_bindings()==d.c.load(d.ROOT/"SOURCE_BINDINGS.json")
    w=d.read("WATCHES.parquet");r=d.read("ROSTERS.parquet");i=d.read("ISSUED_CALLS.parquet")
    generation_check(w,r,i)
    data=d.read("WATCH_MARKS.parquet")
    books=d.read("BOOK_READBACK.parquet")
    pd.testing.assert_frame_equal(data[i.columns],i,check_dtype=True)
    bounded=data.post_queue_lo.notna()
    assert (data.loc[bounded,"post_queue_lo"]<=0).all() and (data.loc[bounded,"post_queue_hi"]>=0).all()
    for nm in ("EARLIER_TICK_HOURS.json","LATER_TICK_HOURS.json"):
        receipt=d.c.load(d.ROOT/nm)
        assert receipt["provider_requests"]==0 and receipt["safe_archive"]["latest_decoded_normalized_minute"]<"2022-01-01"
    checked=score_readback(data,books)
    proof={"status":"PASS","threshold_and_mixture_checked":len(i),"watch_generation_checked":len(r),
           "independent_main_book_action_and_payoffs":checked,"constructed_branch_checks":fixtures(),
           "strict_ordered_tick_readback":exact_replay(data),"reserve_outcome_opens":0}
    d.obj("VERIFICATION.json",proof)
    if (d.ROOT/"DELIVERY.json").exists():
        d.verify("DELIVERY.json")
    print("verified",len(i),"forecast calls and",proof["strict_ordered_tick_readback"]["physical_route_replays"],
          "physical tick replays")
