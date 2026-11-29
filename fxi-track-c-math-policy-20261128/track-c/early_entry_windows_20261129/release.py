"""Constructed edge cases, prospective example choices and final release before settlement."""
import sys
import common as c
import numpy as np
import pandas as pd
from models import actions
from delay import delayed
from clock_alignment import attach


def fixtures():
    ev=np.array([[2,1],[1,2],[1,1],[-1,2],[2,2],[2,3]],dtype=float)
    p=np.array([[.2,.2],[.2,.2],[.2,.2],[.2,.2],[.2,.05],[.2,.2]])
    sd,both=actions(ev,p,np.array([1,1,1,1,1,0],dtype=bool),.05)
    np.testing.assert_array_equal(sd,[1,-1,0,-1,1,0])
    x=np.tile([100.,100.,99.8,99.8,100.2,100.2,100.1],(30,1))
    state=delayed(x,1,5,99.,5,10.,.1,0.,0.,.01)
    assert state[0]==1 and state[2]==29
    y=x.copy();y[7,2]=98.5
    assert delayed(y,1,5,99.,5,10.,.1,0.,0.,.01)[:2]==(0,7)
    y[7,3]=98.7
    assert delayed(y,1,5,99.,5,10.,.1,0.,0.,.01)[:2]==(0,6)
    y=x.copy();y[7]=np.nan
    assert delayed(y,1,5,99.,5,10.,.1,0.,0.,.01)[0]==3
    y[9,2]=98.8;y[9,3]=98.9
    assert delayed(y,1,5,99.,5,10.,.1,0.,0.,.01)[0]==0
    assert delayed(x,1,25,99.,5,10.,.1,0.,0.,.01)[:2]==(0,8)
    # Counterexample at a pivot minute opening and its closing boundary.
    legs=pd.DataFrame([dict(ruler="primary",confirmed=1,size_px=4.,scale=10.,start_i=6,end_i=16,date_id=1,side=1)])
    starts=pd.DataFrame(dict(date_id=[1]*4,side=[1]*4,entry_i=[5,6,7,14],first25=[10,10,15,16]))
    linked=attach(starts,legs,25)
    np.testing.assert_array_equal(linked.start_i,[-1,6,6,-1])
    c.save(c.ROOT/"FIXTURES.json",dict(status="PASS",arbitration_cases=6,delayed_path_cases=6,physical_clock_cases=4))


def issue_examples():
    rows=[]
    for m in c.MARKETS:
        days=c.roster(m,"forward").set_index("date_id")
        for fr in c.FRAMES:
            calls=pd.read_parquet(c.ROOT/f"CALLS_{m}_{fr}.parquet").query("year>=2018")
            feats=pd.read_parquet(c.ROOT/f"FEATURES_{m}_{fr}.parquet",columns=c.KEY+["original_stop_signed"]).set_index(c.KEY)
            for label,mask in (("first_long",calls.full==1),("first_short",calls.full==-1),
                ("first_scorable_pass",(calls.full==0)&calls.seen&calls.adr.notna()),("first_both_qualify",calls.full_both)):
                d=calls[mask].head(1)
                if not len(d):continue
                r=d.iloc[0];session=days.loc[r.date_id];sign=int(r.full)
                t=int(r.t);abs_time=int(session.open_minute)+t
                rows.append(dict(market=m,frame=fr,choice=label,session=session.session,date_id=int(r.date_id),t=t,
                    utc=pd.to_datetime(abs_time,unit="m",utc=True).isoformat(),side=sign,adr=r.adr,
                    prospective_stop=sign*feats.loc[(r.date_id,t,sign),"original_stop_signed"] if sign else np.nan,
                    long_ev=r.full_net_long,short_ev=r.full_net_short,long_p=r.full_p_long,short_p=r.full_p_short))
    c.save_csv(c.ROOT/"ISSUED_EXAMPLES.csv",pd.DataFrame(rows))


def lock():
    assert not list(c.ROOT.glob("FORWARD_*.parquet"))
    assert not any(c.load(c.ROOT/"DECISION_gate.json")["passed"].values())
    fixtures();issue_examples()
    files=["INPUTS.json","MODEL_DESIGN.json","DESIGN_DECISIONS.md","books.py","delay.py","diagnostics.py","release.py",
           "clock_alignment.py","verify_early.py","REVIEW_IMPLEMENTATION.json","OPUS_IMPLEMENTATION.txt","IMPLEMENTATION_ACTIONS.md",
           "DECISION_gate.json","CONTRASTS_gate.csv","PROBABILITY_gate.csv","CAPTURE_gate.csv","ISSUED_EXAMPLES.csv","FIXTURES.json"]
    for m in c.MARKETS:
        for stage in ("CALL","FEATURES","PRIOR"):
            nm=f"{stage}_SEAL_{m}.json";c.verify(nm);files.append(nm)
        for suffix in (f"AUDIT_prior_{m}.json",f"PHYSICAL_TIMING_{m}.csv",f"PHYSICAL_COVERAGE_{m}.csv",
                       f"PHYSICAL_WINDOW_DAY_NET_{m}.csv",f"DELAY_SUMMARY_gate_{m}.csv"):
            files.append(suffix)
    if (c.ROOT/"SUPPLEMENT_CODE.json").exists():
        c.verify("SUPPLEMENT_CODE.json");files.append("SUPPLEMENT_CODE.json")
        files+=["PREFORWARD_SHIFT.csv","TIMING_CONTRASTS_gate.csv","EXPOSURE_OVERLAP_gate.csv","CLEAN_GATE_EFFECT_gate.csv",
                "UNRESOLVED_STRESS_gate.csv","DAY_RESULT_gate.csv"]
        for m in c.MARKETS:
            files += [f"OOF_ECON_{m}.csv",f"OOF_CALLS_{m}.parquet",f"OOF_FITS_{m}.joblib",f"AUDIT_DELAY_gate_{m}.json"]
    c.seal("FORWARD_LOCK.json",files,new_forward_payoffs_joined=0,source_tip="10e4cf1c032222a519db8f633043fbed235f8baf",
        latest_session=c.old.LAST,reserve_start="2022-01-01",held_heads_earned=0)
    print(c.digest(c.ROOT/"FORWARD_LOCK.json"),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="fixtures":fixtures()
    else:lock()
