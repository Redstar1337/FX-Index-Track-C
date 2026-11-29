"""Independently validate historical feature sources, exact-clock orientation and raw returns."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import sys
import json
import project_features as p
import numpy as np

BASE=p.ROOT.parent/"market_math_wave1_20261129"
sys.path.insert(0,str(BASE))
import common as c

def run():
    assert p.digest(BASE/"DELIVERY.json")=="586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
    refs={};examples=[]
    for m in p.MARKETS:
        raw=c.source.Tape(m)
        assert raw.receipt["latest_decoded_normalized_minute"][:10]<"2022-01-01"
        for fr in p.FRAMES:
            clocks,a,names,seal,defs=p.tape(m,fr)
            fields=["return_1_bps","close_from_open_tr20","source_spread_bps",*p.MOMENTUM]
            pos=np.flatnonzero((clocks>=p.LOW+20000)&(clocks<p.LOW+365*1440)&np.isfinite(a[:,0,names.index("return_1_bps")]))
            sample=pos[::max(1,len(pos)//60)]
            checked=0;maxerr=0.;mismatch_examples=[]
            for i in sample:
                t=int(clocks[i]);need=np.arange(t-2*fr,t,dtype="int64")*60000
                ii=raw.index.get_indexer(need)
                if (ii<0).any() or not raw.valid[ii].all():continue
                f,supported=p.lookup(m,fr,np.array([t,t]),[1,-1],fields)
                assert supported.all() and np.isclose(f.return_1_bps.iloc[0],-f.return_1_bps.iloc[1])
                a1=raw.x["bid_close"][ii[fr-1]];a2=raw.x["bid_close"][ii[-1]]
                val=1e4*np.log(a2/a1);obs=float(f.return_1_bps.iloc[0]);err=abs(obs-val)
                maxerr=max(maxerr,err)
                if not np.isclose(obs,val,atol=5e-5,rtol=2e-5):
                    mismatch_examples.append({"t":t,"raw":val,"stored":obs})
                if checked==0:examples.append(dict(market=m,frame=fr,minute=t,bid_previous=float(a1),bid_latest=float(a2),raw_return_bps=val,stored_return_bps=obs))
                checked+=1
                if checked>=8:break
            if not checked or mismatch_examples:raise ValueError((m,fr,checked,mismatch_examples[:2]))
            refs[f"{m}_{fr}"]=dict(rows=len(clocks),fields=len(names),source_seal=seal,raw_return_checks=checked,max_abs_error=maxerr,
                first_minute=int(clocks[0]),last_minute=int(clocks[-1]))
    v,_=p.lookup("EURUSD",5,np.array([p.LOW]),1,["return_1_bps"])
    dry=c.load(BASE/"SOURCE_LIMITS.json");o={"archive":p.ARCHIVE_PIN,"files_sha256":{n:p.digest(p.ROOT/n) for n in ["project_features.py","audit_inputs.py","BRIEF.md","SOURCE_MAP.md","REVIEW_STANDARD.md"]},"checked_cells":refs,"raw_examples":examples,"last_eligible_development":dry["development"][1],"decision_books_columns_read":["decision_minute"],"payoff_fields_loaded":0}
    c.save(p.ROOT/"PROJECT_FEATURE_AUDIT.json",o)
if __name__=="__main__":run()
