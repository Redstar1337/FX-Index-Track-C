"""Post-score review readback for the local control and the finite Euler supplement."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
import joblib
import history as h

P=np.array([2,3,5,7,11,13,17,19,23,29,31],dtype=float)


def check_mixture(row, stored, past):
    phase=(np.arange(256)+.5)*16
    step=2*np.pi/(16*np.log(2))
    ts=phase[:,None]+np.arange(-24,2)*step
    zp=np.prod(1/(1-P**(-(1.5+1j*ts[:,:,None]))),axis=2)
    delta=np.diff(np.log(np.abs(zp)),axis=1)
    signals=(delta-delta.mean())/(np.sqrt(2.)*delta.std())
    n=int(row.n_contig)
    weights=[]
    for curve in signals:
        observed=curve[-(n+1):-1][::-1]
        weights.append(-np.sum((past[:n]/row.vol-observed)**2))
    weights=np.exp(np.array(weights)-np.max(weights))
    weights/=weights.sum()
    z=signals[:,-1]
    low=1e4*np.log1p(-.5*row.tick/1e4)
    high=1e4*np.log1p(.5*row.tick/1e4)
    down=weights@ndtr((low/row.vol-z)*np.sqrt(2))
    upto=weights@ndtr((high/row.vol-z)*np.sqrt(2))
    desired=[down,upto-down,1-upto,1/(weights@weights)]
    np.testing.assert_allclose([stored["raw_product."+k] for k in ("down","tie","up","effective_phases")],desired,rtol=2e-9,atol=2e-10)


def main():
    h.verify_seal("EULER_ADAPTER_REGISTRATION.json")
    h.verify_seal("EULER_CALL_SEAL.json")
    review=[]
    rows=pd.read_csv(h.ROOT/"EULER_CONTRASTS.csv")
    inf=np.zeros((len(rows),52))
    forecasts_read=0
    origin=pd.Timestamp("2018-01-01",tz="UTC").value//1_000_000
    for m in h.MARKETS:
        inp=h.read_dataset("INPUT",m)
        prev=h.read_dataset("PRIOR",m)
        forward=h.read_dataset("FORWARD",m)
        tape=h.Tape(m)
        for fr in h.FRAMES:
            a=inp[inp.frame.eq(fr)].reset_index(drop=True)
            maincalls=pd.read_parquet(h.ROOT/f"CALL_{m}_{fr}.parquet")
            kept=maincalls[maincalls.rehearsal].merge(prev[prev.frame.eq(fr)],on=["decision_ms","year"],validate="one_to_one")
            kept=kept[kept.direction.ge(0)]
            label=np.eye(3)[kept.direction.to_numpy(int)]
            fit=joblib.load(h.ROOT/f"FIT_{m}_{fr}.joblib")
            scores={}
            for arm in ("local","gbm0","shuffled"):
                p=kept[[arm+"."+k for k in ("down","tie","up")]].to_numpy()
                scores[arm]=float(np.mean(((p-label)**2).sum(axis=1)))
            review.append(dict(market=m,frame=fr,core=fit["core_rows"],calibration=fit["cal_rows"],
                eligible_rehearsal=int(h.good_period(a,2017,2017).sum()),priced_rehearsal=len(kept),**scores))
            e=pd.read_parquet(h.ROOT/f"EULER_CALL_{m}_{fr}.parquet")
            ce=e[e.year.ge(2018)].reset_index(drop=True)
            ends,_,valid,ret,_,_,_=h.session_bars(tape,a.assign(eligible=True),fr)
            earlier=a.set_index("decision_ms")
            for j in [0,len(ce)//2,len(ce)-1]:
                rec=ce.iloc[j]
                t=int(rec.decision_ms)
                at=ends.get_loc(t)
                second=earlier.loc[t]
                past=ret[at-np.arange(int(second.n_contig))]
                check_mixture(second,rec,past)
                forecasts_read+=1
            f=ce.merge(forward[forward.frame.eq(fr)],on=["decision_ms","year"],validate="one_to_one")
            local=maincalls[["decision_ms","local.down","local.tie","local.up"]]
            f=f.merge(local,on="decision_ms",validate="one_to_one")
            ok=f.direction.ge(0).to_numpy()
            truth=np.eye(3)[f.loc[ok,"direction"].to_numpy(int)]
            bb=(f.loc[ok,"decision_ms"].to_numpy()-origin)//(28*h.DAY)
            for v in rows[rows.market.eq(m)&rows.frame.eq(fr)].itertuples():
                first=f.loc[ok,[v.form+"_product."+k for k in ("down","tie","up")]].to_numpy()
                if v.control=="neutral_tie":
                    pt=f.loc[ok,"cal_tie"].to_numpy()
                    other=np.column_stack([(1-pt)/2,pt,(1-pt)/2])
                else:
                    other=f.loc[ok,[v.control+"."+k for k in ("down","tie","up")]].to_numpy()
                g=((truth-other)**2-(truth-first)**2).sum(axis=1)
                np.testing.assert_allclose(g.mean(),v.gain,atol=1e-12)
                assert len(g)==v.paired
                for k in range(52):
                    inf[v.Index,k]=np.sum(g[bb==k]-g.mean())/len(g)*np.sqrt(52/51)
    scale=np.linalg.norm(inf,axis=1)
    rnd=np.random.default_rng(28081)
    trials=np.vstack([rnd.choice([-1,1],(256,52)) for _ in range(32)])
    c=np.quantile(abs(trials@(inf/scale[:,None]).T).max(axis=1),.95,method="higher")
    np.testing.assert_allclose(rows.adjusted_low,rows.gain-c*scale,atol=1e-12)
    np.testing.assert_allclose(rows.adjusted_high,rows.gain+c*scale,atol=1e-12)
    h.save_csv(h.ROOT/"REHEARSAL_READBACK.csv",pd.DataFrame(review))
    h.save(h.ROOT/"EULER_VERIFICATION.json",dict(status="PASS",direct_complex_product_posteriors_rebuilt=forecasts_read,
        independent_adjusted_intervals=len(rows),phase_sensitivity_clocks=320,core_and_rehearsal_readbacks=len(review)))
    print("Verified",forecasts_read,"phase posteriors and",len(rows),"extension intervals.")


if __name__=="__main__":
    main()
