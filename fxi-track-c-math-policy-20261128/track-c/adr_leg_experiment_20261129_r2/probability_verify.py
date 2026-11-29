"""Independent proper-score, release chronology, and monotonicity readback."""
import json
import numpy as np
import pandas as pd
import leg_sources as s


def run():
    c=pd.read_csv(s.ROOT/"PROBABILITY_CONTRASTS.csv")
    shape=np.zeros((len(c),52));counts=0;prob_rows=0
    for m in s.MARKETS:
        for fr in s.FRAMES:
            calls=pd.read_parquet(s.ROOT/f"CALL_{m}_{fr}.parquet")
            f=calls[calls.year.ge(2018)].sort_values("pid").reset_index(drop=True)
            raw=pd.read_parquet(s.ROOT/f"FORWARD_{m}_{fr}.parquet")
            px=pd.read_parquet(s.ROOT/f"PCALL_{m}_{fr}_adr.parquet").set_index("pid").loc[f.pid]
            b=(f.date_id.to_numpy()-np.datetime64("2018-01-01").astype(int))//28
            for aid,route in enumerate(s.ROUTES):
                y=raw[raw.route_id.eq(aid)].set_index("pid").loc[f.pid]
                for arm in ("price","structure"):
                    for kind in ("joint","conditional"):
                        pp=px[[f"{route}.{k}.{kind}.{arm}" for k in ("010","020","025","030","050")]].to_numpy()
                        defined=np.isfinite(pp).all(axis=1)
                        assert (np.diff(pp[defined],axis=1)<=1e-12).all()
                        if kind=="joint":
                            assert (pp[defined]<=px.loc[defined,f"{route}.fill.joint.{arm}"].to_numpy()[:,None]+1e-12).all()
                        cl=px[f"{route}.clean025.{kind}.{arm}"].to_numpy()
                        assert np.all(cl[np.isfinite(cl)]<=pp[np.isfinite(cl),2]+1e-12)
                        prob_rows+=int(defined.sum())
                for r in c[c.market.eq(m)&c.frame.eq(fr)&c.route.eq(route)].itertuples():
                    status=y.status.to_numpy();fill=np.isin(status,[1,2])
                    if r.tag=="025":
                        lo=fill&(y.mfe_lo.to_numpy()>=.25*f.adr.to_numpy())
                        hi=np.where(fill,y.mfe_hi.to_numpy()>=.25*f.adr.to_numpy(),status!=0)
                    else:
                        lo=fill&y.clean_lo_025.eq(1).to_numpy()
                        hi=np.where(fill,y.clean_hi_025.eq(1).to_numpy(),status!=0)
                    p=px[f"{route}.{r.tag}.{r.condition}.structure"].to_numpy()
                    q=px[f"{route}.{r.tag}.{r.condition}.price"].to_numpy()
                    keep=f.adr.notna().to_numpy()&np.isfinite(p)&np.isfinite(q)
                    if r.condition=="conditional":keep &=fill
                    ok=keep&(lo==hi)
                    assert int(ok.sum())==r.graded
                    yy=lo[ok].astype(float)
                    dif=(q[ok]-p[ok])*(q[ok]+p[ok]-2*yy)
                    np.testing.assert_allclose(r.gain,dif.mean(),atol=2e-12)
                    g0=q*q-p*p;g1=(1-q)**2-(1-p)**2
                    lower=np.where(~lo&hi,np.minimum(g0,g1),np.where(lo,g1,g0))
                    np.testing.assert_allclose(r.missing_lower,lower[keep].mean(),atol=2e-12)
                    blocks=b[ok]
                    ids=np.unique(blocks)
                    for k in ids:shape[r.Index,k]=(dif[blocks==k]-dif.mean()).sum()/len(dif)*np.sqrt(len(ids)/(len(ids)-1))
                    counts+=1
    std=np.linalg.norm(shape,axis=1);z=np.divide(shape,std[:,None],out=np.zeros_like(shape),where=std[:,None]>1e-14)
    draws=np.random.default_rng(29162).choice([-1,1],size=(8192,52))
    crit=float(np.quantile(np.max(abs(draws@z.T),axis=1),.95,method="higher"))
    np.testing.assert_allclose(c.joint_low,c.gain-crit*std,atol=2e-12)
    np.testing.assert_allclose(c.joint_high,c.gain+crit*std,atol=2e-12)
    assert counts==len(c)
    s.save(s.ROOT/"PROBABILITY_VERIFICATION.json",dict(status="PASS",independently_reconstructed_designated_contrasts=counts,
        monotone_row_menu_route_condition_checks=prob_rows,critical=crit))
    print("Proper-score checks",counts,prob_rows)


if __name__=="__main__":run()
