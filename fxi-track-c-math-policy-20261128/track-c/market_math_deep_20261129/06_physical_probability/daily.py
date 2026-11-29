"""Coarse next-session check with explicit daily order ambiguity."""

import experiment as e
import numpy as np
import pandas as pd
from scipy.special import ndtr


def read_bars(market):
    days, source, _, receipt = e.m.provider(market, market)
    rows = []
    for s in days.itertuples(index=False):
        a, _ = source(s)
        complete = np.isfinite(a[:,0]).all()
        high, low = (float(a[:,1].max()),float(a[:,2].min())) if complete else (s.high,s.low)
        rows.append({"date_id": int(s.date_id), "date":s.session,"year":int(s.year),"open":a[0,0],
                     "close":a[-1,3],"hi":high,"lo":low,"adr":e.m.ruler(s,market),"complete_m1":bool(complete)})
    f = pd.DataFrame(rows)
    f["origin"] = f.close.shift(1)
    f["width"] = 1e4*np.log1p(.50*f.adr/f.origin)
    f["var"] = (1e4*np.log(f.close/f.origin)).rolling(14,min_periods=14).var(ddof=0).shift(1)
    f["issued"] = f.origin.gt(0) & f.width.gt(0) & f["var"].gt(0)
    return f,receipt


def masks(frame):
    got = frame.open.gt(0) & frame.hi.gt(0) & frame.lo.gt(0)
    in_range = frame.open.le(frame.hi) & frame.open.ge(frame.lo)
    got &= in_range
    up = frame.origin*np.exp(frame.width/1e4)
    dn = frame.origin*np.exp(-frame.width/1e4)
    o = np.select([frame.open.ge(up),frame.open.le(dn)], [1,2], default=0)
    touched = frame.hi.ge(up).astype(int)+2*frame.lo.le(dn).astype(int)
    barrier = np.where(o>0,o,np.where(touched>0,touched,4))
    terminal = np.select([frame.close.ge(up),frame.close.le(dn)], [1,2], default=4)
    return (np.where(got & frame.issued,barrier,0),np.where(frame.close.gt(0) & frame.issued,terminal,0))


def fit_earlier(full):
    earlier = full.loc[e.m.select_phase(full,"fit").index].copy()
    y = masks(earlier)
    selected = []
    for mask in y:
        label = e.classes(mask)
        ok = label >= 0
        count = np.bincount(label[ok],minlength=3)
        selected.append({"rows":int(ok.sum()),"class_counts":count.tolist(),
                         "p":((count+1)/(count.sum()+3)).tolist() if count.sum() >= 30 else None})
    return selected


def issue(frame, fitted):
    hold = frame[frame.date_id.ge(e.m.gate_end-365)].copy()
    hold = hold[(hold.year.ge(2018)) | (hold.date_id.lt(e.m.gate_end) & hold.year.eq(2017))]
    u = hold[hold.issued]
    p = e.physics.passage(u.width,u.width,0.,u["var"])
    tail = ndtr(-u.width.to_numpy()/np.sqrt(u["var"].to_numpy()))
    term = np.column_stack((tail,tail,1-2*tail))
    prediction = {}
    for j,(name,law) in enumerate((("barrier",p),("terminal",term))):
        freq = fitted[j]["p"]
        for c in range(3):
            prediction[f"{name}_physical_{c}"] = law[:,c]
            prediction[f"{name}_earlier_frequency_{c}"] = np.full(len(u),freq[c] if freq else np.nan)
    info = hold[["date_id","date","year","adr","issued"]]
    return info.join(pd.DataFrame(prediction,index=u.index))


def score(frame):
    rows = []
    for horizon in ("barrier","terminal"):
        for label,group in [("all",frame[frame.year.ge(2018)])] + list(frame.groupby("year")):
            m = group[horizon+"_mask"].to_numpy()
            support = m>0
            admissible = (m[:,None] & np.array([1,2,4]))!=0
            known = admissible.sum(axis=1)==1
            for model in ("physical","earlier_frequency"):
                p = group[[f"{horizon}_{model}_{c}" for c in range(3)]].to_numpy(float)
                ok = support & np.isfinite(p).all(axis=1)
                good = known & ok
                y = admissible.argmax(axis=1)
                l = (p**2).sum(axis=1)[:,None]+1-2*p
                rows.append({"market":group.market.iloc[0],"target":horizon,"year":label,"model":model,
                             "eligible":len(group),"issued":int(group.issued.sum()),"observed_partial":int(support.sum()),
                             "resolved":int(known.sum()),"ambiguous":int((support & ~known).sum()),
                             "resolved_scored":int(good.sum()),
                             "brier":float(l[np.flatnonzero(good),y[good]].mean()) if good.any() else np.nan,
                             "log_loss":float(-np.log(np.clip(p[np.flatnonzero(good),y[good]],1e-8,1)).mean()) if good.any() else np.nan,
                             "possible_low_brier":float(np.min(np.where(admissible[ok],l[ok],np.inf),axis=1).mean()) if ok.any() else np.nan,
                             "possible_high_brier":float(np.max(np.where(admissible[ok],l[ok],-np.inf),axis=1).mean()) if ok.any() else np.nan})
    return rows


def main():
    e.verify("FIT_LOCK.json")
    input_sets, proofs, files = {},{},[]
    for n in e.m.MARKETS:
        full,source = read_bars(n)
        earlier = fit_earlier(full)
        calls = issue(full,earlier)
        name = f"DAILY_CALLS_{n}.parquet"
        e.write_table(name,calls)
        files.append(name)
        input_sets[n] = full[full.date_id.isin(calls.date_id)]
        proofs[n] = {"source":source,"training":earlier}
    e.write_json("DAILY_TRAINING.json",proofs)
    e.seal("DAILY_CALL_LOCK.json",[*files,"DAILY_TRAINING.json","daily.py"],forward_targets_joined=0)
    result = []
    for n,full in input_sets.items():
        calls=e.read_table(f"DAILY_CALLS_{n}.parquet")
        np.testing.assert_array_equal(calls.date_id,full.date_id)
        b,t=masks(full)
        joined=calls.assign(market=n,barrier_mask=b,terminal_mask=t)
        name = f"DAILY_LABELS_{n}.parquet"
        e.write_table(name,joined[["date_id","barrier_mask","terminal_mask"]])
        result.extend(score(joined))
        files.append(name)
    e.write_table("DAILY_SCORES.csv",pd.DataFrame(result))
    e.seal("DAILY_LOCK.json",["DAILY_CALL_LOCK.json","DAILY_SCORES.csv",*files],reserve_decoded=False)
    print("scored next-session coarse forecast",len(result),flush=True)


if __name__ == "__main__":
    main()
