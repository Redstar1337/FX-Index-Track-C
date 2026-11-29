"""Fit ordinal heads and calibrate earlier-only before issuing forward calls."""
from io import BytesIO
import sys

import remaining_adr as r
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from path_bounds import HEADS, bins

ARMS = {head: ("empirical", "ordinary", "adr10", "adr14", "adr20", "slot", "state") for head in HEADS[:3]}
ARMS.update({head: ("empirical", "ordinary", "adr14", "state") for head in HEADS[3:]})
TERMINAL = ("empirical", "ordinary", "state")
TEMPS = (1., .85, 1.15, 1.35)
OPT = dict(max_iter=24, max_leaf_nodes=9, min_samples_leaf=65, learning_rate=.075,
           early_stopping=False, random_state=291104)
SESSION_SPLITS = ("whole", "early", "middle", "late", "quiet", "active", "no_prior_vol")


def key(head, arm, k):
    return f"{head}_{arm}_{k+1}"


def targets(f, head):
    return bins(f[f"{head}_lo"].to_numpy(), f[f"{head}_hi"].to_numpy(), head)


def features(x, stats):
    x = x.copy()
    x["used_slot"] = x.span_bps / x.slot.map(stats["span_slots"]).fillna(stats["span_default"]).clip(lower=1e-6)
    x["sigma"] = x.prior_vol.fillna(x.slot.map(stats["vol_slots"])).fillna(stats["vol_default"]).clip(lower=1e-8)
    x["used_vol"] = x.span_bps / (x.sigma*np.sqrt(x.t.clip(lower=1)))
    x["quiet"] = np.where(x.prior_vol.isna(), -1, np.where(x.prior_vol.le(stats["vol_default"]), 1, 0))
    return x


def frequency_bins(x):
    horizon = np.digitize(x.horizon, [15, 30, 45])
    ratio = x.sigma * np.sqrt(x.horizon.clip(lower=0)) / x.adr_bps
    vol = np.digitize(ratio, [.15, .30, .50, .75, 1.])
    risk = np.digitize(x.risk_bps / x.adr_bps, [.025, .05, .10, .20])
    return (horizon * 6 + vol) * 5 + risk


def frequency_fit(x, y, w):
    base = np.bincount(y, weights=w, minlength=4)
    base = base / base.sum()
    index = frequency_bins(x)
    table = np.stack([np.bincount(index, weights=w*(y == k), minlength=120) for k in range(4)], axis=1)
    return (table + 40*base) / (table.sum(axis=1, keepdims=True) + 40)


def distribution_fit(x, y, w, arm):
    if arm == "empirical":
        return frequency_fit(x, y, w)
    model = HistGradientBoostingClassifier(**OPT, l2_regularization=5.)
    return model.fit(x[r.ORDINARY + r.EXTRA[arm]], y, sample_weight=w)


def predict(model, x, arm):
    if arm == "empirical":
        return model[frequency_bins(x)]
    out = np.zeros((len(x), 4))
    out[:, model.classes_.astype(int)] = model.predict_proba(x[r.ORDINARY + r.EXTRA[arm]])
    return out


def tails(raw, temperature):
    probs = np.maximum(raw, 1e-12)**(1./temperature)
    probs /= probs.sum(axis=1, keepdims=True)
    return np.cumsum(probs[:, :0:-1], axis=1)[:, ::-1]


def fit_cell(market, frame):
    r.verify("REGISTRATION.json")
    r.verify(f"OUTCOMES_prior_{market}.json")
    x = r.decision_features(market, frame, "all")
    train_prefix = x.loc[r.phase_dates(x, "train") & x.common & x.side.eq(1)]
    stats = {
        "span_slots": train_prefix.groupby("slot").span_bps.quantile(.8).to_dict(),
        "vol_slots": train_prefix.groupby("slot").prior_vol.median().dropna().to_dict(),
        "span_default": float(train_prefix.span_bps.quantile(.8)),
        "vol_default": float(train_prefix.prior_vol.median()),
    }
    assert np.isfinite(list(stats.values())[2:]).all() and stats["vol_default"] > 0
    prior_out = r.read_table(r.ROOT / f"OUTCOMES_prior_{market}_{frame}.parquet")
    paired = x[x.year.le(2017)].merge(prior_out, on=r.KEY, how="outer", indicator=True, validate="one_to_one")
    assert paired["_merge"].eq("both").all() and np.array_equal(paired.issued, paired.status.gt(0))
    train = features(paired[r.phase_dates(paired, "train") & paired.common], stats)
    gate = features(paired[r.phase_dates(paired, "gate") & paired.common], stats)
    forward = features(x[r.phase_dates(x, "forward")], stats)
    issued = forward[forward.issued].copy()
    common = issued.common.to_numpy()
    forward_calls = forward[r.KEY + [
        "year", "issued", "common", "seen", "decision_minute", "mature_minute", "adr", "time_frac",
        "horizon", "prior_vol", "quiet", "project_clock",
    ]].copy()
    for field in r.PROJ:
        forward_calls[f"has_{field}"] = forward[f"project_{field}"].notna()
    gate_rows = []
    models = {}
    temperatures = {}
    for head in HEADS:
        lo, hi = targets(train, head)
        train_known = lo == hi
        t = train.loc[train_known]
        y = lo[train_known]
        assert np.unique(y).size == 4, (market, frame, head, np.bincount(y))
        w = r.prior.weights(t.date_id)
        glo, ghi = targets(gate, head)
        gate_known = glo == ghi
        g = gate.loc[gate_known]
        gy = glo[gate_known, None] > np.arange(3)
        gw = r.prior.weights(g.date_id)
        for arm in ARMS[head]:
            model = distribution_fit(t, y, w, arm)
            raw = predict(model, g, arm)
            losses = [float(np.average(((tails(raw, t) - gy)**2).mean(axis=1), weights=gw)) for t in TEMPS]
            temperature = TEMPS[int(np.argmin(losses))]
            models[(head, arm)] = model
            temperatures[(head, arm)] = temperature
            gate_rows.append({
                "head": head, "arm": arm, "train_rows": len(y), "train_days": int(t.date_id.nunique()),
                "gate_rows": len(gy), "gate_days": int(g.date_id.nunique()), "temperature": temperature,
                **{f"loss_t{tp}": score for tp, score in zip(TEMPS, losses, strict=True)},
                **{f"train_bin{k}": int((y == k).sum()) for k in range(4)},
            })
            if arm == "ordinary":
                ordinary = tails(predict(model, issued, arm), temperature)
                pred = ordinary
            elif arm == "empirical":
                pred = tails(predict(model, issued, arm), temperature)
            else:
                pred = ordinary.copy()
                pred[common] = tails(predict(model, issued.loc[common], arm), temperature)
            for k in range(3):
                forward_calls[key(head, arm, k)] = pd.Series(pred[:, k].astype("float32"), index=issued.index)
        print("fit", market, frame, head, len(y), len(gy), flush=True)

    terminal = train[train.status.eq(3) & train.deadline_dist.notna()]
    tw = r.prior.weights(terminal.date_id)
    y = terminal.deadline_dist.to_numpy()
    order = np.argsort(y, kind="stable")
    median = float(y[order][np.searchsorted(np.cumsum(tw[order]), tw.sum()/2)])
    for arm in TERMINAL:
        if arm == "empirical":
            model = median
            forecast = np.full(len(issued), median)
        else:
            model = HistGradientBoostingRegressor(**OPT, loss="quantile", quantile=.50)
            model.fit(terminal[r.ORDINARY + r.EXTRA[arm]], y, sample_weight=tw)
            if arm == "ordinary":
                forecast = model.predict(issued[r.ORDINARY])
                ordinary_terminal = forecast
            else:
                forecast = ordinary_terminal.copy()
                forecast[common] = model.predict(issued.loc[common, r.ORDINARY + r.EXTRA[arm]])
        models[("terminal", arm)] = model
        forward_calls[f"terminal_{arm}"] = pd.Series(forecast.astype("float32"), index=issued.index)

    options = {
        "market": market, "frame": frame,
        "models": models, "temperatures": temperatures, "stats": stats,
        "terminal_train_rows": len(terminal),
        "last_train_maturity": int(train.mature_minute.max()),
        "last_gate_maturity": int(gate.mature_minute.max()),
    }
    suffix = f"{market}_{frame}"
    names = [f"MODEL_{suffix}.joblib", f"ISSUED_{suffix}.parquet", f"GATE_{suffix}.csv"]
    buff = BytesIO()
    joblib.dump(options, buff, compress=3)
    with (r.ROOT / names[0]).open("xb") as f:
        f.write(buff.getbuffer())
    r.write_frame(names[1], forward_calls)
    r.write_frame(names[2], pd.DataFrame(gate_rows))
    r.seal(f"ISSUED_{suffix}.json", names, train_rows=len(train), gate_rows=len(gate),
           last_train_maturity=options["last_train_maturity"], last_gate_maturity=options["last_gate_maturity"],
           forward_rows=len(forward), forward_issued=int(forward.issued.sum()), forward_labels_joined=0)


def lock():
    r.verify("REGISTRATION.json")
    names = []
    for market in r.MARKETS:
        for frame in r.FRAMES:
            receipt = f"ISSUED_{market}_{frame}.json"
            signed = r.verify(receipt)
            assert signed["forward_labels_joined"] == 0
            assert signed["last_train_maturity"] < r.TRAIN_STOP[0] and signed["last_gate_maturity"] < r.CAL_STOP[0]
            names += [receipt, *signed["files"]]
        donor = next(other for other in r.MARKETS if other != market)
        obj = joblib.load(r.ROOT / f"MODEL_{donor}_5.joblib")
        x = r.decision_features(market, 5, "forward")
        x = features(x[x.common], obj["stats"])
        out = x[r.KEY].copy()
        for head in HEADS[:3]:
            for arm in ("ordinary", "adr14"):
                pair = (head, arm)
                pred = tails(predict(obj["models"][pair], x, arm), obj["temperatures"][pair])
                for k in range(3):
                    out[key(head, f"donor_{arm}", k)] = pred[:, k].astype("float32")
        name = f"TRANSFER_{market}_5.parquet"
        r.write_frame(name, out)
        names.append(name)
    names += ["REGISTRATION.json", "score_remaining.py"]
    r.seal("FORECAST_LOCK.json", names, forward_labels_joined=0, last_session="2021-12-20", reserve="2022-01-01")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["fit", market, frame] if market in r.MARKETS and int(frame) in r.FRAMES:
            fit_cell(market, int(frame))
        case ["lock"]:
            lock()
        case _:
            raise ValueError("Use fit MARKET FRAME or lock")
