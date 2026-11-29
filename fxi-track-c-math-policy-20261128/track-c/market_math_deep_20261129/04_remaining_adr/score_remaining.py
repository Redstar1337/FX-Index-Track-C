"""Grade the frozen forecasts, ambiguities, calibration and shared-week uncertainty."""
import remaining_adr as r
import numpy as np
import pandas as pd

from fit_remaining import ARMS, HEADS, TERMINAL, key, targets
from path_bounds import PROBES

COMPARISONS = [
    ("ordinary", "empirical"), ("adr10", "ordinary"), ("adr14", "ordinary"),
    ("adr20", "ordinary"), ("slot", "ordinary"), ("state", "ordinary"),
    ("adr14", "adr10"), ("adr14", "adr20"), ("adr14", "slot"),
]
TRANSFER = [("donor_ordinary", "ordinary"), ("donor_adr14", "adr14"),
            ("donor_adr14", "donor_ordinary")]


def joined(market, frame):
    suffix = f"{market}_{frame}"
    forecasts = r.read_table(r.ROOT / f"ISSUED_{suffix}.parquet")
    labels = r.read_table(r.ROOT / f"OUTCOMES_forward_{suffix}.parquet")
    f = forecasts.merge(labels, on=r.KEY, how="outer", indicator=True, validate="one_to_one")
    assert f["_merge"].eq("both").all() and np.array_equal(f.issued, f.status.gt(0))
    assert f.year.between(2018, 2021).all() and f.mature_minute.max() < r.project.HIGH
    if frame == 5:
        extra = r.read_table(r.ROOT / f"TRANSFER_{suffix}.parquet")
        assert len(extra) == f.common.sum()
        f = f.merge(extra, on=r.KEY, how="left", validate="one_to_one")
    return f.drop(columns="_merge")


def daily(values, dates):
    return pd.Series(values, copy=False).groupby(dates, sort=True).mean()


def session_mean(values, dates):
    return float(daily(values, dates).mean())


def selection(f):
    groups = {
        "matched": f.common,
        "all_issued": f.issued,
        "matched_fills": f.common & f.status.eq(3),
        "early": f.common & f.time_frac.lt(1/3),
        "middle": f.common & f.time_frac.ge(1/3) & f.time_frac.lt(2/3),
        "late": f.common & f.time_frac.ge(2/3),
        "quiet": f.common & f.quiet.eq(1),
        "active": f.common & f.quiet.eq(0),
        "no_prior_vol": f.common & f.quiet.eq(-1),
    }
    return [(cohort, 0, f.loc[mask]) for cohort, mask in groups.items()] + [
        ("matched", int(y), gg) for y, gg in f[f.common].groupby("year")
    ]


def probabilities(f, head, arm):
    p = f[[key(head, arm, k) for k in range(3)]].to_numpy("float64")
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert (np.diff(p, axis=1) <= 1e-7).all()
    return p


def binary_score(p, ylo, yhi, dates):
    observed = ylo == yhi
    loss0, loss1 = p**2, (p-1)**2
    resolved_loss = np.where(ylo, loss1, loss0)
    known = np.where(observed, resolved_loss, np.nan)
    low = np.where(observed, resolved_loss, np.minimum(loss0, loss1))
    high = np.where(observed, resolved_loss, np.maximum(loss0, loss1))
    return {
        "rows": len(p), "resolved": int(observed.sum()), "resolved_positive": int(ylo[observed].sum()),
        "days": len(np.unique(dates)), "loss": session_mean(known, dates),
        "loss_lo": session_mean(low, dates), "loss_hi": session_mean(high, dates),
        "mean_p": session_mean(p, dates), "rate_lo": session_mean(ylo, dates), "rate_hi": session_mean(yhi, dates),
    }


def calibration_rows(p, lo, hi, base):
    valid = lo == hi
    index = np.floor(p*10).astype(int).clip(0, 9)
    count = np.bincount(index, minlength=10)
    forecast = np.bincount(index, weights=p, minlength=10)
    known = np.bincount(index, weights=valid, minlength=10)
    minimum = np.bincount(index, weights=lo, minlength=10)
    maximum = np.bincount(index, weights=hi, minlength=10)
    for k in range(10):
        yield {
            **base, "bin_lower": k/10, "bin_upper": (k+1)/10, "rows": int(count[k]), "resolved": int(known[k]),
            "mean_p": forecast[k]/count[k] if count[k] else np.nan,
            "rate_lo": minimum[k]/count[k] if count[k] else np.nan,
            "rate_hi": maximum[k]/count[k] if count[k] else np.nan,
        }


def possible_losses(p, k):
    if k == -1:
        ordered = np.arange(4)[:, None] > np.arange(3)
        return ((p[:, None, :] - ordered[None])**2).mean(axis=2)
    q = p[:, k]
    return np.column_stack([q*q, (1-q)**2])


def contrast(p, q, lo, hi, k, dates):
    if k != -1:
        lo, hi = (lo > k).astype(int), (hi > k).astype(int)
    gain = possible_losses(q, k) - possible_losses(p, k)
    admitted = (np.arange(gain.shape[1]) >= lo[:, None]) & (np.arange(gain.shape[1]) <= hi[:, None])
    exact = np.where(lo == hi, gain[np.arange(len(gain)), lo], np.nan)
    lower = np.where(admitted, gain, np.inf).min(axis=1)
    upper = np.where(admitted, gain, -np.inf).max(axis=1)
    return daily(exact, dates).dropna(), daily(lower, dates), daily(upper, dates), int((lo == hi).sum())


def all_contrasts(matched, market, frame, contrast_rows, primary):
    labels = matched.date_id.to_numpy()
    for head in HEADS:
        lo, hi = targets(matched, head)
        local = [pair for pair in COMPARISONS if set(pair) <= set(ARMS[head])]
        transfer = TRANSFER if frame == 5 and head in HEADS[:3] else []
        cache = {arm: probabilities(matched, head, arm) for arm in {a for pair in local+transfer for a in pair}}
        for challenger, benchmark in local+transfer:
            for k in (-1, 0, 1, 2):
                variant = "ordinal" if k == -1 else str(PROBES[head][k])
                exact, lower, upper, known = contrast(cache[challenger], cache[benchmark], lo, hi, k, labels)
                is_primary = (challenger, benchmark) in local and (
                    (head == "clean" and k == -1) or (head == "cross" and k == 1)
                )
                row = dict(market=market, frame=frame, head=head, probe=variant,
                           challenger=challenger, benchmark=benchmark)
                contrast_rows.append({
                    **row, "primary_family": is_primary, "rows": len(labels), "resolved": known,
                    "complete_days": len(exact), "all_days": len(lower),
                    "gain": exact.mean(), "worst_gain": lower.mean(), "best_gain": upper.mean(),
                    **{f"gain_{y}": exact[pd.to_datetime(exact.index, unit="D").year == y].mean()
                       for y in range(2018, 2022)},
                })
                if is_primary:
                    primary.append((row, exact, lower, upper))


def summary_rows(f, market, frame, support, timing, terminal):
    slices = [("market", 0, f), *[("market", int(y), g) for y, g in f.groupby("year")]]
    for cohort, year, g in slices:
        observed = g[g.issued]
        matched = g[g.common]
        support.append({
            "market": market, "frame": frame, "year": year, "scheduled_rows": len(g),
            "scheduled_days": g.date_id.nunique(), "invalid_bar_rows": int((~g.seen).sum()),
            "missing_adr14_on_seen": int((g.seen & ~g.adr.gt(0)).sum()), "issued": len(observed),
            "issued_days": observed.date_id.nunique(), "matched": len(matched), "matched_days": matched.date_id.nunique(),
            "cancel_latency": int(g.cancel_reason.eq(1).sum()), "cancel_open": int(g.cancel_reason.eq(2).sum()),
            "unknown_latency_or_open": int(g.status.eq(2).sum()), "fills": int(g.status.eq(3).sum()),
            "fills_missing_path": int(g.end_reason.eq(4).sum()),
            "fills_with_possible_not_certain_failure": int((g.first_possible_fail.notna() & g.first_certain_fail.isna()).sum()),
            "matched_project_join": int(matched.project_clock.sum()),
            **{f"matched_finite_{k}": int(matched[f"has_{k}"].sum()) for k in r.PROJ},
        })
    for cohort, year, g in selection(f):
        population = dict(market=market, frame=frame, cohort=cohort, year=year)
        filled = g[g.status.eq(3)]
        for field in ("horizon", "first_possible_fail", "first_certain_fail", "last_observed_age",
                      "cross25_age", "close25_age", "clean25_age"):
            x = filled[field].dropna()
            timing.append({
                **population, "measure": field, "fills": len(filled), "observed": len(x),
                "p10_min": x.quantile(.1), "median_min": x.median(), "p90_min": x.quantile(.9),
            })
        known = filled[filled.deadline_dist.notna()]
        if len(known) == 0:
            continue
        d = known.date_id.to_numpy()
        y = known.deadline_dist.to_numpy()
        for arm in TERMINAL:
            p = known[f"terminal_{arm}"].to_numpy()
            mae = session_mean(np.abs(y-p), d)
            terminal.append({
                **population, "arm": arm, "fills": len(filled), "graded": len(known), "days": len(np.unique(d)),
                "mae_adr14": mae, "pinball_50": mae/2, "mean_observed": session_mean(y, d), "mean_call": session_mean(p, d),
            })


def run():
    r.verify("REGISTRATION.json")
    lock = r.verify("FORECAST_LOCK.json")
    assert lock["forward_labels_joined"] == 0
    scores, cal, contrast_rows, primary, support, timing, terminal = [], [], [], [], [], [], []
    receipts = []
    for market in r.MARKETS:
        receipt = f"OUTCOMES_forward_{market}.json"
        r.verify(receipt)
        receipts.append(receipt)
        for frame in r.FRAMES:
            f = joined(market, frame)
            summary_rows(f, market, frame, support, timing, terminal)
            for cohort, year, g in selection(f):
                if g.empty:
                    continue
                dates = g.date_id.to_numpy()
                for head in HEADS:
                    lo, hi = targets(g, head)
                    arms = ARMS[head]
                    if frame == 5 and head in HEADS[:3] and cohort != "all_issued":
                        arms += ("donor_ordinary", "donor_adr14")
                    for arm in arms:
                        p = probabilities(g, head, arm)
                        for k, probe in enumerate(PROBES[head]):
                            ylo, yhi = lo > k, hi > k
                            row = dict(market=market, frame=frame, head=head, arm=arm, probe=probe)
                            scores.append({
                                **row, "cohort": cohort, "year": year,
                                **binary_score(p[:, k], ylo, yhi, dates),
                            })
                            if cohort == "matched" and year == 0:
                                cal.extend(calibration_rows(p[:, k], ylo, yhi, row))
            all_contrasts(f[f.common], market, frame, contrast_rows, primary)
            print("scored", market, frame, len(f), "matched", int(f.common.sum()), flush=True)

    rows, exact, lower, upper = zip(*primary, strict=True)
    names = ("resolved", "worst", "best")
    bands = [r.prior.interval_table(rows, list(series), "forward", seed=291104 + i).add_prefix(f"{name}_")
             for i, (name, series) in enumerate(zip(names, (exact, lower, upper), strict=True))]
    primary_out = pd.concat((pd.DataFrame(rows), *[f.drop(columns=[f"{n}_{k}" for k in rows[0]]) 
                                                  for f, n in zip(bands, names, strict=True)]), axis=1)
    primary_out["retained"] = (primary_out.resolved_low > 0) & (primary_out.worst_low > 0) & (
        primary_out.resolved_positive_years >= 3)
    files = {
        "PRIMARY_INTERVALS.csv": primary_out, "SCORECARD.csv": pd.DataFrame(scores),
        "CALIBRATION.csv": pd.DataFrame(cal), "CONTRASTS.csv": pd.DataFrame(contrast_rows),
        "SUPPORT.csv": pd.DataFrame(support), "TIMING.csv": pd.DataFrame(timing), "TERMINAL.csv": pd.DataFrame(terminal),
    }
    for name, frame in files.items():
        r.write_frame(name, frame)
    r.seal("SCORES.json", [*receipts, "FORECAST_LOCK.json", *files],
           primary_contrasts=len(primary), development_reused=True)


if __name__ == "__main__":
    run()
