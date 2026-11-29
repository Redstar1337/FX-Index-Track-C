"""Score frozen common-target calls and run strict one-position paid books."""

from build_combinations import KEY, MARKETS, ROOT, c, payoffs, save, seal, table, verify
from fit_combinations import ARMS, SCOPES, call_file
import numpy as np
import pandas as pd

EPS = 1e-12
BOOK_ARMS = ("best_single", "additive", "full", "minus_trend", "minus_approach", "nonlinear")
CONTRASTS = (
    ("additive", "best_single"), ("full", "best_single"), ("full", "additive"), ("full", "minus_trend"),
    ("full", "minus_approach"), ("full", "nonlinear"), ("nonlinear", "additive"),
)
BOOK_PAIRS = (*CONTRASTS, ("full", "cash"), ("additive", "cash"), ("best_single", "cash"))


def issued_side(f, arm):
    a = f[f"{arm}_long"].to_numpy()
    b = f[f"{arm}_short"].to_numpy()
    return np.select([(a > b) & (a > 0), (b > a) & (b > 0)], (1, -1), default=0).astype(np.int8)


def probability_matrix(f, arm):
    return f[[f"{arm}_p{k}" for k in range(3)]].to_numpy()


def brier_each(p):
    # Columns report loss under the three possible labels.
    return (p**2).sum(axis=1, keepdims=True) + 1 - 2 * p


def midpoint_scores(f, meta, avg_rows, contrasts, series):
    raw = f.label.to_numpy()
    known = np.isfinite(raw) & f.feature_supported.to_numpy()
    if not known.any():
        return
    years = {"period": np.ones(len(f), dtype=bool), **{str(k): f.year.eq(k).to_numpy() for k in sorted(f.year.unique())}}
    idx = np.flatnonzero(known)
    observed_label = raw[known].astype(int)
    date = f.date_id.to_numpy()
    dummy = np.eye(3)[observed_label]
    prob = {arm: probability_matrix(f, arm) for arm in ARMS}
    loss = {name: brier_each(p) for name, p in prob.items()}
    for arm, p in prob.items():
        y = p[idx, observed_label]
        proper = loss[arm][idx, observed_label]
        nll = -np.log(y.clip(EPS, 1))
        for year, pick in years.items():
            chosen = pick[known]
            if not chosen.any():
                continue
            s = pd.DataFrame(
                {"brier": proper[chosen], "nll": nll[chosen], "day": date[known][chosen],
                 **{f"pred{k}": p[known, k][chosen] for k in range(3)},
                 **{f"rate{k}": dummy[:, k][chosen] for k in range(3)},
                 "history_missing": (~f.archived_clock_seen.to_numpy()[known])[chosen]}
            ).groupby("day").mean()
            avg_rows.append({
                **meta, "arm": arm, "year": year, "scheduled": int(pick.sum()),
                "supported": int((f.feature_supported.to_numpy() & pick).sum()), "resolved": int(chosen.sum()),
                "dates": len(s), **s.mean().to_dict(),
            })
    for test, control in CONTRASTS:
        diff = loss[control] - loss[test]
        grade = np.full(len(f), np.nan)
        grade[known] = diff[idx, observed_label]
        matters = {"resolved": grade}
        if test == "full" and control in ("additive", "best_single", "nonlinear"):
            matters["lower_assignment"] = np.where(known, grade, diff.min(axis=1))
            matters["upper_assignment"] = np.where(known, grade, diff.max(axis=1))
        for bound, v in matters.items():
            y = pd.Series(v, index=date).groupby(level=0).mean().dropna()
            p, q = prob[test][idx, observed_label], prob[control][idx, observed_label]
            log_gain = pd.Series(np.log(p.clip(EPS, 1)) - np.log(q.clip(EPS, 1)), index=date[known]).groupby(level=0).mean().mean()
            contrasts.append({
                **meta, "test": test, "control": control, "assignment": bound, "graded_rows": int(known.sum()),
                "ungraded_issued": int((~known & f.feature_supported.to_numpy()).sum()), "log_loss_gain": log_gain,
            })
            series.append(y)


def overlay_fields(calls, labels):
    side = calls.merge(
        labels[[*KEY, "label", "long", "short", "stress_long", "stress_short", "entry_observed", "exit_observed"]],
        on=KEY, how="left", validate="many_to_one", indicator=True,
    )
    assert side._merge.eq("both").all()
    return side.drop(columns="_merge")


def make_book(t, end, present_entry, mark, values, stress, sides):
    busy = -1
    in_halt = False
    selected = []
    states = []
    blocked = 0
    halted = 0
    for i in np.flatnonzero(sides):
        if t[i] < busy:
            blocked += 1
            continue
        if in_halt:
            halted += 1
            continue
        busy = end[i] + 1
        if not present_entry[i]:
            state = "unresolved_entry"
        elif not mark[i]:
            state = "unresolved_mark"
            in_halt = True
        else:
            state = "priced"
        states.append(state)
        selected.append((i, state))
    known = [i for i, state in selected if state == "priced"]
    unresolved = {(int(t[i]), int(sides[i])) for i, s in selected if s != "priced"}
    net = {
        "attempts": len(selected), "priced": len(known), "missing": len(unresolved),
        "unpriced_entry": states.count("unresolved_entry"), "unpriced_exit": states.count("unresolved_mark"),
        "known_normal": float(np.sum(values[known])), "known_stress": float(np.sum(stress[known])),
        "blocked": blocked, "halted": halted,
    }
    return selected, net, unresolved


def projected_values(f, side):
    normal = np.select([side == 1, side == -1], [f.long, f.short])
    stress = np.select([side == 1, side == -1], [f.stress_long, f.stress_short])
    return normal, stress


def evaluate_books(f, meta, daily, records, comparisons, candidate_comparisons):
    for day, w in f.groupby("date_id", sort=True):
        f0 = w.sort_values("t", kind="stable")
        assert f0.t.is_unique
        t = f0.t.to_numpy(np.int64)
        u = f0.exit.to_numpy(np.int64)
        has_e, has_u = f0.entry_observed.to_numpy(), f0.exit_observed.to_numpy()
        market_days = {"date_id": int(day), "year": int(f0.year.iloc[0]), **meta}
        known, missing, candidates = {}, {}, {}
        for arm in (*BOOK_ARMS, "cash"):
            signs = issued_side(f0, arm) if arm != "cash" else np.zeros(len(f0), dtype=np.int8)
            normal, stress = projected_values(f0, signs)
            decisions, book, unresolved = make_book(t, u, has_e, has_u, normal, stress, signs)
            candidates[arm] = (signs, normal, stress)
            known[arm] = book
            missing[arm] = unresolved
            daily.append({
                **market_days, "arm": arm, "scheduled": len(t), "native_support": int(f0.feature_supported.sum()),
                "pass_or_unavailable": int((signs == 0).sum()), "positive_long_candidates": int((signs > 0).sum()),
                "positive_short_candidates": int((signs < 0).sum()), **book,
            })
            for k, state in decisions:
                records.append({
                    **market_days, "arm": arm, "t": int(t[k]), "fill": int(t[k] + 1), "exit": int(u[k]),
                    "side": int(signs[k]), "state": state, "normal_bps": normal[k],
                    "stress_bps": stress[k], "exact_entry": bool(has_e[k]), "exact_exit": bool(has_u[k]),
                })
        for test, control in BOOK_PAIRS:
            a, b = known[test], known[control]
            distinct = missing[test] ^ missing[control]
            normal = a["known_normal"] - b["known_normal"]
            stress = a["known_stress"] - b["known_stress"]
            comparisons.append({
                **market_days, "test": test, "control": control, "known_normal_diff": normal, "known_stress_diff": stress,
                "resolved_normal_diff": normal if not distinct else np.nan, "resolved_stress_diff": stress if not distinct else np.nan,
                "unresolved_different": len(distinct), "same_unresolved_claim": len(missing[test] & missing[control]),
            })
            x, nx, sx = candidates[test]
            y, ny, sy = candidates[control]
            same = x == y
            normal_pair = np.where(same, 0., nx - ny)
            stress_pair = np.where(same, 0., sx - sy)
            candidate_comparisons.append({
                **market_days, "test": test, "control": control, "scheduled": len(t), "changed": int((~same).sum()),
                "opposite_sides": int(((x * y) < 0).sum()), "changed_to_pass": int(((x == 0) & (y != 0)).sum()),
                "changed_from_pass": int(((x != 0) & (y == 0)).sum()), "unpriced_changed": int((~np.isfinite(normal_pair)).sum()),
                "known_normal_bps_per_decision": float(np.nansum(normal_pair) / len(t)),
                "known_stress_bps_per_decision": float(np.nansum(stress_pair) / len(t)),
                "resolved_normal_per_decision": float(normal_pair.mean()), "resolved_stress_per_decision": float(stress_pair.mean()),
            })


def close_overlap(f, local, shared_scores):
    a = f[f.frame.eq(5)]
    b = f[f.frame.eq(15)]
    merged = a.merge(b, on=KEY, suffixes=("_5", "_15"), validate="one_to_one")
    assert merged.label_5.equals(merged.label_15)
    known = merged.label_5.notna() & merged.feature_supported_5 & merged.feature_supported_15
    g = merged.loc[known]
    if not len(g):
        return set()
    for arm in ("additive", "full", "best_single"):
        for year, h in (("period", g), *g.groupby("year_5")):
            row = h.label_5.to_numpy(int)
            keys = np.arange(len(h))
            p5 = h[[f"{arm}_p{k}_5" for k in range(3)]].to_numpy()
            p15 = h[[f"{arm}_p{k}_15" for k in range(3)]].to_numpy()
            grid = pd.DataFrame({"day": h.date_id_5.to_numpy(), "gain": brier_each(p5)[keys, row] - brier_each(p15)[keys, row]})
            shared_scores.append({
                **local, "arm": arm, "year": year, "calendar_common": len(merged) if year == "period" else int(merged.year_5.eq(year).sum()),
                "both_supported_priced": len(h), "days": h.date_id_5.nunique(),
                "fifteen_minus_five_brier_gain": float(grid.groupby("day").gain.mean().mean()),
                "equal_probability_vectors": int(np.all(p5 == p15, axis=1).sum()),
            })
    return set(g.t)

def summarize_book_levels(daily):
    records = []
    keys = ["scope", "market", "frame", "stage", "arm"]
    for group, f in daily.groupby(keys, sort=True):
        for year, view in (("period", f), *f.groupby("year")):
            include = view.missing.eq(0)
            counts = ["scheduled", "native_support", "positive_long_candidates", "positive_short_candidates", "pass_or_unavailable",
                      "attempts", "priced", "missing", "unpriced_entry", "unpriced_exit", "blocked", "halted"]
            records.append({
                **dict(zip(keys, group, strict=True)), "year": year, "sessions": len(view),
                "quiet_sessions": int(view.attempts.eq(0).sum()), "complete_sessions": int(include.sum()),
                **view[counts].sum().to_dict(), "known_net_bp_per_session": view.known_normal.mean(),
                "known_stress_bp_per_session": view.known_stress.mean(),
                "complete_case_net_bp_per_session": view.known_normal[include].mean(),
            })
    return pd.DataFrame(records)


def economics_bands(ledger, clock, columns, outcome):
    result = []
    for phase in ("select", "forward"):
        ready = ledger.loc[ledger.stage.eq(phase)]
        rows, vectors = [], []
        for g, f in ready.groupby(["scope", "market", "frame", "test", "control"], sort=True):
            for mode, known_col, resolved_col in columns:
                r = f[resolved_col].dropna()
                index = f.loc[r.index, "date_id"].to_numpy()
                missing = int(f[outcome].sum())
                rows.append({
                    **dict(zip(("scope", "market", "frame", "test", "control"), g, strict=True)),
                    "stage": phase, "mode": mode, "kind": clock, "calendar_sessions": len(f),
                    "unresolved_different": missing, "known_subtotal_gain": f[known_col].mean(),
                    "unresolved_average_to_tie": (-f[known_col].sum() / missing) if missing and clock == "book" else np.nan,
                })
                vectors.append(pd.Series(r.to_numpy(), index=index))
        result.append(c.interval_table(rows, vectors, "forward" if phase == "forward" else "gate"))
    return pd.concat(result, ignore_index=True)


def run():
    verify("FIT_REGISTRATION.json")
    verify("FORECAST_LOCK.json")
    proper, stats, vectors, ledger, trades, book_pairs, potential, shared, coverage, transfer = [], [], [], [], [], [], [], [], [], []
    outputs = []
    for m in MARKETS:
        tape = c.source.Tape(m)
        assert tape.receipt == c.load(ROOT / f"SOURCE_{m}.json")["safe_tape"]
        first = pd.read_parquet(ROOT / call_file(m, "stocked"), use_threads=False)
        rows = first.loc[first.stage.eq("forward")]
        forward = payoffs(tape, rows, allow_forward=True)
        earlier = pd.read_parquet(ROOT / f"EARLIER_{m}.parquet", use_threads=False).query("stage in ('calibrate','select')")
        label = pd.concat((earlier, forward), ignore_index=True)
        fn = f"FORWARD_{m}.parquet"
        table(fn, forward)
        outputs.append(fn)
        ledger_stocked = overlay_fields(first, label)
        for scope in SCOPES:
            calls = ledger_stocked if scope == "stocked" else overlay_fields(
                pd.read_parquet(ROOT / call_file(m, scope), use_threads=False), label)
            if scope == "held":
                for (fr, st), sub in calls.groupby(["frame", "stage"]):
                    base = ledger_stocked.loc[ledger_stocked.frame.eq(fr) & ledger_stocked.stage.eq(st)]
                    q = sub.merge(base, on=KEY, suffixes=("_h", "_s"), validate="one_to_one")
                    assert q.label_h.equals(q.label_s)
                    q = q.loc[q.label_h.notna() & q.feature_supported_h]
                    u = np.arange(len(q))
                    y = q.label_h.to_numpy(int)
                    for arm in ("best_single", "additive", "full"):
                        a = q[[f"{arm}_p{k}_h" for k in range(3)]].to_numpy()
                        b = q[[f"{arm}_p{k}_s" for k in range(3)]].to_numpy()
                        x = pd.Series(brier_each(b)[u, y] - brier_each(a)[u, y], index=q.date_id_h).groupby(level=0).mean()
                        transfer.append({"market": m, "frame": fr, "stage": st, "arm": arm, "graded": len(q), "days": len(x),
                                         "held_vs_stocked_brier_gain": x.mean()})
            for st, population in calls.groupby("stage"):
                actual = {"scope": scope, "market": m, "stage": st}
                same = close_overlap(population, actual, shared) if population.frame.nunique() == 2 else set()
                for fr, f in population.groupby("frame"):
                    core = {**actual, "frame": fr}
                    for year, g in (("period", f), *f.groupby("year")):
                        coverage.append({
                            **core, "year": year, "scheduled": len(g), "dates": g.date_id.nunique(),
                            "resolved_midpoint": int(g.label.notna().sum()),
                            "complete_native": int(g.feature_supported.sum()), "unpriced_open": int((~g.entry_observed).sum()),
                            "unpriced_close": int((~g.exit_observed).sum()), "usable_features_and_target": int((g.feature_supported & g.label.notna()).sum()),
                            "trend_and_remaining": int((g.trend.notna() & g.remaining_range.notna()).sum()),
                            "approach_and_volatility": int((g.approach.notna() & g.volatility_scale.notna()).sum()),
                        })
                    midpoint_scores(f, {**core, "population": "all"}, proper, stats, vectors)
                    if same:
                        midpoint_scores(f.loc[f.t.isin(same)], {**core, "population": "common_5_15"}, proper, stats, vectors)
                    evaluate_books(f, core, ledger, trades, book_pairs, potential)
        print("scored", m, len(forward), flush=True)
    comparisons = []
    for st in ("select", "forward"):
        plan, group = zip(*[(r, y) for r, y in zip(stats, vectors, strict=True) if r["stage"] == st], strict=True)
        comparisons.append(c.interval_table(plan, group, "forward" if st == "forward" else "gate"))
    daily = pd.DataFrame(ledger)
    econ = pd.DataFrame(book_pairs)
    potential_df = pd.DataFrame(potential)
    econ_bands = economics_bands(
        econ, "book", (("normal", "known_normal_diff", "resolved_normal_diff"), ("stress", "known_stress_diff", "resolved_stress_diff")),
        "unresolved_different",
    )
    potential_bands = economics_bands(
        potential_df, "same_candidate_entry",
        (("normal", "known_normal_bps_per_decision", "resolved_normal_per_decision"),
         ("stress", "known_stress_bps_per_decision", "resolved_stress_per_decision")), "unpriced_changed",
    )
    for name, frame in {
        "FORECAST_SCORES.csv": pd.DataFrame(proper), "PAIRED_BRIER.csv": pd.concat(comparisons, ignore_index=True),
        "BOOK_DAYS.parquet": daily, "BOOK_LEVELS.csv": summarize_book_levels(daily),
        "BOOK_TRADES.parquet": pd.DataFrame(trades), "BOOK_CONTRAST_DAYS.parquet": econ,
        "CANDIDATE_CONTRAST_DAYS.parquet": potential_df,
        "PAIRED_ECONOMICS.csv": econ_bands, "PAIRED_CANDIDATES.csv": potential_bands, "COMMON_TIMESTAMP.csv": pd.DataFrame(shared),
        "TRANSFER.csv": pd.DataFrame(transfer), "COVERAGE.csv": pd.DataFrame(coverage),
    }.items():
        table(name, frame)
        outputs.append(name)
    seal("SCORE_LOCK.json", ("FORECAST_LOCK.json", *outputs), paired_resolution="exact unresolved market/t/side identities", reserve_rows=0)


if __name__ == "__main__":
    run()
