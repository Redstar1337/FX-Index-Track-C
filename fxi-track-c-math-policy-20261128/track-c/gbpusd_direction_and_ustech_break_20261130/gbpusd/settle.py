"""Mark the sealed GBPUSD calls and reconstruct the one-position books."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freeze_calls import (
    ARCHIVE, ARCHIVE_SIZE, FEE, MIN_MS, MODELS, PUBLISHED_ARCHIVE_SHA256, RESERVE, ROOT,
    SEED, START_2018, STOP, STRESS, put_json, seal, sha, table, verify,
)


CONTROLS = ("cash", "price", "seasonal")
STATUSES = ("outside_session", "forecast_missing", "neutral_pass", "confidence_pass",
            "capacity_blocked", "entry_unknown", "exit_unknown", "priced")
ATTEMPTED = ("entry_unknown", "exit_unknown", "priced")
UNKNOWN = ("entry_unknown", "exit_unknown")
SCENARIOS = ("normal", "stress")
QUOTE_FIELDS = {"minute_ms": "<i8", "open_ms": "<i8", "same_ms_price_conflict": "?",
                **{f"{side}_{leg}": "<f8" for side in ("bid", "ask") for leg in ("open", "high", "low", "close")}}
UNIT = 100_000


def timestamp(ms):
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat()


class ScopedTape:
    """Decode only date-contained row groups; verify each selected field group twice."""

    def __init__(self):
        first, keep, omitted, group_count = self.decoded(collect=True)
        check, second_keep, second_omitted, second_group_count = self.decoded(collect=False)
        assert not check and (keep, omitted, group_count) == (second_keep, second_omitted, second_group_count)
        self.x = {col: np.concatenate(parts) for col, parts in first.items()}
        stamp = self.x["minute_ms"]
        assert len(stamp) and np.all(np.diff(stamp) > 0) and not (stamp % MIN_MS).any()
        self.index = pd.Index(stamp)
        self.omitted = omitted
        x = self.x
        valid = (x["bid_open"] <= x["ask_open"]) & (x["bid_close"] <= x["ask_close"])
        for side in ("bid", "ask"):
            o, h, lo, c = (x[f"{side}_{leg}"] for leg in ("open", "high", "low", "close"))
            valid &= (lo > 0) & (lo <= np.minimum(c, o)) & (h >= np.maximum(c, o)) & np.isfinite(h)
        valid &= ~x["same_ms_price_conflict"] & (x["open_ms"] >= stamp) & (x["open_ms"] < stamp + MIN_MS)
        self.valid = valid
        self.receipt = {
            "archive": str(ARCHIVE), "publisher_archive_sha256": PUBLISHED_ARCHIVE_SHA256,
            "whole_archive_hash_read": False, "archive_size": ARCHIVE_SIZE, "total_row_groups": group_count,
            "selected_fields_and_canonical_dtypes": QUOTE_FIELDS, "selected_row_groups": keep,
            "overlapping_row_groups_omitted_for_2022_containment": omitted,
            "maximum_quote_minute_decoded": timestamp(stamp[-1]), "minimum_quote_minute_decoded": timestamp(stamp[0]),
            "rows_decoded_per_pass": len(stamp), "restricted_decode_passes": 2, "reserve_rows_decoded": 0,
        }

    @staticmethod
    def decoded(collect):
        assert ARCHIVE.stat().st_size == ARCHIVE_SIZE
        file = pq.ParquetFile(ARCHIVE, pre_buffer=False)
        k = file.schema.names.index("minute_ms")
        columns = list(QUOTE_FIELDS)
        assert set(columns) <= set(file.schema.names)
        kept = []
        omitted = []
        result = {col: [] for col in columns} if collect else {}
        for group in range(file.num_row_groups):
            meta = file.metadata.row_group(group)
            stats = meta.column(k).statistics
            assert stats.has_min_max and stats.min <= stats.max and stats.null_count == 0
            if stats.max < START_2018 * MIN_MS or stats.min >= STOP * MIN_MS:
                continue
            record = {"id": group, "min_ms": stats.min, "max_ms": stats.max, "rows": meta.num_rows}
            if stats.max >= RESERVE * MIN_MS:
                omitted.append(record)
                continue
            assert stats.max < STOP * MIN_MS
            block = file.read_row_group(group, columns=columns, use_threads=False)
            assert meta.num_rows == block.num_rows and not any(x.null_count for x in block.columns)
            digest = sha256()
            for name, dtype in QUOTE_FIELDS.items():
                values = np.asarray(block[name].combine_chunks().to_numpy(zero_copy_only=False), dtype=dtype)
                if name == "minute_ms":
                    assert values[0] == stats.min and values[-1] == stats.max and np.all(np.diff(values) > 0)
                digest.update(name.encode("ascii") + b"\0")
                digest.update(values.tobytes(order="C"))
                if collect:
                    result[name].append(values)
            kept.append({**record, "sha256_fields": digest.hexdigest()})
        return result, kept, omitted, file.num_row_groups

    def opens(self, times):
        ms = np.asarray(times, dtype=np.int64) * MIN_MS
        assert ((ms >= START_2018 * MIN_MS) & (ms < STOP * MIN_MS)).all()
        i = self.index.get_indexer(ms)
        found = i >= 0
        j = i.clip(0)
        valid = found & self.valid[j]
        status = np.select([valid, found], ["priced_open", "invalid_minute"], default="missing_minute").astype("U20")
        for group in self.omitted:
            may_be_in_group = (ms >= group["min_ms"]) & (ms <= group["max_ms"]) & ~found
            status[may_be_in_group] = "mixed_group_sealed"
        values = [np.where(valid, self.x[key][j], np.nan) for key in ("bid_open", "ask_open")]
        for price in values:
            np.testing.assert_allclose(price[valid] * UNIT, np.rint(price[valid] * UNIT), rtol=0, atol=2e-7)
        event = pd.array(np.where(valid, self.x["open_ms"][j], np.nan), dtype="Int64")
        return {"bid": values[0], "ask": values[1], "event_ms": event, "status": status}

    def excursions(self, marks):
        start = marks.entry_minute.to_numpy(np.int64) * MIN_MS
        offsets = np.arange(30, dtype=np.int64)
        target = start[:, None] + offsets * MIN_MS
        pos = self.index.get_indexer(target.ravel()).reshape(target.shape)
        idx = pos.clip(0)
        witnessed = np.count_nonzero((pos >= 0) & self.valid[idx], axis=1)
        known = marks.endpoint_pair_known.to_numpy() & (witnessed == len(offsets))
        low, high = self.x["bid_low"][idx].min(axis=1), self.x["ask_high"][idx].max(axis=1)
        worst_long = np.minimum(low, marks.exit_bid) - marks.entry_ask
        worst_short = marks.entry_bid - np.maximum(high, marks.exit_ask)
        marks["held_minutes_witnessed"] = witnessed
        marks["mae_long_bps"] = np.where(known, 1e4 * worst_long / marks.entry_ask, np.nan)
        marks["mae_short_bps"] = np.where(known, 1e4 * worst_short / marks.entry_bid, np.nan)


def mark_clocks(calls, tape):
    selected = calls[[f"gate__{arm}" for arm in MODELS]].any(axis=1)
    marks = calls.loc[selected, ["t", "date_id", "entry_minute", "exit_minute", "close_minute"]].copy()
    assert (marks.exit_minute < marks.close_minute).all() and (marks.exit_minute - marks.entry_minute == 30).all()
    for role in ("entry", "exit"):
        for key, value in tape.opens(marks[f"{role}_minute"]).items():
            marks[f"{role}_{key}"] = value
    known = marks.entry_status.eq("priced_open") & marks.exit_status.eq("priced_open")
    marks["endpoint_pair_known"] = known
    midpoint_move = (marks.exit_bid + marks.exit_ask - marks.entry_bid - marks.entry_ask) / 2
    for side, side_name, buy_leg, sell_leg in ((1, "long", "ask", "bid"), (-1, "short", "bid", "ask")):
        entry = marks[f"entry_{buy_leg}"].where(known)
        exit_price = marks[f"exit_{sell_leg}"].where(known)
        marks[f"mid_gross_{side_name}"] = 1e4 * side * midpoint_move / entry
        for scenario, pad in (("normal", 0.0), ("stress", STRESS)):
            filled = entry + side * pad
            liquidated = exit_price - side * pad
            gross = 1e4 * side * (liquidated - filled) / filled
            fee = 1e4 * FEE * (filled + liquidated) / filled
            marks[f"cross_gross_{scenario}_{side_name}"] = gross
            marks[f"fee_{scenario}_{side_name}"] = fee
            marks[f"net_{scenario}_{side_name}"] = gross - fee
        marks[f"spread_cost_{side_name}"] = marks[f"mid_gross_{side_name}"] - marks[f"cross_gross_normal_{side_name}"]
        marks[f"stress_cost_{side_name}"] = marks[f"net_normal_{side_name}"] - marks[f"net_stress_{side_name}"]
    tape.excursions(marks)
    return marks.reset_index(drop=True)


def sided(marks, side, field, neutral=None):
    return np.select([side > 0, side < 0], [marks[f"{field}_long"], marks[f"{field}_short"]],
                     default=np.nan if neutral is None else neutral)


def make_books(calls, marks):
    keys = ["t", "date_id", "entry_minute", "exit_minute"]
    ledger = calls[keys].copy()
    clock = calls.t.to_numpy()
    day = calls.date_id.to_numpy()
    end = calls.close_minute.to_numpy()
    mark = marks.set_index("t").reindex(calls.t)
    entry_known = mark.entry_status.eq("priced_open").to_numpy()
    exit_known = mark.exit_status.eq("priced_open").to_numpy()
    attempted = []
    for arm in MODELS:
        direction = calls[f"direction__{arm}"].to_numpy()
        selected = calls[f"gate__{arm}"].to_numpy()
        states = np.select([~calls.exit_in_session, ~calls.common_forecast, direction == 0], STATUSES[:3],
                           default=STATUSES[3]).astype("U20")
        reserved_until = np.full(len(calls), -1, dtype=np.int64)
        prior = -1
        release = -1
        for i in np.flatnonzero(selected):
            if day[i] != prior:
                prior = day[i]
                release = -1
            if clock[i] <= release:
                states[i] = "capacity_blocked"
            elif not entry_known[i]:
                states[i] = "entry_unknown"
                release = clock[i] + 31
            elif not exit_known[i]:
                states[i] = "exit_unknown"
                release = end[i]
            else:
                states[i] = "priced"
                release = clock[i] + 31
            reserved_until[i] = release
        assert np.array_equal(selected, np.isin(states, ["capacity_blocked", *ATTEMPTED]))
        ledger[f"state__{arm}"] = states
        ledger[f"reserved_until__{arm}"] = reserved_until
        fill = ledger.loc[np.isin(states, ATTEMPTED), keys].copy()
        i = fill.index.to_numpy()
        fill["arm"] = arm
        fill["side"] = direction[i]
        fill["state"] = states[i]
        for field in ("mid_gross", "cross_gross_normal", "cross_gross_stress", "fee_normal", "fee_stress",
                      "net_normal", "net_stress", "spread_cost", "stress_cost", "mae"):
            if field == "mae":
                fill["mae_bps"] = np.where(direction[i] > 0, mark.iloc[i].mae_long_bps, mark.iloc[i].mae_short_bps)
            else:
                fill[f"{field}_bps"] = sided(mark.iloc[i], direction[i], field)
        assert fill.net_stress_bps.notna().eq(fill.state.eq("priced")).all()
        attempted.append(fill)
    return ledger, pd.concat(attempted, ignore_index=True).sort_values(["t", "arm"]).reset_index(drop=True)


def day_books(calendar, ledger, fills):
    keys = ["date_id", "session", "year"]
    days = calendar.loc[calendar.development_denominator, keys]
    date = pd.Index(days.date_id, name="date_id")
    tables = []
    for arm in ("cash", *MODELS):
        daily = days.copy().set_index("date_id")
        daily["arm"] = arm
        if arm == "cash":
            for state in STATUSES:
                daily[state] = 0
        else:
            count = pd.crosstab(ledger.date_id, ledger[f"state__{arm}"])
            daily = daily.join(count.reindex(index=date, columns=STATUSES, fill_value=0))
        own = fills.loc[fills.arm.eq(arm)].copy()
        for col in ("net_normal_bps", "net_stress_bps", "mid_gross_bps", "spread_cost_bps", "fee_normal_bps", "stress_cost_bps"):
            daily[f"known_{col}"] = own.groupby("date_id")[col].sum().reindex(date, fill_value=0.0)
        daily["zero_trade"] = daily[[*ATTEMPTED]].sum(axis=1).eq(0)
        daily["unresolved"] = daily[list(UNKNOWN)].sum(axis=1)
        tables.append(daily.reset_index())
    return pd.concat(tables, ignore_index=True)


def same_clock(calls, ledger, marks):
    focal = calls.loc[calls.gate__hold_clock].merge(ledger, on=["t", "date_id", "entry_minute", "exit_minute"],
                                                 validate="one_to_one")
    mark = marks.set_index("t").loc[focal.t]
    result = focal[["t", "date_id", "year", "state__hold_clock", "direction__hold_clock"]].copy()
    target = focal.direction__hold_clock.to_numpy()
    result["candidate_endpoint_pair_known"] = mark.endpoint_pair_known.to_numpy()
    for scenario in SCENARIOS:
        result[f"net_{scenario}__hold_clock"] = sided(mark, target, f"net_{scenario}")
    for arm in CONTROLS[1:]:
        other = focal[f"direction__{arm}"].to_numpy()
        result[f"direction__{arm}"] = other
        result[f"gate__{arm}"] = focal[f"gate__{arm}"]
        result[f"state__{arm}"] = focal[f"state__{arm}"]
        result[f"same_side__{arm}"] = target == other
        result[f"common_priced_book__{arm}"] = focal.state__hold_clock.eq("priced") & focal[f"state__{arm}"].eq("priced")
        for scenario in SCENARIOS:
            control = sided(mark, other, f"net_{scenario}", neutral=0.0)
            result[f"net_{scenario}__{arm}"] = control
            result[f"difference_{scenario}__{arm}"] = np.where(target == other, 0.0,
                                                                result[f"net_{scenario}__hold_clock"] - control)
    return result


def contrasts(days, fills):
    key = ["date_id", "t", "side", "entry_minute", "exit_minute"]
    unknown = fills.loc[fills.state.isin(UNKNOWN)]
    candidate = days.loc[days.arm.eq("hold_clock")].set_index("date_id")
    out = []
    unknown_rows = []
    for control in CONTROLS:
        other = days.loc[days.arm.eq(control)].set_index("date_id")
        assert candidate.index.equals(other.index)
        frame = candidate[["session", "year"]].copy()
        frame["control"] = control
        for scenario in SCENARIOS:
            col = f"known_net_{scenario}_bps"
            frame[f"known_{scenario}_difference_bps"] = candidate[col] - other[col]
        miss = unknown.loc[unknown.arm.isin(["hold_clock", control]), [*key, "arm", "state"]].copy()
        assert not miss.duplicated([*key, "arm"]).any()
        miss["coefficient"] = np.where(miss.arm.eq("hold_clock"), 1, -1)
        miss["cancels_with_identical_terms"] = miss.duplicated(key, keep=False)
        miss["control"] = control
        unknown_rows.append(miss)
        n = miss.loc[~miss.cancels_with_identical_terms]
        for sign, name in ((1, "candidate"), (-1, "control")):
            frame[f"unmatched_{name}"] = n.loc[n.coefficient.eq(sign)].groupby("date_id").size().reindex(frame.index, fill_value=0)
        frame["cancelled_identical_keys"] = (miss.loc[miss.cancels_with_identical_terms].groupby("date_id").size()
                                             .reindex(frame.index, fill_value=0) // 2)
        frame["pair_complete"] = (frame.unmatched_candidate + frame.unmatched_control).eq(0)
        out.append(frame.reset_index())
    return pd.concat(out, ignore_index=True), pd.concat(unknown_rows, ignore_index=True)


def interval_family(paired):
    start = np.datetime64("2018-01-01", "D").astype(int)
    final = np.datetime64("2021-12-31", "D").astype(int)
    blocks = (final - start) // 28 + 1
    influences = []
    summaries = []
    for name in CONTROLS:
        all_days = paired.loc[paired.control.eq(name)]
        good = all_days.loc[all_days.pair_complete]
        cluster = (good.date_id.to_numpy(int) - start) // 28
        value = good.known_stress_difference_bps.to_numpy(float)
        assert ((cluster >= 0) & (cluster < blocks)).all()
        count = np.bincount(cluster, minlength=blocks)
        total = np.bincount(cluster, weights=value, minlength=blocks)
        active = int((count > 0).sum())
        assert active >= 2, f"Only {active} occupied blocks for {name}"
        mean = float(value.mean())
        influence = (total - mean * count) / len(value) * np.sqrt(active / (active - 1))
        influences.append(influence)
        unmatched = int((all_days.unmatched_candidate + all_days.unmatched_control).sum())
        full_stress = float(all_days.known_stress_difference_bps.sum())
        summaries.append({
            "control": name, "scheduled_sessions": len(all_days), "paired_complete_sessions": len(good),
            "unknown_sessions": len(all_days) - len(good), "occupied_blocks": active,
            "stress_paired_mean_bps": mean, "normal_paired_mean_bps": float(good.known_normal_difference_bps.mean()),
            "stress_known_bps_per_scheduled_session": full_stress / len(all_days),
            "normal_known_bps_per_scheduled_session": float(all_days.known_normal_difference_bps.mean()),
            "unmatched_candidate": int(all_days.unmatched_candidate.sum()), "unmatched_control": int(all_days.unmatched_control.sum()),
            "cancelled_identical_keys": int(all_days.cancelled_identical_keys.sum()),
            "tipping_bps_per_unmatched": abs(full_stress) / unmatched if unmatched else None,
            "tipping_direction": ("adverse" if full_stress > 0 else "favorable") if unmatched else None,
            "missing_bounds_identified": unmatched == 0,
        })
    inf = np.stack(influences)
    se = np.linalg.norm(inf, axis=1)
    z = np.divide(inf, se[:, None], out=np.zeros_like(inf), where=se[:, None] > 1e-15)
    rng = np.random.default_rng(SEED)
    maxima = np.concatenate([np.abs(rng.choice([-1.0, 1.0], size=(512, blocks)) @ z.T).max(axis=1) for _ in range(16)])
    critical = float(np.quantile(maxima, .95, method="higher"))
    for row, scale in zip(summaries, se, strict=True):
        row["standard_error"] = float(scale)
        row["lower_95"] = row["stress_paired_mean_bps"] - critical * scale
        row["upper_95"] = row["stress_paired_mean_bps"] + critical * scale
    return pd.DataFrame(summaries), {"method": "28 calendar-day Rademacher max-absolute studentized family",
                                     "repetitions": len(maxima), "seed": SEED, "anchor": "2018-01-01",
                                     "padded_through": "2021-12-31", "block_columns": int(blocks),
                                     "critical_value": critical}


def metric_mean(series):
    return float(series.mean()) if series.notna().any() else None


def max_drawdown(daily):
    cumulative = np.r_[0.0, daily.to_numpy().cumsum()]
    return float((np.maximum.accumulate(cumulative) - cumulative).max())


def summaries(days, fills, matched):
    years = [int(y) for y in sorted(days.year.unique())]
    books = []
    diagnostics = []
    for year in [None, *years]:
        local = days if year is None else days.loc[days.year.eq(year)]
        matched_local = matched if year is None else matched.loc[matched.year.eq(year)]
        for arm in ("cash", *MODELS):
            dates = local.loc[local.arm.eq(arm)].sort_values("date_id")
            chosen = fills.loc[fills.arm.eq(arm) & fills.date_id.isin(dates.date_id)]
            counts = Counter(chosen.state)
            priced = chosen.loc[chosen.state.eq("priced")]
            base = {"year": "all" if year is None else year, "arm": arm, "sessions": len(dates),
                    "zero_trade_sessions": int(dates.zero_trade.sum()), "long_priced": int(priced.side.eq(1).sum()),
                    "short_priced": int(priced.side.eq(-1).sum()), "mae_supported": int(priced.mae_bps.notna().sum()),
                    "mean_worst_excursion_bps": metric_mean(priced.mae_bps),
                    "worst_excursion_bps": float(priced.mae_bps.min()) if priced.mae_bps.notna().any() else None,
                    "known_mid_gross_bps_per_session": float(dates.known_mid_gross_bps.mean()),
                    "known_spread_cost_bps_per_session": float(dates.known_spread_cost_bps.mean()),
                    "known_normal_fee_bps_per_session": float(dates.known_fee_normal_bps.mean()),
                    "known_extra_stress_cost_bps_per_session": float(dates.known_stress_cost_bps.mean()),
                    **{state: int(dates[state].sum()) for state in STATUSES}}
            assert counts["priced"] == base["priced"] and counts["entry_unknown"] == base["entry_unknown"]
            assert counts["exit_unknown"] == base["exit_unknown"]
            for scenario in SCENARIOS:
                field = f"net_{scenario}_bps"
                v = priced[field]
                books.append({**base, "scenario": scenario,
                              "known_net_bps_per_session": float(dates[f"known_{field}"].mean()),
                              "mean_net_bps_per_priced_trade": metric_mean(v), "wins": int(v.gt(0).sum()),
                              "losses": int(v.lt(0).sum()), "ties": int(v.eq(0).sum()),
                              "mean_winner_bps": metric_mean(v[v.gt(0)]), "mean_loser_bps": metric_mean(v[v.lt(0)]),
                              "known_subtotal_drawdown_bps": max_drawdown(dates[f"known_{field}"])})
        for arm in CONTROLS[1:]:
            for scenario in SCENARIOS:
                fields = matched_local[f"difference_{scenario}__{arm}"]
                diagnostics.append({"year": "all" if year is None else year, "control": arm, "scenario": scenario,
                                    "candidate_calls": len(fields), "known_differences": int(fields.notna().sum()),
                                    "unknown_differences": int(fields.isna().sum()),
                                    "shared_direction": int(matched_local[f"same_side__{arm}"].sum()),
                                    "neutral_control": int(matched_local[f"direction__{arm}"].eq(0).sum()),
                                    "shared_gate": int(matched_local[f"gate__{arm}"].sum()),
                                    "shared_priced_book_clock": int(matched_local[f"common_priced_book__{arm}"].sum()),
                                    "mean_per_known_clock_bps": metric_mean(fields),
                                    "known_subtotal_bps_per_scheduled_session": float(fields.sum() / local.session.nunique())})
    return pd.DataFrame(books), pd.DataFrame(diagnostics)


def report(books, comparisons, inference, diagnostic, source):
    steady = books.loc[books.year.eq("all")]
    normal = steady.loc[steady.scenario.eq("normal")].set_index("arm")
    stress = steady.loc[steady.scenario.eq("stress")].set_index("arm")
    outcome = "ADVANCE" if (comparisons.lower_95.gt(0) & comparisons.missing_bounds_identified).all() else "STOP"
    n = int(comparisons.scheduled_sessions.iloc[0])
    lines = ["# GBPUSD three-minute directional economics", "",
             f"**{outcome}.** The frozen policy was evaluated on {n:,} admitted NY17 development sessions from 2018 through 20 December 2021. The primary outcome is stressed net basis points per scheduled session.",
             "", "```text", "Book         Priced    Entry?   Exit?  Blocked  Normal bp/session  Stress bp/session  Stress bp/trade"]
    for arm in stress.index:
        r = stress.loc[arm]
        trade = f"{r.mean_net_bps_per_priced_trade:+.4f}" if pd.notna(r.mean_net_bps_per_priced_trade) else "—"
        lines.append(f"{arm:<12} {r.priced:>6,d}  {r.entry_unknown:>8,d} {r.exit_unknown:>7,d} {r.capacity_blocked:>8,d} "
                     f"{normal.loc[arm, 'known_net_bps_per_session']:>+18.4f} {r.known_net_bps_per_session:>+18.4f} {trade:>16}")
    lines.extend(["```", "", "Book sums retain every scheduled session. Entry and exit question marks are unpriced attempts, and the sums are known subtotals.",
                  "", "```text", "Held clock minus    Complete   Stress bp/session    Simultaneous 95% CI    Unmatched own/control"])
    for r in comparisons.itertuples(index=False):
        lines.append(f"{r.control:<19} {r.paired_complete_sessions:>5,d}/{n:<5,d} {r.stress_paired_mean_bps:>+13.4f} "
                     f"[{r.lower_95:>+9.4f}, {r.upper_95:>+9.4f}] {r.unmatched_candidate:>11,d}/{r.unmatched_control:<6,d}")
    lines.extend(["```", "", f"The paired complete-date intervals use 28-day calendar blocks and a shared critical value of {inference['critical_value']:.4f}. The full-roster known difference, complete-date normal comparisons, and missing-payoff tipping magnitudes are in [CONTRASTS.csv](CONTRASTS.csv)."])
    if (~comparisons.missing_bounds_identified).any():
        lines.append("The tape does not bound the unmatched payoffs. The complete-date intervals leave those payoffs unidentified.")
    lines.extend(["", "```text", "Same-clock control     Known comparisons     Shared side   Both gated   Both priced    Stress bp/known clock"])
    diag = diagnostic.loc[diagnostic.year.eq("all") & diagnostic.scenario.eq("stress")]
    for r in diag.itertuples(index=False):
        lines.append(f"{r.control:<23} {r.known_differences:>6,d}/{r.candidate_calls:<6,d}  {r.shared_direction:>11,d} "
                     f"{r.shared_gate:>11,d} {r.shared_priced_book_clock:>13,d} {r.mean_per_known_clock_bps:>+24.4f}")
    lead = stress.loc["hold_clock"]
    lines.extend(["```", "", "The same-clock controls use their own signs at every held-clock gate call, independent of their own gate and capacity.",
                  "", f"The held-clock book had {lead.wins:,} stressed wins and {lead.losses:,} losses. Its average win was {lead.mean_winner_bps:+.3f} bp and its average loss {lead.mean_loser_bps:+.3f} bp."
                  f" Its mean adverse excursion was {lead.mean_worst_excursion_bps:+.3f} bp across {lead.mae_supported:,} priced trades with complete observed paths."
                  f" Known daily stressed subtotals had an additive maximum drawdown of {lead.known_subtotal_drawdown_bps:,.2f} bp.",
                  "", f"The last decoded quote minute was {source['maximum_quote_minute_decoded']}. The following mixed December 2021/January 2022 row group remained unopened."
                  " The inherited executable reference crosses paired minute openings and records a first quote timestamp. The archive does not observe actual order fills.",
                  "", "[Annual book results and risk](BOOK_SUMMARY.csv) · [Paired dated contrasts](DAILY_CONTRASTS.csv) · [Same-clock summaries](SAME_CLOCK_SUMMARY.csv) · [Frozen call cutoffs](CUTOFFS.json) · [Source custody](QUOTE_SOURCE.json) · [Result receipt](RESULT_LOCK.json)", ""])
    with (ROOT / "REPORT.md").open("xb") as stream:
        stream.write("\n".join(lines).encode("utf-8"))
    return outcome


def run(expected_call_lock):
    if sha(ROOT / "CALL_LOCK.json") != expected_call_lock:
        raise ValueError("The call receipt differs from the pre-outcome communicated hash")
    verify("DESIGN_LOCK.json")
    verify("CALL_LOCK.json")
    if (ROOT / "RESULT_LOCK.json").exists():
        raise FileExistsError("GBPUSD result is already sealed")
    calls = pq.read_table(ROOT / "PRE_OUTCOME_CALLS.parquet", use_threads=False).to_pandas()
    calls = calls.loc[calls.phase.eq("development")].reset_index(drop=True)
    calendar = pd.read_csv(ROOT / "CALENDAR.csv")
    tape = ScopedTape()
    marks = mark_clocks(calls, tape)
    ledger, fills = make_books(calls, marks)
    sessions = day_books(calendar, ledger, fills)
    matched = same_clock(calls, ledger, marks)
    daily, unidentified = contrasts(sessions, fills)
    comparison, inference = interval_family(daily)
    book, diagnostic = summaries(sessions, fills, matched)
    files = {
        "CLOCK_MARKS.parquet": marks, "BOOK_LEDGER.parquet": ledger, "ATTEMPTS.parquet": fills,
        "DAILY_BOOKS.csv": sessions, "SAME_CLOCK.parquet": matched, "DAILY_CONTRASTS.csv": daily,
        "UNIDENTIFIED.csv": unidentified, "CONTRASTS.csv": comparison, "BOOK_SUMMARY.csv": book,
        "SAME_CLOCK_SUMMARY.csv": diagnostic,
    }
    for name, frame in files.items():
        table(ROOT / name, frame)
    put_json(ROOT / "QUOTE_SOURCE.json", tape.receipt)
    verdict = report(book, comparison, inference, diagnostic, tape.receipt)
    outputs = [*files, "CALL_LOCK.json", "DESIGN_LOCK.json", "QUOTE_SOURCE.json", "REPORT.md"]
    seal("RESULT_LOCK.json", [ROOT / name for name in outputs],
         disposition=verdict, inference=inference, pre_outcome_call_lock_sha256=expected_call_lock,
         scheduled_sessions=int(calendar.development_denominator.sum()), original_development_clocks=len(calls),
         gated_union_clocks=len(marks), quote_endpoint_support=int(marks.endpoint_pair_known.sum()),
         score_from="2018-01-01", score_through="2021-12-20", post_2021_price_rows_decoded=0)
    print(verdict, sha(ROOT / "RESULT_LOCK.json"), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass the communicated SHA-256 of CALL_LOCK.json")
    run(sys.argv[1])
