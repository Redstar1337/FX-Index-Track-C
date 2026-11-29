"""Diagnose frozen HMA books and replay H001 orders independently at normal costs."""

from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from . import dynamic_sleeves as native, sleeve_replay as replay
from .book_comparison import CashStatus
from .entry_clock import year_minute
from .native_a0 import _source
from .shopster_development import BEGIN, MINUTE_MS, SYMBOLS, VALIDATION, _digest
from .shopster_tick_pilot import _json


FRAMES = ("1m", "3m", "5m", "15m")
FIRST = year_minute(2018)
END = year_minute(2022)
YEARS = tuple(range(2018, 2022))
SLEEVES = tuple(f"H{i:03d}" for i in range(1, 19))
COLUMNS = ("decision", "entry_minute", "exit_minute", "side", "status", "entry_kind",
           "entry", "exit", "entry_spread", "exit_spread", "cash_disposition", "known_cash",
           "cash_evidence_ms", "frame", "sleeve", "hours", "occupancy")
SESSIONS = np.array(["Outside London & New York", "London only", "New York only", "Overlap"])
DURATION_EDGES = [-1, 1, 2, 5, 10, 20, 50, np.inf]
DURATION_BANDS = ["0–1", "2", "3–5", "6–10", "11–20", "21–50", "51+"]


def _read_positions(root, market, receipt, *, columns=COLUMNS, filters=None):
    ledger = root / market / "positions.parquet"
    expected = receipt["files"][ledger.name]
    if _digest(ledger) != expected:
        raise ValueError("Frozen position ledger digest differs")
    scope = (ds.field("frame").isin(FRAMES) & ds.field("sleeve").isin(SLEEVES)
             & (ds.field("decision") >= FIRST) & (ds.field("decision") < END))
    if filters is not None:
        scope &= filters
    rows = ds.dataset(ledger).to_table(columns=list(columns), filter=scope, use_threads=False).to_pandas()
    if _digest(ledger) != expected:
        raise ValueError("Frozen position ledger changed during read")
    return rows


def _cash_parity(rows, scorecard):
    groups = rows.groupby(["frame", "sleeve", "hours", "occupancy"], sort=False)
    for cell in scorecard.itertuples():
        hours = "all" if cell.cohort == "all_hours" else "london_new_york"
        key = (cell.frame, cell.sleeve, hours, cell.occupancy)
        actual = groups.get_group(key) if key in groups.indices else rows.iloc[:0]
        counts = actual["cash_disposition"].value_counts()
        if (counts.get(CashStatus.CLOSED, 0), counts.get(CashStatus.NONFILL, 0),
                counts.get(CashStatus.UNRESOLVED, 0)) != (cell.closed, cell.nonfill, cell.unresolved):
            raise ValueError(f"Disposition mismatch for {key}")
        if not isclose(float(actual["known_cash"].sum()), cell.cash_to_date, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f"Observed cash mismatch for {key}")
    if scorecard[["closed", "nonfill", "unresolved"]].to_numpy().sum() != len(rows):
        raise ValueError("Positions outside the frozen book roster")


def _mark_diagnostics(rows, signal_closes, execution):
    data = rows.copy()
    gross, _, net_bps = native._pnl({key: data[key].to_numpy() for key in
                                    ("entry", "exit", "side", "entry_spread", "exit_spread")}, execution)
    unit = execution.contract.point_value_usd if execution else None
    gross_bps = 10_000 * gross / (data["entry"] * unit) if unit else 10_000 * gross
    closed = data["cash_disposition"] == CashStatus.CLOSED
    if not np.array_equal(np.isfinite(net_bps), closed):
        raise ValueError("Closed rows do not match finite priced economics")
    closes = data.loc[closed, ["entry_minute", "exit_minute"]].to_numpy(dtype=np.int64)
    indices = np.searchsorted(signal_closes, closes, side="right")
    data.loc[closed, "bars"] = indices[:, 1] - indices[:, 0]
    data["entry_kind"] = data["entry_kind"].map({v.value: v.name.lower() for v in replay.EntryKind})
    data["status"] = data["status"].map({v.value: v.name.lower() for v in replay.Status})
    data["side"] = data["side"].map({1: "long", -1: "short"})
    data["net_bps"], data["gross_bps"] = net_bps, gross_bps
    times = data["decision"].to_numpy()
    unique, inverse = np.unique(times, return_inverse=True)
    data["session"] = SESSIONS[native._session_flags(unique, BEGIN, VALIDATION)[inverse]]
    data["utc_hour"] = times % 1440 // 60
    data["year"] = np.asarray(YEARS)[np.searchsorted([year_minute(y) for y in YEARS], times, side="right") - 1]
    data["hold_band"] = pd.cut(data["bars"], DURATION_EDGES, labels=DURATION_BANDS)
    return data


def _outcome_stats(rows):
    net, gross, bars = (rows[name] for name in ("net_bps", "gross_bps", "bars"))
    wins, losses, flats = net > 0, net < 0, net == 0
    count = int(net.notna().sum())
    status = rows["cash_disposition"]
    known_fills = rows["entry_minute"].notna()
    unresolved = status == CashStatus.UNRESOLVED

    def describe(mask):
        selected = bars[mask]
        return {"count": int(mask.sum()), "net_bps_total": float(net[mask].sum()),
                "mean_net_bps": float(net[mask].mean()) if mask.any() else None,
                "hold_bars_median": float(selected.median()) if mask.any() else None,
                "hold_bars_p90": float(selected.quantile(.9)) if mask.any() else None}

    return {
        "issued": len(rows), "closed": count, "known_fills": int(known_fills.sum()),
        "known_nonfill": int((status == CashStatus.NONFILL).sum()),
        "unresolved_with_fill": int((unresolved & known_fills).sum()),
        "unresolved_no_confirmed_fill": int((unresolved & ~known_fills).sum()),
        "by_status": {key: int(n) for key, n in rows["status"].value_counts().items()},
        "wins": describe(wins), "losses": describe(losses), "flats": int(flats.sum()),
        "closed_win_rate": int(wins.sum()) / count if count else None,
        "mean_net_bps": float(net.mean()) if count else None,
        "mean_gross_bps": float(gross.mean()) if count else None,
        "observed_cash": float(rows["known_cash"].sum()),
    }


def _group_stats(rows, key):
    return {str(value): _outcome_stats(group) for value, group in rows.groupby(key, observed=True)}


def _independent_h001(market, sleeve, actual, expected_roster):
    enter = sleeve[0]
    eligible = np.flatnonzero((market.bars.decision >= FIRST) & (market.bars.decision < END) & (enter != 0))
    clocks = market.bars.decision[eligible]
    if len(clocks) != expected_roster:
        raise ValueError("The independently rebuilt H001 roster size differs")
    matched = np.searchsorted(clocks, actual["decision"].to_numpy())
    if (len(np.unique(matched)) != len(actual) or np.any(matched >= len(clocks))
            or not np.array_equal(clocks[matched], actual["decision"].to_numpy())
            or not np.array_equal(enter[eligible[matched]], actual["side"].to_numpy())):
        raise ValueError("The independent H001 roster does not contain the booked orders")
    values, known = market.labels(eligible, sleeve, "all")
    priced = np.isfinite(values)
    if np.any(priced != (known >= 0)) or np.any(priced & ((known < clocks) | (known >= END))):
        raise ValueError("Independent payoff clocks failed custody checks")
    booked = np.zeros(len(clocks), dtype=bool)
    booked[matched] = True
    execution = market.execution["base"]
    cols = ("entry", "exit", "side", "entry_spread", "exit_spread")
    _, _, net_bps = native._pnl({key: actual[key].to_numpy() for key in cols}, execution)
    known_nonfill = actual["cash_disposition"].to_numpy() == CashStatus.NONFILL
    net_bps[known_nonfill] = 0.
    joint = np.isfinite(net_bps) & priced[matched]
    parity = np.isclose(net_bps[joint], values[matched[joint]], atol=1e-7, rtol=1e-9)
    clocks_equal = actual["cash_evidence_ms"].to_numpy()[joint] == known[matched[joint]] * MINUTE_MS

    def describe(use):
        has_value = use & priced
        return {"candidate_count": int(use.sum()), "unknown": int((use & ~priced).sum()),
                "known_zero": int((has_value & (values == 0)).sum()),
                "positive": int((has_value & (values > 0)).sum()),
                "negative": int((has_value & (values < 0)).sum()),
                "mean_known_nonzero_bps": float(values[has_value & (values != 0)].mean())
                if np.any(has_value & (values != 0)) else None}

    return {
        "all": describe(np.ones(len(clocks), dtype=bool)), "booked": describe(booked),
        "additional_opportunities": describe(~booked), "long": describe(enter[eligible] == 1),
        "short": describe(enter[eligible] == -1),
        "both_known": int(joint.sum()),
        "both_known_parity": int(np.count_nonzero(parity & clocks_equal)),
        "native_known_independent_unknown": int(np.count_nonzero(np.isfinite(net_bps) & ~priced[matched])),
        "native_unknown_independent_known": int(np.count_nonzero(~np.isfinite(net_bps) & priced[matched])),
    }


def run(data, baseline, pair, output):
    root = data / "derived/fx-index-research-goal-20261124"
    frozen = root / "native-frozen"
    readback_path = root / "NATIVE_FROZEN_READBACK.json"
    readback = json.loads(readback_path.read_bytes())
    pinned = readback["by_market"][pair]
    receipt_path = frozen / pair / "RUN.json"
    if _digest(receipt_path) != pinned["run_sha256"]:
        raise ValueError("Native receipt digest differs")
    receipt = json.loads(receipt_path.read_bytes())
    market, roster, provenance, control_sha, _ = _source(data, baseline, pair)
    if (market.binding != receipt["source_binding"] or provenance != receipt["reference_binding"]
            or control_sha != receipt["control_receipt_sha256"]):
        raise ValueError("The diagnostics and frozen controls bind to different inputs")
    rows = _read_positions(frozen, pair, receipt)
    scorecard_path = root / "NATIVE_FROZEN_BOOKS.csv"
    scorecard_sha = _digest(scorecard_path)
    scorecard = pd.read_csv(scorecard_path)
    scorecard = scorecard[(scorecard.market == pair) & (scorecard.family == "HMA") & scorecard.frame.isin(FRAMES)]
    if len(scorecard) != len(FRAMES) * len(SLEEVES) * 4:
        raise ValueError("The four-way book comparison has missing rows")
    _cash_parity(rows, scorecard)
    results = {}
    hma = [entry for entry in roster if entry[0] == "HMA"]
    _, _, a, b = hma[0]
    for frame in FRAMES:
        market.for_frame(frame, "HMA", hma, build_features=False)
        frame_rows = rows[rows["frame"] == frame]
        conservative = frame_rows[frame_rows.occupancy == "conservative"]
        all_hours = conservative[conservative.hours == "all"]
        marked = _mark_diagnostics(all_hours, market.bars.decision, market.execution["base"])
        cell = scorecard[(scorecard.frame == frame) & (scorecard.sleeve == "H001")]
        primary = cell[(cell.cohort == "all_hours") & (cell.occupancy == "conservative")].iloc[0]
        report = {
            "all_hours": _outcome_stats(marked),
            "by_side": _group_stats(marked, "side"),
            "by_session": _group_stats(marked, "session"),
            "by_utc_hour": _group_stats(marked, "utc_hour"),
            "by_year": _group_stats(marked, "year"),
            "by_sleeve": _group_stats(marked, "sleeve"),
            "by_entry_kind": _group_stats(marked, "entry_kind"),
            "by_hold_bars": _group_stats(marked[marked["bars"].notna()], "hold_band"),
            "book_variants": {},
        }
        for (hours, occupancy), block in frame_rows.groupby(["hours", "occupancy"]):
            diagnostic = _mark_diagnostics(block, market.bars.decision, market.execution["base"])
            report["book_variants"][f"{hours}/{occupancy}"] = _outcome_stats(diagnostic)
        report["independent_H001"] = _independent_h001(
            market, market.sleeve(a, b), all_hours[all_hours.sleeve == "H001"], int(primary.scored_roster))
        results[frame] = report
        print(pair, frame, "closed", report["all_hours"]["closed"],
              "independent H001", report["independent_H001"]["all"]["candidate_count"], flush=True)
    if _digest(scorecard_path) != scorecard_sha or _digest(receipt_path) != pinned["run_sha256"]:
        raise ValueError("The frozen evidence changed during the diagnostics")
    result = {
        "market": pair, "scope": "2018-01-01 inclusive to 2022-01-01 exclusive, UTC",
        "costs": receipt["execution"], "source_binding": market.binding,
        "frozen_run_sha256": pinned["run_sha256"],
        "positions_sha256": receipt["files"]["positions.parquet"], "scorecard_sha256": scorecard_sha,
        "script_sha256": _digest(Path(__file__)), "book_cells_reconciled": len(scorecard),
        "independent_method": "H001, one order per eligible close, contiguous quote block, native entry and exit",
        "frames": results,
    }
    _json(output, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=tuple(SYMBOLS), required=True)
    for flag in ("data", "baseline", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.baseline, args.pair, args.out)
