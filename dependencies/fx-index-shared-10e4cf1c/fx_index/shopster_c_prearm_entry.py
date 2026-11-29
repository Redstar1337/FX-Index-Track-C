"""Causal quote-level C pre-arm intent mechanics."""

from __future__ import annotations

from math import isfinite

import numpy as np

from .shopster_tick_entry import Episode, Intent, RangeTape, _allowed, in_band


def c_prearm_intent(tape: RangeTape, episode: Episode, first_ms: int | None = None) -> tuple[Intent | None, str]:
    """Return the first causal C pre-arm passing the fixed quote and MACD gates.

    The existing strict, earlier-price, and earlier-MACD paths do not call this
    helper.  Its C state follows the tick pilot's initial minimum and subsequent
    more-adverse/equal-after-bounce revision rule.  No favorable price step or
    provisional-turn test is used here.
    """
    incoming = episode.incoming
    if incoming is None or not isfinite(incoming) or incoming >= 0:
        return None, "NO_ADVERSE_INCOMING"
    if not isfinite(episode.recovered) or episode.recovered <= incoming:
        return None, "NO_B_RECOVERY"
    if episode.end <= episode.b_known + 1:
        return None, "NO_POST_B_QUOTES"

    bids = tape.ticks[:, 1]
    asks = tape.ticks[:, 2]
    side = episode.side
    after_b = min(episode.b_known, tape.bars[episode.b_bar].quote + 1)
    c = after_b + int(np.argmin(side * bids[after_b:episode.b_known + 1]))
    adverse = side * int(bids[c])
    swept = side * (int(bids[c]) - episode.a) < 0
    reclaimed = swept and any(
        side * (int(bids[index]) - episode.a) > 0
        for index in range(c + 1, episode.b_known + 1)
    )
    previous = side * int(bids[episode.b_known])
    last_reason = "NO_C_RETEST"
    span = side * (episode.b - episode.a)
    if span <= 0:
        return None, "INVALID_AB_GEOMETRY"

    for quote in range(episode.b_known + 1, episode.end):
        bid = int(bids[quote])
        current = side * bid
        if current < adverse or (current == adverse and previous > adverse):
            c, adverse = quote, current
            swept = side * (bid - episode.a) < 0
            reclaimed = False
        if swept and side * (bid - episode.a) > 0:
            reclaimed = True

        c_depth = side * episode.b - adverse
        if 5 * c_depth < 2 * span:
            previous = current
            continue
        if first_ms is not None and _allowed(tape, quote, first_ms) is None:
            previous = current
            continue

        price = int(asks[quote] if side == 1 else bids[quote])
        if not in_band(side, price, episode.a, episode.b):
            last_reason = "NO_ENTRY_BAND"
            previous = current
            continue
        if swept and not reclaimed:
            last_reason = "SWEEP_A_RECLAIM_REQUIRED"
            previous = current
            continue
        protection = bid if side == 1 else int(asks[quote])
        if side * (protection - episode.stop) <= 0:
            last_reason = "PROTECTION_ALREADY_TOUCHED"
            previous = current
            continue

        c_count = int(np.searchsorted(tape.closes, c, side="right"))
        c_macd = side * tape.preview(c_count, int(bids[c]))
        if not isfinite(c_macd) or c_macd <= incoming:
            last_reason = "C_MACD_NOT_WEAKER"
            previous = current
            continue
        return Intent(quote, price, c, int(bids[c]), c_macd, None), "PREARM_INTENT"

    if swept and not reclaimed and last_reason in {"NO_C_RETEST", "NO_ENTRY_BAND"}:
        return None, "SWEEP_A_RECLAIM_REQUIRED"
    return None, last_reason
