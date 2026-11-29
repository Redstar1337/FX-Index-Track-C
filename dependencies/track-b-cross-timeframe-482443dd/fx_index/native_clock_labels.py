"""Independent native sleeve payoff, with the same execution as the chronological book."""

import numpy as np
from numba import njit

from .sleeve_replay import Status, _limit_order


@njit
def independent(indices, minutes, windows, first_trade, decisions, last_available, decision_windows,
                quotes, enter, leave, limits, guards, frame, end, restrict_entries, hma_family,
                fx_fee, point_value, fee):
    """Resolve each order with a free slot and its original exit signal."""
    values = np.full(len(indices), np.nan)
    known = np.full(len(indices), -1, dtype=np.int64)
    period_stop = np.searchsorted(minutes, end - 1)
    exit_indices = (np.flatnonzero(leave == 1), np.flatnonzero(leave == -1))
    exit_clocks = (decisions[exit_indices[0]], decisions[exit_indices[1]])
    for row, index in enumerate(indices):
        decision = decisions[index]
        first = first_trade[index]
        boundary = min(period_stop, last_available[index])
        if first >= boundary or minutes[first] != decision + 1:
            continue
        required = decision_windows[index] if restrict_entries else 0
        if restrict_entries and not (required & windows[first]):
            continue
        side = enter[index]
        quote_side = int(side == -1)
        if hma_family:
            fill, entry, _, status, _, clock = _limit_order(
                minutes, quotes.opening[quote_side], quotes.possible_touch[quote_side], quotes.assured_touch[quote_side],
                windows, required, first, boundary, max(1, frame - 1), limits[quote_side][index],
                guards[quote_side][index], side,
            )
            if fill < 0:
                if status in (Status.LIMIT_EXPIRED, Status.OPEN_BELOW_GUARD, Status.OPEN_ABOVE_GUARD):
                    values[row], known[row] = 0., clock
                continue
        else:
            fill, entry = first, quotes.market[quote_side][first]
        first_exit_clock = minutes[fill] + 1
        exit_slot = np.searchsorted(exit_clocks[quote_side], first_exit_clock)
        if exit_slot >= len(exit_indices[quote_side]):
            continue
        exit_index = exit_indices[quote_side][exit_slot]
        if last_available[exit_index] != last_available[index] or first_trade[exit_index] >= boundary:
            continue
        exit_minute = first_trade[exit_index]
        exit_price = quotes.market[1 - quote_side][exit_minute]
        move = side * (exit_price - entry)
        if point_value == 0.:
            net = move / entry - fx_fee * (1 + exit_price / entry)
        else:
            net = (move * point_value - 2 * fee) / (entry * point_value)
        values[row], known[row] = 10_000 * net, minutes[exit_minute] + 1
    return values, known
