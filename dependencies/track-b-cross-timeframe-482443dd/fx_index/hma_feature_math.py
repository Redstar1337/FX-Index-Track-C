"""Completed-bar path and ADX coordinates for the native HMA study."""

from math import exp, isfinite, log1p, sqrt

import numpy as np
from numba import njit

from .adx import ADX_LENGTH, TEMA_LENGTH
from .shopster_price_path import conditional_exit_time


PATH_NAMES = ("volatility_20", "variance_ratio_63_5", "effective_bars_20", "path_location_20_20",
              "log_volatility_10_63", "path_efficiency_20")


@njit
def _variance(values, start, length):
    mean = 0.
    squares = 0.
    for n in range(length):
        increment = values[start + n] - mean
        mean += increment / (n + 1)
        squares += increment * (values[start + n] - mean)
    return max(0., squares / (length - 1))


@njit
def paths(close, adjacent):
    """Use only contiguous completed closes, resetting at every unsupported bar."""
    result = np.full((len(close), len(PATH_NAMES)), np.nan)
    returns = np.full(len(close), np.nan)
    five = np.full(len(close), np.nan)
    age = 0
    for i in range(1, len(close)):
        if not adjacent[i]:
            age = 0
            continue
        age += 1
        returns[i] = log1p((close[i] - close[i - 1]) / close[i - 1])
        if age >= 5:
            five[i] = returns[i - 4:i + 1].sum()
        if age >= 20:
            result[i, 0] = sqrt(_variance(returns, i - 19, 20))
            squared = returns[i - 19:i + 1] ** 2
            fourth = np.dot(squared, squared)
            if fourth > 0.:
                result[i, 2] = squared.sum() ** 2 / fourth
            travel = np.abs(np.diff(close[i - 20:i + 1])).sum()
            result[i, 5] = abs(close[i] - close[i - 20]) / travel if travel else 0.
        if age >= 40:
            anchor = i - 20
            sigma = result[anchor, 0]
            if sigma > 0.:
                scale = sigma * sqrt(20.)
                weighted, weights, unweighted = 0., 0., 0.
                for j in range(anchor + 1, i + 1):
                    distance = log1p((close[j - 1] - close[anchor]) / close[anchor]) / scale
                    weight = exp(-.5 * distance * distance)
                    square = returns[j] ** 2
                    weighted += weight * square
                    weights += weight
                    unweighted += square
                result[i, 3] = (weighted / weights - unweighted / 20.) / (sigma * sigma)
        if age >= 63:
            variance = _variance(returns, i - 62, 63)
            if variance > 0.:
                result[i, 1] = _variance(five, i - 58, 59) / (5. * variance)
                recent = _variance(returns, i - 9, 10)
                if recent > 0.:
                    result[i, 4] = .5 * np.log(recent / variance)
    return result


@njit
def wilder_adx(high, low, close, adjacent):
    """Batch form of AdxTemaBands' Wilder seed, recurrence and gap resets."""
    result = np.full(len(close), np.nan)
    smooth_count = dx_count = 0
    tr = plus = minus = level = 0.
    for i in range(1, len(close)):
        if not adjacent[i]:
            smooth_count = dx_count = 0
            tr = plus = minus = level = 0.
            continue
        up, down = high[i] - high[i - 1], low[i - 1] - low[i]
        r = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        p = up if up > down and up > 0. else 0.
        m = down if down > up and down > 0. else 0.
        if smooth_count < ADX_LENGTH:
            smooth_count += 1
            tr, plus, minus = tr + r, plus + p, minus + m
        else:
            tr, plus, minus = tr - tr / ADX_LENGTH + r, plus - plus / ADX_LENGTH + p, minus - minus / ADX_LENGTH + m
        if smooth_count < ADX_LENGTH:
            continue
        if tr <= 0. or plus + minus <= 0.:
            dx_count, level = 0, 0.
            continue
        dx = 100. * abs(plus - minus) / (plus + minus)
        if dx_count < ADX_LENGTH:
            dx_count += 1
            level += dx
            if dx_count == ADX_LENGTH:
                level /= ADX_LENGTH
            else:
                continue
        else:
            level = (level * (ADX_LENGTH - 1) + dx) / ADX_LENGTH
        result[i] = level
    return result


@njit
def _adx_ema(values):
    output = np.full(len(values), np.nan)
    count, seed, mean = 0, 0., 0.
    for i, value in enumerate(values):
        if not isfinite(value):
            count, seed = 0, 0.
        elif count < TEMA_LENGTH:
            seed += value
            count += 1
            if count == TEMA_LENGTH:
                mean = seed / TEMA_LENGTH
                output[i] = mean
        else:
            mean += (value - mean) * (2. / (TEMA_LENGTH + 1))
            output[i] = mean
    return output


@njit
def _adx_position(adx, tema):
    position = np.full(len(adx), np.nan)
    for i in range(TEMA_LENGTH - 1, len(adx)):
        if isfinite(tema[i]):
            variance = _variance(adx, i - TEMA_LENGTH + 1, TEMA_LENGTH) * (TEMA_LENGTH - 1) / TEMA_LENGTH
            if variance > 0.:
                position[i] = (adx[i] - tema[i]) / sqrt(variance)
    return position


def adx_columns(high, low, close, adjacent):
    adx = wilder_adx(high, low, close, adjacent)
    ema = _adx_ema(adx)
    second = _adx_ema(ema)
    tema = 3 * ema - 3 * second + _adx_ema(second)
    return {
        "adx14": adx,
        "adx14_change": np.r_[np.nan, np.diff(adx)],
        "adx_above_ema789": np.where(np.isfinite(ema), adx > ema, np.nan),
        "adx_above_tema789": np.where(np.isfinite(tema), adx > tema, np.nan),
        "adx_tema789_position": _adx_position(adx, tema),
    }


@njit
def visible_zone_counts(close, lower, upper, adjacent):
    """Use the two original edges at every bar, including exact contact."""
    result = np.full(len(close), np.nan)
    hits = np.zeros(len(close), dtype=np.int8)
    age = 0
    for i in range(len(close)):
        if not adjacent[i]:
            age = 0
        if not (isfinite(lower[i]) and isfinite(upper[i]) and lower[i] < upper[i]):
            age = 0
            continue
        hits[i] = lower[i] <= close[i] <= upper[i]
        age += 1
        if age >= 20:
            result[i] = hits[i - 19:i + 1].sum()
    return result


@njit
def _narrow_barrier_time(down, spot, up, sigma):
    """Evaluate the Jensen gap as a factored series for a narrow envelope."""
    width = up - down
    w = width / down
    p, q = (spot - down) / width, (up - spot) / width
    total, series, term = .5, 1., 1.
    for n in range(3, 20):
        term *= -w
        series = 1. + p * series
        total += term * series / n
    return 2. * p * q * w * w * total / (sigma * sigma)


@njit
def _narrow_barriers(low, spot, high, sigma):
    result = np.full(len(spot), np.nan)
    for i in range(len(spot)):
        if 0 < low[i] < spot[i] < high[i] and sigma[i] > 0. and (high[i] - low[i]) / low[i] < .125:
            result[i] = _narrow_barrier_time(low[i], spot[i], high[i], sigma[i])
    return result


def barrier_bars(low, spot, high, sigma):
    result = _narrow_barriers(low, spot, high, sigma)
    wide = (low > 0.) & (low < spot) & (spot < high) & (sigma > 0.) & ((high - low) >= .125 * low)
    for i in np.flatnonzero(wide):
        value = conditional_exit_time(low[i], spot[i], high[i], sigma[i])
        if value is not None:
            result[i] = value
    return result
