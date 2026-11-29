"""Decision-time clock features shared by the FX/index research families."""

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from .sessions import LONDON_NEW_YORK


CLOCK_COLUMNS = ("utc_minute_sin", "utc_minute_cos", "minutes_from_london_open", "minutes_from_new_york_open")
YEARS = (2018, 2019, 2020, 2021)


def year_minute(year):
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp()) // 60


def decision_years(minutes):
    bounds = [year_minute(year) for year in range(2013, 2023)]
    return 2012 + np.searchsorted(bounds, minutes, side="right")


def clock_fields(minutes):
    """Elapsed minutes since the open on that session's local calendar date."""
    if not len(minutes):
        return np.empty((0, len(CLOCK_COLUMNS)))
    minute_of_day = minutes % 1440
    angle = minute_of_day * (2 * np.pi / 1440)
    first = datetime.fromtimestamp(int(minutes.min()) * 60, tz=timezone.utc).date() - timedelta(days=2)
    last = datetime.fromtimestamp(int(minutes.max()) * 60, tz=timezone.utc).date() + timedelta(days=2)
    days = [first + timedelta(days=index) for index in range((last - first).days + 1)]
    values = [np.sin(angle), np.cos(angle)]
    for window in LONDON_NEW_YORK:
        zone = ZoneInfo(window.zone)
        midnights = [int(datetime.combine(day, time.min, zone).timestamp()) // 60 for day in days]
        opens = np.array([int(datetime.combine(day, window.opens, zone).timestamp()) // 60 for day in days])
        local_day = np.searchsorted(midnights, minutes, side="right") - 1
        values.append(minutes - opens[local_day])
    return np.column_stack(values)


def stable_keys(minutes):
    """Deterministic distinct tie keys within a market, sleeve and timeframe."""
    value = minutes.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> 27)) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> 31)
