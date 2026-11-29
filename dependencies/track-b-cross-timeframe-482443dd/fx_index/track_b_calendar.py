"""Frozen analysis-clock choices and dated evidence for Track B."""

from datetime import date, time, timedelta

import numpy as np
import pandas as pd
from dateutil.easter import easter
from pandas.tseries.holiday import USFederalHolidayCalendar

from .track_b_sources import END, FX, LAUNCH, NY, START, local_minute, minute, session_grid


VENDOR_FX = "https://wiki.dukascopy.com/en/manuals/jforex4-desktop/trading-sessions-logic/"
VENDOR_CFD = "https://www.dukascopy.com/swiss/english/cfd/range-of-markets/"
CME_LISTING = "https://www.cmegroup.com/notices/clearing/2019/04/Chadv19-118R.pdf"
FX_2012 = "https://www.dukascopy.com/europe/english/about/ournews/holiday-trading-hours-schedule-dbl199690/"
FX_2013 = "https://www.dukascopy.com/swiss/pt/about/ournews/holiday-trading-hours-schedule-dbl199995"
FX_2015 = "https://www.dukascopy.com/swiss/english/about/ournews/market-closures-on-christmas-and-new-year"
OLD_PAUSE_END = "2021-06-27T22:00:00Z"


def holiday_envelope():
    """Conservative screen for US index exceptions with no claim of closure."""
    excluded = set(USFederalHolidayCalendar().holidays(start=START, end=END).date)
    excluded.add(date(2018, 12, 5))
    for year in range(2013, 2022):
        excluded.add(easter(year) - timedelta(days=2))
        november = date(year, 11, 1)
        thanksgiving = november + timedelta(days=(3 - november.weekday()) % 7 + 21)
        excluded.add(thanksgiving + timedelta(days=1))
        excluded.update(date(year, month, day) for month, day in ((7, 2), (7, 3), (12, 24), (12, 31)))
    return {day.isoformat(): {"status": "exception_unverified",
                              "evidence": "conservative US special-date screen"}
            for day in excluded}


def fx_exceptions():
    unresolved = {date(year, month, day).isoformat(): {
        "status": "exception_unverified", "evidence": "Christmas/New Year exception screen"
    } for year in range(2013, 2022) for month, day in ((1, 1), (12, 24), (12, 25), (12, 31))}
    documented = {
        "2013-01-01": ("documented_closed", None, FX_2012),
        "2013-12-24": ("ordinary", None, FX_2013),
        "2013-12-25": ("documented_early_close", "03:00", FX_2013),
        "2013-12-31": ("ordinary", None, FX_2013),
        "2014-01-01": ("documented_closed", None, FX_2013),
        "2015-12-24": ("ordinary", None, FX_2015),
        "2015-12-25": ("documented_early_close", "03:00", FX_2015),
        "2015-12-31": ("ordinary", None, FX_2015),
        "2016-01-01": ("documented_closed", None, FX_2015),
    }
    for day, (status, close, evidence) in documented.items():
        unresolved[day] = {"status": status, "close": close, "evidence": evidence}
    return unresolved


def calendar(market, *, start=START, end=END, native=False):
    if market in FX:
        grid = session_grid(market, start, end, exceptions=fx_exceptions())
    else:
        basis = "cme_archive_envelope" if native else "cfd_cash_hours_reference"
        exceptions = holiday_envelope()
        if not native:
            exceptions.update({day: {"status": "documented_early_close", "close": "13:00",
                                     "evidence": FX_2015}
                               for day in ("2015-12-24", "2015-12-31")})
            exceptions["2015-12-25"] = {"status": "documented_closed", "evidence": FX_2015}
            exceptions["2016-01-01"] = {"status": "documented_closed", "evidence": FX_2015}
        grid = session_grid(market, start, end, exceptions=exceptions, basis=basis)
    grid["pause_open"] = -1
    grid["pause_close"] = -1
    grid["roll_guard"] = False
    if native:
        dates = [date.fromisoformat(day) for day in grid.session]
        pause = np.array([local_minute(day, time(16, 15), NY) for day in dates])
        old_pause = pause < minute(OLD_PAUSE_END)
        grid.loc[old_pause, "pause_open"] = pause[old_pause]
        grid.loc[old_pause, "pause_close"] = pause[old_pause] + 15
        grid["roll_guard"] = overlaps_roll(grid.open_minute.to_numpy(), grid.close_minute.to_numpy())
        grid.loc[grid.close_minute.le(minute(LAUNCH)), "calendar_status"] = "pre_listing"
    return grid


def roll_windows():
    spans = []
    for year in range(2017, 2022):
        for month in (3, 6, 9, 12):
            first = date(year, month, 1)
            expiry = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
            spans.append((local_minute(expiry - timedelta(days=10), time(), NY),
                          local_minute(expiry + timedelta(days=1), time(), NY)))
    return spans


def overlaps_roll(start, end):
    blocked = np.zeros(len(start), dtype=bool)
    for lo, hi in roll_windows():
        blocked |= (start < hi) & (end >= lo)
    return blocked


def supported_schedule(grid):
    """Return UTC minutes in admitted session spans, with rows retained elsewhere."""
    cuts = []
    for row in grid.itertuples(index=False):
        if row.calendar_status not in ("ordinary", "documented_early_close") or row.roll_guard:
            continue
        if row.pause_open >= 0:
            cuts.extend((np.arange(row.open_minute, row.pause_open, dtype=np.int64),
                         np.arange(row.pause_close, row.close_minute, dtype=np.int64)))
        else:
            cuts.append(np.arange(row.open_minute, row.close_minute, dtype=np.int64))
    return np.concatenate(cuts)
