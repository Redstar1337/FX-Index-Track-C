"""Resolve the historical and confirmation rosters from calendar sources only."""
from datetime import date, timedelta
from pathlib import Path
import sys
import pandas as pd
from dateutil.easter import easter
from pandas.tseries.holiday import USFederalHolidayCalendar
import exchange_calendars as xc
from exchange_calendars import exchange_calendar_xnys
from basis import (ROOT, PRE, MODEL, B_SOURCE, RAW, XNYS_HASH, SNAPSHOT_HASH, PRE_HASH,
                   FROZEN_HASH, check, read, digest, csv_file, seal)


def calendar():
    # Same calendar version, module and rule ordering as the original cash-clock study.
    assert xc.__version__ == "4.13.2"
    check(Path(exchange_calendar_xnys.__file__), XNYS_HASH)
    sessions = xc.get_calendar("XNYS", start="2013-01-01", end="2023-12-31").schedule
    assert sessions.break_start.isna().all() and sessions.break_end.isna().all()
    op, cl = (sessions[key].dt.tz_convert("America/New_York").dt.strftime("%H:%M") for key in ["open","close"])
    assert op.eq("09:30").all() and cl.isin(["13:00","16:00"]).all()
    ends = dict(zip(sessions.index.strftime("%Y-%m-%d"), cl, strict=True))
    exceptions = set(USFederalHolidayCalendar().holidays("2013-01-01", "2023-12-31").date)
    exceptions.add(date(2018,12,5))
    for year in range(2013, 2024):
        nov = date(year,11,1)
        exceptions.update([easter(year)-timedelta(days=2), nov+timedelta(days=(3-nov.weekday())%7+22),
                           *(date(year,m,d) for m,d in [(7,2),(7,3),(12,24),(12,31)])])
    rows = []
    for stamp in pd.date_range("2013-01-01", "2023-12-31", freq="D"):
        day, s = stamp.date(), stamp.strftime("%Y-%m-%d")
        opened = int((stamp+pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").timestamp()//60)
        if day.weekday() >= 5:
            status = "weekend"
        elif s not in ends:
            status = "exchange_cash_closed"
        elif ends[s] == "13:00":
            status = "exchange_early_close"
        elif s in ("2015-12-24","2015-12-31"):
            status = "inherited_documented_early_close"
        elif day in exceptions:
            status = "inherited_exception_unverified"
        else:
            status = "full_cash_market_admitted"
        rows.append((s, (day-date(1970,1,1)).days, day.year, day.weekday(), opened, opened+390,
                     status=="full_cash_market_admitted", status, ends.get(s)))
    return pd.DataFrame(rows, columns=["session","date_id","year","weekday","ny_start","ny_end",
                                       "clock_supported","calendar_status","exchange_close_et"])


def run():
    check(PRE/"DELIVERY.json", PRE_HASH)
    check(PRE/"FROZEN_SETTINGS.json", FROZEN_HASH)
    for name, expected in read(PRE/"DELIVERY.json")["files"].items():
        check(PRE/name, expected)
    check(RAW/"SNAPSHOT.json", SNAPSHOT_HASH)
    if not (ROOT/"AUTHORIZATION.json").exists():
        seal("AUTHORIZATION.json", [], owner="Ahmed", reply="Yes",
             answered_question="Do you authorize opening 2022–23 for this one forecast-only test?",
             preregistration=str(PRE/"PROTOCOL.md"), design_sha256=digest(PRE/"PROTOCOL.md"),
             predecessor_delivery_sha256=PRE_HASH, frozen_settings_sha256=FROZEN_HASH,
             scope="USTech index CFD, 5m closes, 30m terminal absolute move at least 10 bp",
             first_date="2022-01-01", last_date="2023-12-31", unopened_from="2024-01-01",
             other_markets_or_horizons=0)
    grid = calendar()
    old_path = MODEL/"CALENDAR_USTech.csv"
    check(old_path, read(PRE/"FROZEN_SETTINGS.json")["inputs"]["market_math_deep_20261129/17_combinations/CALENDAR_USTech.csv"])
    old = pd.read_csv(old_path)
    ref = grid[grid.session.isin(old.session)].reset_index(drop=True)
    pd.testing.assert_frame_equal(old, ref[old.columns])
    # Verify the earlier archive covered every weekday in its registered interval.
    assert list(old.session) == list(pd.date_range(old.session.min(), old.session.max(), freq="B").strftime("%Y-%m-%d"))
    dates = grid[grid.year.isin([2022,2023])]
    warm = grid[(grid.session >= "2020-10-01") & (grid.session < "2022-01-01")]
    csv_file("CONFIRMATION_ROSTER.csv", dates)
    csv_file("HISTORICAL_ROSTER.csv", warm)
    names = ["AUTHORIZATION.json","basis.py","register.py","CONFIRMATION_ROSTER.csv","HISTORICAL_ROSTER.csv"]
    assert len(dates)==730
    seal("ROSTER_LOCK.json", names, calendar="exchange_calendars 4.13.2 XNYS", calendar_module_sha256=XNYS_HASH,
         inherited_exception_source=str(B_SOURCE/"fx_index/track_b_calendar.py"),
         inherited_exception_source_sha256=digest(B_SOURCE/"fx_index/track_b_calendar.py"),
         historic_compared_dates=len(old), historical_mismatches=0, raw_snapshot_sha256=SNAPSHOT_HASH,
         by_year=dates.groupby(["year","calendar_status"]).size().unstack(fill_value=0).to_dict(orient="index"),
         full_days=int(dates.clock_supported.sum()), scheduled_clocks=int(dates.clock_supported.sum()*71),
         quote_payloads_read_in_registration=0)
    print(dates.groupby(["year","calendar_status"]).size().to_string())


if __name__ == "__main__":
    run()
