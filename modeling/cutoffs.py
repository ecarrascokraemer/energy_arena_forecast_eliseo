"""The 8 Energy Arena submission cut-offs and the as-of availability rules.

A cut-off ``D-k HH:00`` (local time) forecasts all quarter hours of delivery
day D.  A feature may only use information that was published at least
``MARGIN`` before the cut-off (time for computing and uploading).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data_pipeline.config import TIMEZONE

MARGIN = pd.Timedelta(minutes=15)

# Publication delay after the nominal run time (UTC) until the run is
# complete at Open-Meteo.  DWD finishes ICON-D2 ~1:45 h after the run start,
# ECMWF IFS 00Z is open data from ~06:00 UTC on.
WEATHER_LAG = {
    "icon_om": pd.Timedelta(hours=2),
    "ecmwf": pd.Timedelta(hours=6, minutes=30),
}

# ENTSO-E day-ahead total load forecast: legally published at the latest two
# hours before day-ahead gate closure (Reg. 543/2013 Art. 6.1(b)) -> 10:00 on D-1.
LOAD_FORECAST_PUBLISHED = pd.Timedelta(hours=10)   # local clock time on D-1

# Day-ahead prices for day X are published on X-1 at ~13:00 local, i.e. at a
# cut-off on day C (<= 12:00) prices are known up to and including day C.


@dataclass(frozen=True)
class Cutoff:
    days_ahead: int     # k in D-k
    hour: int           # local hour

    @property
    def name(self) -> str:
        return f"D-{self.days_ahead}_{self.hour:02d}00"

    def at(self, delivery_day: pd.Timestamp) -> pd.Timestamp:
        """Cut-off time (tz-aware, local) for delivery day ``delivery_day``."""
        day = pd.Timestamp(delivery_day).tz_localize(None).normalize() - pd.Timedelta(days=self.days_ahead)
        return pd.Timestamp(day + pd.Timedelta(hours=self.hour)).tz_localize(TIMEZONE)

    def information_time(self, delivery_day) -> pd.Timestamp:
        """Latest publication time a feature may have (cut-off minus margin)."""
        return self.at(delivery_day) - MARGIN

    @property
    def uses_icon(self) -> bool:      # ICON-D2 only reaches 48 h
        return self.days_ahead == 1

    @property
    def has_load_forecast(self) -> bool:
        return self.days_ahead == 1 and pd.Timedelta(hours=self.hour) - MARGIN >= LOAD_FORECAST_PUBLISHED


CUTOFFS = [
    Cutoff(3, 12), Cutoff(2, 12),
    Cutoff(1, 7), Cutoff(1, 8), Cutoff(1, 9), Cutoff(1, 10), Cutoff(1, 11), Cutoff(1, 12),
]
