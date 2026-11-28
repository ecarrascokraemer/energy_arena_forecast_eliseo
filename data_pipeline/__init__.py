"""Input data store for the DE-LU day-ahead price model.

Sources (all stored below ``data/`` in the repository root):

- ``icon_d2``     DWD ICON-D2 06 UTC run, cluster means C=1/5/25
                  (identical method and file format as Eiser et al. 2026).
- ``mosmix``      DWD MOSMIX_S station forecasts aggregated to the same clusters.
- ``ecmwf``       ECMWF IFS runs via the Open-Meteo Single Runs API
                  (true as-issued forecasts, history from 2024-03).
- ``load``        ENTSO-E day-ahead total load forecast DE-LU (15 min).
- ``prices``      ENTSO-E day-ahead prices DE-LU (target variable).
- ``commodities`` TTF front-month gas and EUA (daily, Yahoo Finance).

Entry point: ``python update_data.py --help``.
"""
