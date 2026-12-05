# Input data store

`update_data.py` + package `data_pipeline/` build a local, leak-free store of
all model inputs under `data/` (committed snapshot; keep it updated with the 3-h job). Nothing here submits to the
Energy Arena.

## Sources

| Dataset | Source | Variables | Runs / resolution | History | Path |
|---|---|---|---|---|---|
| ICON-D2 grid (Eiser method) | DWD opendata | u10, v10, ASWDIR_S, ASWDIFD_S | runs 00/03/06/09Z of D-1; 1 h wind, 15 min solar | 06Z: 2026-05-23 (Eiser); 00/03/09Z: from 2026-11-29 | `data/weather/icon_d2/c*/` |
| ICON-D2 points | Open-Meteo Single Runs | u10, v10, ASWDIR_S, ASWDIFD_S; hub height u120, v120 (120 m) | runs 00/03/06/09Z, 48 h, 1 h | from 2026-04 (earliest run Open-Meteo has); hub height: new runs + backlog `icon_om_hub` (03Z/06Z only) | `data/weather/icon_d2_openmeteo/c*/` |
| ICON-D2 day-before proxy | Open-Meteo Previous Runs (`*_previous_day1`) | u10, v10, u120, v120 (from speed + direction), ASWDIR_S, ASWDIFD_S | stitched series, ~24-27 h lead per valid hour, 1 h | from 2024-10-01 (winters 2024/25 + 2025/26; ICON-D2 single runs exist only from 2026-04); D-1 proxy only, see `openmeteo_prevday.py` caveat | `data/weather/icon_d2_prevday1/c*/` |
| ECMWF IFS | Open-Meteo Single Runs | u10, v10, ASWDIR_S, ASWDIFD_S; hub height u100, v100 (100 m) | 00Z runs, 102 h, 1 h | from 2024-10-01 (backlog filled by the 3-h job, ~360 runs/day; Open-Meteo has 2024-03+); hub height: new runs + backlog `ecmwf_hub` | `data/weather/ecmwf_ifs/c*/` |
| MOSMIX_S | DWD opendata | u10, v10 (FF/DD), GHI (Rad1h) | hourly issues, 120 h, 1 h | only from 2026-11-26 18Z on | `data/weather/mosmix_s/c*/` |
| Load forecast DA | ENTSO-E A65 | total load DE-LU [MW] | 15 min | from 2023 | `data/market/load_forecast_da.parquet` |
| Prices DA | ENTSO-E A44 | DE-LU [EUR/MWh] (target) | 60 min until 2025-09, then 15 min | from 2023 | `data/market/prices_da.parquet` |
| Load actual | ENTSO-E A65/A16 | total load DE-LU [MW] | 15 min | from 2023 | `data/market/load_actual.parquet` |
| Wind/solar forecast DA (official TSO) | ENTSO-E A69 | solar, wind offshore, wind onshore [MW] | 15 min | from 2023 | `data/market/res_forecast_da.parquet` |
| Generation actual | ENTSO-E A75 | all production types [MW] | 15 min | from 2023 | `data/market/generation_actual.parquet` |
| Prices DA (backup) | Energy-Charts (Fraunhofer ISE, CC BY 4.0) | DE-LU [EUR/MWh] | 15 min | from 2023 | `data/market/backup/prices_da_energy_charts.parquet` |
| Forecasts + actuals (backup) | SMARD (Bundesnetzagentur) | load, wind on/offshore, PV forecast + actual, price | 15 min | from 2023 | `data/market/backup/smard.parquet` |
| Control reserve capacity | regelleistung.net | FCR, aFRR, mFRR (DE): avg / marginal capacity price [EUR/MW/h], volume, per 4-h block + direction; `fetched_at` = first download | daily auctions on D-1 | from 2025-10 (`--start` for older, data from 2023) | `data/market/balancing/capacity.parquet` |
| Balancing energy | regelleistung.net | aFRR, mFRR (DE): min / avg / marginal energy price [EUR/MWh], offered MW | 15 min, after delivery | from 2025-10 | `data/market/balancing/energy.parquet` |
| EXAA day-ahead auction | exaa.at (public JSON of the trading-results page) | 10:15 auction (grey; green = green-power premium) and 12:00 market coupling, DE + AT, 15 min / 60 min / blocks [EUR/MWh]; `fetched_at` = first download | D-1 ~10:20 local -> feature for D-1 11:00/12:00; every update run + extra EXAA-only runs 10:25/10:40 (`scheduling/de.kit.seminar.update-exaa.plist`) | 10:15 DE grey 15 min **from 2019-01-01** via ENTSO-E day-ahead prices DE-LU `sequence=2` (`--sources exaa_history`, identical to exaa.at, `source=entsoe_seq2`); all other auctions / AT / blocks only from 2026-12-01 (exaa.at shows the 2 newest days) | `data/market/exaa.parquet`, `exaa_blocks.parquet` |
| TTF / EUA | Yahoo (`TTF=F`, `CO2.L`) | daily OHLC | daily | 2017 / 2021 | `data/market/commodities_daily.parquet` |

All timestamps are UTC and label the **start** of the interval.

**Target prices**: use `data_pipeline.backup_sources.load_prices()` – ENTSO-E,
with days missing at ENTSO-E (e.g. 2026-11-21) filled from Energy-Charts.

**Official wind/solar forecasts** (ENTSO-E A69, SMARD) are published only in the
afternoon/evening of D-1 (legal deadline 18:00) – after the 12:00 cut-off. Use
them as a benchmark and as training targets, not as live features. Every update
logs future forecast values with their download time in
`data/market/vintages/` (`fetched_at`), so the real publication time becomes
measurable from now on.

### Weather: same variables and clusters as Eiser
- Clusters: Eiser's fixed KMeans clusters of the ICON-D2 grid in Germany + 50 km
  (`data_pipeline/clustering/`, MIT licence), ordered north → south.
- **ICON-D2 grid**: same download, cluster mean, solar de-accumulation and
  delivery-day slicing as `eiser-pipeline` (verified: identical to Eiser's output
  for delivery 2026-11-29, max. difference 0.003 W/m2). Same file format as
  `eiser-pipeline/data/icon/`, plus extra `run_hour` values 00/03/09.
- **ICON-D2 points / ECMWF**: one representative grid point per C=25 cluster
  (Open-Meteo rate limit); C=5 / C=1 are area-weighted means. Stored per run
  (`issue_time, timestamp, cluster_*`) with the full horizon. ICON points vs.
  grid for the same run: correlation 0.98–1.00, u10 MAE 0.1–0.2 m/s.
  → For a model that uses the 3-hourly ICON updates, train **and** predict on
  `icon_d2_openmeteo` (long history for every run hour); the grid store is the
  exact Eiser reference.
- **MOSMIX**: stations mapped to the cluster of their nearest ICON grid point,
  averaged per C=25 cluster, then area-weighted to C=5 / C=1. No direct /
  diffuse split, so only GHI (≈ ASWDIR_S + ASWDIFD_S).

## Availability on D-1 (local time) → which cut-off can use it

| Data | available from | usable for cut-off |
|---|---|---|
| MOSMIX_S issue HH UTC | ~HH:40 UTC | all (latest issue before cut-off) |
| ICON-D2 00Z | ~02:30 | D-1 07:00 … 12:00 |
| ICON-D2 03Z | ~05:30 | D-1 07:00 … 12:00 |
| ECMWF IFS 00Z | ~07:35 | D-1 08:00 … 12:00, D-2, D-3 |
| ICON-D2 06Z | ~08:30 | D-1 09:00 … 12:00 |
| ENTSO-E load forecast for D | ~10:00 (not guaranteed) | D-1 11:00, 12:00 |
| ICON-D2 09Z | ~11:30 | D-1 12:00 |
| Control reserve capacity results for D | D-1 morning (FCR auction 08:00, aFRR 09:00, mFRR 10:00; exact publication time logged in `fetched_at`) | later D-1 cut-offs (to be verified) |
| TTF / EUA close of D-2 | evening D-2 | all |

ICON-D2 runs 12–21Z of D-1 are issued after the cut-off and not stored.
ICON-D2 only reaches 48 h → no ICON for D-2 / D-3; use ECMWF there.

## Commands

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python update_data.py --import-eiser ../eiser-pipeline   # one-off: Eiser ICON history
.venv/bin/python update_data.py                                    # regular update (+45 backlog runs)
.venv/bin/python update_data.py --sources icon_om,ecmwf --backfill # big history chunk until API limit
.venv/bin/python update_data.py --status
```

Open-Meteo backlog: ICON + ECMWF runs at 25 calls each; the free limit is
10,000 calls/day (≈ 400 runs). Both models share **one queue sorted newest run
first**, so recent gaps are always closed before older history. Each regular
call fetches 45 backlog runs (8 calls/day → ~360 runs/day); a `--backfill`
call runs until the API limit and resumes where it stopped. Runs Open-Meteo
lacks are remembered in `data/weather/<model>/unavailable_runs.txt` and not
retried.

## Schedule: every 3 h (required)

DWD keeps **only the newest** ICON-D2 run per run hour and ~48 h of MOSMIX;
missed runs cannot be downloaded later. `run_update_data.sh` runs
`update_data.py` and logs to `logs/update_data_YYYYMMDD.log`. A lock file
prevents overlapping runs. Every source has a time limit (25 min; ENTSO-E
requests time out after 90 s), so a connection that hangs after sleep or a
network loss can no longer block the lock and all later runs (happened
2026-11-30 17:50 → 2026-12-01 19:15).

macOS (launchd, 02:50, 05:50, 08:50, 11:40, 14:50, 17:50, 20:50, 23:50):
```bash
cp scheduling/de.kit.seminar.update-data.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/de.kit.seminar.update-data.plist
launchctl start de.kit.seminar.update-data        # test once, then check logs/
```
If the log shows `Operation not permitted`, grant `/bin/bash` Full Disk Access
(System Settings → Privacy & Security), because the repo is in `~/Documents`.
A laptop only updates while awake; for the competition use the VM
(Windows Task Scheduler, same times, `.venv\Scripts\python update_data.py`).

## Known gaps
- ICON-D2 grid 06Z: deliveries 2026-06-19, 2026-11-17 … 11-26 are missing in Eiser's history, 2026-11-28 was
  no longer on DWD. Open-Meteo (`icon_d2_openmeteo`) has all of them → use it as the model's ICON source.
- ICON-D2 grid, delivery 2026-09-15 08:00 local: corrupt value in Eiser's history (1,748 W/m2), set to NaN by
  the plausibility check (direct > 1,100 / diffuse > 700 W/m2 → NaN, also applied to new runs).
- ECMWF run 2026-09-19 00Z lacks radiation beyond +72 h (Open-Meteo archive gap; only affects D-3 use).
  Runs Open-Meteo does not have at all are listed in `data/weather/<model>/unavailable_runs.txt`.
- TTF has no quote on 32 days where EUA has one (US holidays on Yahoo) → forward-fill in features.
- ENTSO-E has no DE-LU day-ahead prices for 2026-11-21 (also missing in Eiser's cache); fill from SMARD if needed.
