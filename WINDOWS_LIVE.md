# Running the live pipeline on a Windows (virtual) machine

The data pipeline, both models and `live_runner.py` run on Windows 10/11 with
Python 3.10-3.12 (64 bit).  Locks use `msvcrt` there, the per-source time
limit of `update_data.py` (SIGALRM) is skipped (HTTP timeouts still apply).

**Only one machine may run the daemon with `--live`.**  Mac and Windows VM
would otherwise both submit to the same accounts (the last upload wins), and
both would spend the shared Open-Meteo / ENTSO-E quotas.

## 1. Setup

```powershell
git clone <repo> ; cd energy-arena-participate ; git checkout data-pipeline
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-live.txt
copy <your .env> .env        # ARENA_API_KEY, ARENA_API_KEY_2, ENTSOE_API_KEY (never commit)
```

`requirements-live.txt` leaves out `cfgrib` / `eccodes` (DWD GRIB download,
hard to install on Windows, not used by the live models) and `torch`.

## 2. Data store

`data/` is in the repo (snapshot of the last commit), so cloning is enough.
If it is missing or old, either copy the whole `data\` folder from the Mac
(fast - ~ the last 14 months of weather runs are needed for the
LightGBM training window and cannot all be re-downloaded in one day because of
the Open-Meteo limit), or rebuild:

```powershell
.venv\Scripts\python.exe update_data.py --backfill --sources exaa_history,load,prices,generation,load_actual,energy_charts,smard,balancing,commodities,icon_prevday
.venv\Scripts\python.exe update_data.py --sources icon_om,ecmwf,icon_om_hub,ecmwf_hub --history-chunk 400   # repeat on following days
.venv\Scripts\python.exe update_data.py --status
```

## 3. Test (dry run, nothing is sent)

```powershell
.venv\Scripts\python.exe live_runner.py plan
.venv\Scripts\python.exe live_runner.py job --slot "2026-12-04 12:00" --replay
```

## 4. Scheduled tasks

```powershell
# data store every 3 h (backlog / DWD); the live runner updates itself before each slot
schtasks /Create /TN "EnergyArena Update Data" /SC HOURLY /MO 3 /ST 02:50 ^
  /TR "powershell -NoProfile -ExecutionPolicy Bypass -File %CD%\run_update_data.ps1"
# daemon at log on (DRY RUN); for live add  -Live  at the end of /TR
schtasks /Create /TN "EnergyArena Live Runner" /SC ONLOGON ^
  /TR "powershell -NoProfile -ExecutionPolicy Bypass -File %CD%\run_live_runner.ps1"
```

In the task properties: "Run whether user is logged on or not", "Do not stop
the task if it runs longer than ...", "Restart on failure every 5 min".
Power plan: sleep = never, and the VM host must keep the VM running
(no auto-suspend).  Time zone of the VM does not matter (all times are
computed in Europe/Berlin), but the clock must be NTP-synchronised.
