# Running the live pipeline on a Windows (virtual) machine

All commands are for **PowerShell** (default terminal in VS Code on Windows).
The data pipeline, both models and `live_runner.py` run on Windows 10/11 with
Python 3.10-3.12 (64 bit). Locks use `msvcrt`, the per-source time limit of
`update_data.py` (SIGALRM) is skipped (HTTP timeouts still apply), the DWD
ICON-D2 grid source (`icon`, needs cfgrib) is skipped automatically if cfgrib
is missing - the live models use the Open-Meteo ICON runs.

**Only one machine may run the daemon with `-Live` / `--live`.** Mac and VM
would otherwise both submit to the same accounts and share the Open-Meteo /
ENTSO-E quotas.

## 1. Tools (once, needs admin rights)

On the KIT IIP VMs installing is blocked for the normal user (winget exit
code 1625). Get a temporary admin login at https://commander.wiwi.kit.edu ->
"Adminzugang freischalten" -> your VM -> "Freischalten" (user `IIP-ctl-...`
plus password). Then: Start menu -> right-click "Windows PowerShell" -> "Run as
administrator" -> enter that admin login, and in this admin window:

```powershell
winget install -e --id Git.Git --scope machine
winget install -e --id Python.Python.3.12 --scope machine
```
Close VS Code completely and reopen it (PATH), check with `git --version` and
`py -3.12 --version` in a normal terminal.

## 2. Clone and install

```powershell
cd $HOME
git clone https://github.com/ecarrascokraemer/energy_arena_forecast_eliseo.git
cd energy_arena_forecast_eliseo
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-live.txt
```

`data/` is in the repo (snapshot of the last commit), so cloning is enough.

## 3. `.env` (never commit)

Create `.env` in the repo folder (VS Code: New File) with the same content as
on the Mac: `ARENA_API_KEY` (account A, LightGBM), `ARENA_API_KEY_2`
(account B, EiserPlus), `ENTSOE_API_KEY`, `ARENA_API_BASE_URL`,
`BASELINE_DATA_SOURCE`.

## 4. Test (dry run, nothing is sent)

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe update_data.py --status
.venv\Scripts\python.exe update_data.py --exclude icon --history-chunk 0
.venv\Scripts\python.exe live_runner.py plan
.venv\Scripts\python.exe live_runner.py job --slot "2026-12-04 12:00" --replay
```
The replay must end with payloads for accounts A and B (files under
`data\live\payloads\`); delete that folder afterwards.

## 5. Scheduled tasks

Open an **administrator** PowerShell as in step 1 (stay logged on at the
desktop with your own KIT account - the tasks run as that account, not as the
admin account), then:

```powershell
cd C:\Users\<your-user>\energy_arena_forecast_eliseo   # NOT $HOME: in the admin window that is the admin account
powershell -ExecutionPolicy Bypass -File install_windows_tasks.ps1          # DRY RUN
```

This registers "EnergyArena Update Data" (8x per day) and "EnergyArena Live
Runner" (at system start, started immediately), both running without an open
login session, restart on failure, and disables sleep on AC power.

Check: `Get-Content logs\live_*.log -Tail 20` and `data\live\heartbeat.txt`
(updated every 30 s).

**Go live** (after the dry run looked fine and the Mac is not live):
```powershell
powershell -ExecutionPolicy Bypass -File install_windows_tasks.ps1 -Live
```

Back to dry run: run the installer again without `-Live`.
Remove: `Unregister-ScheduledTask -TaskName "EnergyArena*" -Confirm:$false`.

## 6. VM host

The VM must keep running (no auto-suspend / auto-shutdown at the host), the
clock must be NTP-synchronised (`w32tm /query /status`). The time zone of the
VM does not matter (all times are computed in Europe/Berlin). Closing the
remote desktop window or signing out is fine (tasks run without login).

## 7. Updates from git

```powershell
git pull
```
`data/` and `logs/` change all the time on the VM: commit them only now and
then (`git add data logs ; git commit -m "data snapshot" ; git push`), never
`.env`.
