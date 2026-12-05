# Windows: update the input-data store (see DATA.md); scheduled every 3 h.
# Does NOT submit anything.  Extra arguments are passed to update_data.py.
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$logDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("update_data_{0}.log" -f (Get-Date -Format "yyyyMMdd"))
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$extra = @()
# DWD ICON-D2 grid needs cfgrib/eccodes (often not installable on Windows);
# the live models use the Open-Meteo ICON runs, so skip it if missing.
& $python -c "import cfgrib" 2>$null
if ($LASTEXITCODE -ne 0) { $extra = @("--exclude", "icon") }
"----- $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') -----" | Out-File -FilePath $log -Append -Encoding utf8
& $python -W ignore -u update_data.py @extra @args *>> $log
"exit code $LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
Get-ChildItem $logDir -Filter "update_data_*.log" | Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-30) } | Remove-Item
exit 0
