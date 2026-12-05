# Windows: update the input-data store (see DATA.md); schedule every 3 h.
# Does NOT submit anything.  Extra arguments are passed to update_data.py.
Set-Location $PSScriptRoot
$logDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir ("update_data_{0}.log" -f (Get-Date -Format "yyyyMMdd"))
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
"----- $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') -----" | Out-File -FilePath $log -Append -Encoding utf8
& $python -W ignore -u update_data.py @args *>> $log
"exit code $LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
Get-ChildItem $logDir -Filter "update_data_*.log" | Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-30) } | Remove-Item
exit 0
