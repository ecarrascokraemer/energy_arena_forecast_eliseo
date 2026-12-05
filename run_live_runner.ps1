# Windows: start the continuous Energy Arena operation (live_runner.py daemon).
# DRY RUN unless "-Live" is passed:   powershell -ExecutionPolicy Bypass -File run_live_runner.ps1 -Live
# Register as a scheduled task "at log on" (see WINDOWS_LIVE.md).  Keeps the
# machine awake while running (SetThreadExecutionState).
param([switch]$Live)

Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "logs") -Force | Out-Null

Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this script runs
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$argsList = @("-W", "ignore", "-u", "live_runner.py", "daemon")
if ($Live) { $argsList += "--live" }
$log = Join-Path $PSScriptRoot "logs\launch_live_runner.log"
& $python @argsList *>> $log
exit $LASTEXITCODE
