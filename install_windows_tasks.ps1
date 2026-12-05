# Windows: register the two scheduled tasks (run in an ADMINISTRATOR PowerShell).
#   powershell -ExecutionPolicy Bypass -File install_windows_tasks.ps1          # daemon as DRY RUN
#   powershell -ExecutionPolicy Bypass -File install_windows_tasks.ps1 -Live    # daemon submits
# Both tasks run without an open login session (S4U) and restart on failure.
# Re-running the script replaces the tasks (e.g. to switch from dry run to -Live).
param([switch]$Live)

$root = $PSScriptRoot
$user = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 5) -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew

# 1) data store every 3 h (same times as the Mac launchd job)
$times = "02:50","05:50","08:50","11:40","14:50","17:50","20:50","23:50"
$triggers = $times | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
$action = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $root `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$root\run_update_data.ps1`""
Register-ScheduledTask -TaskName "EnergyArena Update Data" -Action $action -Trigger $triggers `
    -Principal $principal -Settings $settings -Force | Out-Null

# 2) live-runner daemon at system start (+ started right now)
$liveArg = if ($Live) { " -Live" } else { "" }
$action = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $root `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$root\run_live_runner.ps1`"$liveArg"
Stop-ScheduledTask -TaskName "EnergyArena Live Runner" -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName "EnergyArena Live Runner" -Action $action `
    -Trigger (New-ScheduledTaskTrigger -AtStartup) -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName "EnergyArena Live Runner"

# never sleep on AC power
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

$mode = if ($Live) { "LIVE - submits to both accounts" } else { "DRY RUN - nothing is sent" }
Write-Host "Tasks registered. Live runner: $mode"
Get-ScheduledTask -TaskName "EnergyArena*" | Format-Table TaskName, State
