# Studio footage grabber installer for Windows. Run from this folder:
#   powershell -ExecutionPolicy Bypass -File install.ps1
# Installs Python + ffmpeg (if missing) and yt-dlp, then adds a scheduled task that checks for footage jobs every 10 minutes.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

if (-not (Have "python")) { winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements }
if (-not (Have "ffmpeg")) { winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements }
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

$py = (Get-Command python).Source
& $py -m pip install -q -U yt-dlp
Write-Host "Python: $py"; & ffmpeg -version | Select-Object -First 1

if (-not (Test-Path "$here\config.json")) { Copy-Item "$here\config.example.json" "$here\config.json"; Write-Host "Created config.json: paste your two keys into it." }

$pyw = Join-Path (Split-Path $py) "pythonw.exe"; if (-not (Test-Path $pyw)) { $pyw = $py }
$action = New-ScheduledTaskAction -Execute $pyw -Argument "`"$here\grabber.py`" --once" -WorkingDirectory $here
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 10)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName "CellShock Grabber" -Action $action -Trigger $trigger -Settings $settings -Description "Fetches footage for the Studio" -Force | Out-Null
Write-Host "Scheduled task 'CellShock Grabber' runs every 10 minutes. Log: $here\grabber.log"
