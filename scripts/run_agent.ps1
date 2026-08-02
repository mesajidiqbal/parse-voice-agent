<#
.SYNOPSIS
    Start the Luma Bistro voice agent (FastAPI + Pipecat SmallWebRTC).

.DESCRIPTION
    Runs uvicorn through `uv run` from the repo root, so the project's locked
    environment is used without activating a venv. Port 7860 is deliberate: the
    mock reservation API owns 8000 (see run_mock_api.ps1).

    Open http://localhost:7860/ in a browser and press Call. The browser will
    ask for microphone permission; Chrome and Edge treat localhost as a secure
    origin, so no TLS is needed for the demo.

.PARAMETER Port
    Port to bind. Defaults to 7860.

.PARAMETER BindHost
    Interface to bind. Defaults to 127.0.0.1.

.PARAMETER Reload
    Enable uvicorn auto-reload (development only; it restarts mid-call).

.EXAMPLE
    .\scripts\run_agent.ps1
.EXAMPLE
    .\scripts\run_agent.ps1 -Port 7870 -Reload
#>
[CmdletBinding()]
param(
    [int]$Port = 7860,
    [string]$BindHost = "127.0.0.1",
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path (Join-Path $repoRoot ".env"))) {
    Write-Warning "No .env found in $repoRoot. Copy .env.example to .env and add your provider keys."
}

$uvArgs = @(
    "run", "--directory", $repoRoot,
    "uvicorn", "voice_agent.main:app",
    "--host", $BindHost,
    "--port", $Port
)
if ($Reload) { $uvArgs += "--reload" }

$logDir = Join-Path $repoRoot "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$logFile = Join-Path $logDir "agent.log"

Write-Host "Luma Bistro voice agent -> http://$BindHost`:$Port/" -ForegroundColor Cyan
Write-Host "Log -> $logFile" -ForegroundColor DarkGray
# Without this, Python sees a pipe instead of a console, switches to block
# buffering, and neither the window nor the log file shows anything until the
# process exits — which silences the very log the demo is narrated from.
$env:PYTHONUNBUFFERED = "1"
# Authoritative, rather than trusting the app's default to resolve to the same
# path: the default is relative, so it only matched when launched from the root.
$env:LOG_FILE = $logFile
# No Tee-Object: piping this process through PowerShell block-buffers it, which
# silenced the window and lost whole calls. The app writes $logFile itself
# (LOG_FILE / logging_setup), so the console stream stays untouched here.
& uv @uvArgs
# PS 5.1 does not raise on a nonzero native exit code, so a failed start would
# otherwise look like a clean shutdown.
if ($LASTEXITCODE -ne 0) { throw "uv exited with code $LASTEXITCODE" }
