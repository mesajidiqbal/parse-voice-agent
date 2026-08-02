<#
.SYNOPSIS
    Start the supplied mock reservation API (the assessment starter's app.py).

.DESCRIPTION
    The starter repo is never modified by this project — this script only runs
    it. By default it is expected as a sibling of this repo:

        <parent>/parse-voice-agent          (this repo)
        <parent>/parse_voice_assessment_starter/app.py

    The starter's own dependencies (fastapi, uvicorn, pydantic) are already in
    this project's locked environment, so `uv run` serves it without installing
    anything into the starter.

    Alternative documented path: the starter ships its own docker-compose.yml,
    so `docker compose up` from the starter directory works too. This script
    exists because the dev machine has no Docker on PATH (ADR §10).

.PARAMETER StarterPath
    Path to the starter directory. Defaults to the sibling layout above, or the
    MOCK_API_APP_PATH environment variable's parent directory when that is set.

.PARAMETER Port
    Port to bind. Defaults to 8000 — the port RESERVATION_API_BASE_URL expects.

.EXAMPLE
    .\scripts\run_mock_api.ps1
.EXAMPLE
    .\scripts\run_mock_api.ps1 -StarterPath D:\work\parse_voice_assessment_starter
#>
[CmdletBinding()]
param(
    [string]$StarterPath,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

if (-not $StarterPath) {
    if ($env:MOCK_API_APP_PATH) {
        $StarterPath = Split-Path -Parent $env:MOCK_API_APP_PATH
    }
    else {
        $StarterPath = Join-Path (Split-Path -Parent $repoRoot) "parse_voice_assessment_starter"
    }
}

$appFile = Join-Path $StarterPath "app.py"
if (-not (Test-Path $appFile)) {
    throw "Mock API app.py not found at $appFile. Pass -StarterPath <dir>."
}

$logDir = Join-Path $repoRoot "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$logFile = Join-Path $logDir "mock-api.log"

Write-Host "Mock reservation API -> http://127.0.0.1:$Port/  (source: $StarterPath)" -ForegroundColor Cyan
Write-Host "Log -> $logFile" -ForegroundColor DarkGray
# See run_agent.ps1: piping to Tee-Object makes Python block-buffer its output.
$env:PYTHONUNBUFFERED = "1"
# Tee: the access log is half the demo evidence (which endpoints were hit, in
# what order, with what status).
# 2>&1 turns native stderr into error-stream objects, which "Stop" would treat
# as terminating mid-run; the explicit exit-code check below replaces it.
$ErrorActionPreference = "Continue"
& uv run --directory $repoRoot --with fastapi --with "uvicorn[standard]" `
    uvicorn "app:app" --app-dir $StarterPath --host 127.0.0.1 --port $Port 2>&1 |
    Tee-Object -FilePath $logFile
# Tee is safe here now that Python is unbuffered (this is the starter's own app,
# so it cannot use our structlog file). PS 5.1 writes it UTF-16LE.
if ($LASTEXITCODE -ne 0) { throw "uv exited with code $LASTEXITCODE" }
