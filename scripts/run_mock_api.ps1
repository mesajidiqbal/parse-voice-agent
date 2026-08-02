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

Write-Host "Mock reservation API -> http://127.0.0.1:$Port/  (source: $StarterPath)" -ForegroundColor Cyan
& uv run --directory $repoRoot --with fastapi --with "uvicorn[standard]" `
    uvicorn "app:app" --app-dir $StarterPath --host 127.0.0.1 --port $Port
