<#
.SYNOPSIS
    Launch the AI Knowledge Platform in Docker Compose or local development mode.

.DESCRIPTION
    Supports flag-based execution (-Mode docker | local) or an interactive menu
    when invoked without parameters. Validates prerequisites before starting.

.EXAMPLE
    .\start-dev.ps1 -Mode docker
    .\start-dev.ps1 -Mode local
#>
[CmdletBinding()]
param(
    [ValidateSet("docker", "local")]
    [string]$Mode,

    [switch]$Detached
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Assert-CommandExists {
    param(
        [Parameter(Mandatory = $true)][string]$CommandName,
        [Parameter(Mandatory = $true)][string]$HelpMessage
    )
    if (-not (Get-Command $CommandName -ErrorAction SilentlyContinue)) {
        Write-Host "[ERROR] Missing prerequisite: '$CommandName'." -ForegroundColor Red
        Write-Host "        $HelpMessage" -ForegroundColor Yellow
        exit 1
    }
}

function Start-DockerMode {
    Assert-CommandExists -CommandName "docker" -HelpMessage "Install Docker Desktop (https://www.docker.com/products/docker-desktop/) and ensure Docker is on PATH."

    & docker compose version *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] 'docker compose' plugin is unavailable or Docker daemon is not running." -ForegroundColor Red
        Write-Host "        Start Docker Desktop and verify 'docker compose version' succeeds." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "[INFO] Starting full stack via Docker Compose (PostgreSQL/pgvector + FastAPI + Nginx/React)..." -ForegroundColor Cyan
    if ($Detached) {
        & docker compose up --build -d
    } else {
        & docker compose up --build
    }
    exit $LASTEXITCODE
}

function Start-LocalMode {
    $VenvPython = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"
    if (-not (Test-Path $VenvPython)) {
        Write-Host "[ERROR] Backend virtual environment not found at '$VenvPython'." -ForegroundColor Red
        if (-not (Get-Command "py" -ErrorAction SilentlyContinue) -and -not (Get-Command "python" -ErrorAction SilentlyContinue)) {
            Write-Host "        Python 3.11+ was not found on PATH. Install Python 3.11+ first." -ForegroundColor Yellow
        } else {
            Write-Host "        Create it from repo root with:" -ForegroundColor Yellow
            Write-Host "          py -3.11 -m venv backend\.venv" -ForegroundColor Gray
            Write-Host "          .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt" -ForegroundColor Gray
        }
        exit 1
    }

    Assert-CommandExists -CommandName "node" -HelpMessage "Install Node.js 20+ LTS (https://nodejs.org/) and ensure 'node' is on PATH."
    Assert-CommandExists -CommandName "npm" -HelpMessage "Install Node.js 20+ LTS (includes npm) and ensure 'npm' is on PATH."

    $NodeModulesDir = Join-Path $RepoRoot "frontend\node_modules"
    if (-not (Test-Path $NodeModulesDir)) {
        Write-Host "[ERROR] Frontend dependencies are not installed ('frontend\node_modules' missing)." -ForegroundColor Red
        Write-Host "        Run 'npm --prefix frontend install' first." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "[INFO] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    $BackendProcess = Start-Process -FilePath $VenvPython `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8000", "--reload") `
        -WorkingDirectory $RepoRoot `
        -PassThru `
        -NoNewWindow

    try {
        Write-Host "[INFO] Starting Vite frontend dev server on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
        Write-Host "[INFO] Press Ctrl+C to stop both services." -ForegroundColor DarkGray
        & npm --prefix frontend run dev
    } finally {
        if ($null -ne $BackendProcess -and -not $BackendProcess.HasExited) {
            Write-Host "`n[INFO] Stopping backend server tree (PID $($BackendProcess.Id))..." -ForegroundColor Yellow
            if (Get-Command "taskkill.exe" -ErrorAction SilentlyContinue) {
                & taskkill.exe /PID $BackendProcess.Id /T /F *> $null
            } else {
                Stop-Process -Id $BackendProcess.Id -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

if (-not $Mode) {
    Write-Host ""
    Write-Host "=== AI Knowledge Platform — Development Launcher ===" -ForegroundColor Cyan
    Write-Host "  [1] Docker Compose (Full Stack: PostgreSQL + pgvector, Backend, Frontend Nginx)"
    Write-Host "  [2] Local Development (Backend :8000 via .venv + Frontend :5173 via Vite)"
    Write-Host ""
    $Selection = Read-Host "Select mode (1 or 2)"
    switch ($Selection.Trim()) {
        "1" { $Mode = "docker" }
        "2" { $Mode = "local" }
        default {
            Write-Host "[ERROR] Invalid selection '$Selection'. Choose 1 or 2 (or pass -Mode docker|local)." -ForegroundColor Red
            exit 1
        }
    }
}

if ($Mode -eq "docker") {
    Start-DockerMode
} else {
    Start-LocalMode
}
