# Launcher cepat Aplikasi Demo Streamlit — Agentic Campus (UIN SGD Bandung)
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Test-Path ".\.venv\Scripts\Activate.ps1")) {
    Write-Error "Virtual environment .venv tidak ditemukan. Buat venv dan install requirements.txt terlebih dahulu."
    exit 1
}

& ".\.venv\Scripts\Activate.ps1"

$env:HF_HOME = Join-Path $ProjectRoot "storage\hf_cache"
$env:USE_HUB_KERNELS = "0"

Write-Host "Menjalankan Agentic Campus Streamlit App (UIN SGD Bandung)..." -ForegroundColor Green
streamlit run app/streamlit_app.py
