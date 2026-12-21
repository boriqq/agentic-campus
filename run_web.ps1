param(
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"

if (Test-Path $VenvActivate) {
    . $VenvActivate
}

$env:HF_HOME = Join-Path $ProjectRoot "storage\hf_cache"
$env:USE_HUB_KERNELS = "0"
$env:PYTHONUTF8 = "1"

if ($Dev) {
    Write-Host "Menjalankan Agentic Campus (Mode Pengembangan: FastAPI :8000 + Vite HMR :5173)..." -ForegroundColor Green
    $apiProc = Start-Process -FilePath $VenvPython `
        -ArgumentList "-m", "uvicorn", "api.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory $ProjectRoot `
        -PassThru

    try {
        Set-Location (Join-Path $ProjectRoot "frontend")
        Write-Host "Frontend HMR tersedia di: http://localhost:5173" -ForegroundColor Cyan
        Write-Host "FastAPI Docs tersedia di: http://localhost:8000/docs" -ForegroundColor Cyan
        npm run dev
    }
    finally {
        if ($apiProc -and -not $apiProc.HasExited) {
            Write-Host "Menghentikan backend FastAPI..." -ForegroundColor Yellow
            Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
else {
    $DistIndex = Join-Path $ProjectRoot "frontend\dist\index.html"
    if (-not (Test-Path $DistIndex)) {
        Write-Host "Build produksi frontend/dist belum ditemukan. Membangun frontend React..." -ForegroundColor Yellow
        Push-Location (Join-Path $ProjectRoot "frontend")
        try {
            npm run build
        }
        finally {
            Pop-Location
        }
    }

    Write-Host "Menjalankan Agentic Campus (Mode Produksi Satu Port): http://localhost:8000" -ForegroundColor Green
    & $VenvPython -m uvicorn api.main:app --host 127.0.0.1 --port 8000
}
