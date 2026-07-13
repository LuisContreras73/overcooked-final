# Setup del entorno para Windows (PowerShell).
# Uso:  .\setup.ps1
# Requiere uv (https://docs.astral.sh/uv/). Si no lo tienes:
#   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: no se encontro 'uv'. Instalalo con:" -ForegroundColor Red
    Write-Host '  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}

Write-Host "[1/3] Creando entorno virtual con Python 3.10..." -ForegroundColor Cyan
uv venv .venv --python 3.10

Write-Host "[2/3] Instalando dependencias..." -ForegroundColor Cyan
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

Write-Host "[3/3] Verificando instalacion (tools/verify_setup.py)..." -ForegroundColor Cyan
& .venv\Scripts\python.exe tools/verify_setup.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "La verificacion encontro problemas (ver arriba)." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Listo. Comandos utiles (ver README.md):" -ForegroundColor Green
Write-Host "  .venv\Scripts\python.exe -m src.run_game --config configs/play.yaml       # ver el juego"
Write-Host "  .venv\Scripts\python.exe -m src.run_game --config configs/evaluate.yaml   # nuestro agente en evaluacion"
Write-Host "  .venv\Scripts\python.exe tools/evaluate_matrix.py --layouts scenario_4 --partners greedy random_motion --seeds 3 --horizon 400"
