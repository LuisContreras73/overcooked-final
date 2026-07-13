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

Write-Host "[3/3] Verificando que el agente carga sus pesos..." -ForegroundColor Cyan
& .venv\Scripts\python.exe -c "import sys; sys.path.insert(0, '.'); import numpy as np; from policies.student_agent import StudentAgent; a = StudentAgent({}); a.reset(); print('OK: StudentAgent decide ->', a.act(np.zeros(96, dtype=np.float32)))"
if ($LASTEXITCODE -ne 0) { Write-Host "Fallo la verificacion (ver arriba)." -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "Listo. Comandos utiles (ver README.md):" -ForegroundColor Green
Write-Host "  .venv\Scripts\python.exe -m src.evaluate_competition --config configs/competition.yaml --scenario 1"
Write-Host "  .venv\Scripts\python.exe -m src.evaluate_competition --config configs/competition.yaml --scenario 1 --render"
