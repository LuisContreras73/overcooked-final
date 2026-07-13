#!/usr/bin/env bash
# Setup del entorno para Linux/Mac.
# Uso:  bash setup.sh
# Requiere uv (https://docs.astral.sh/uv/). Si no lo tienes:
#   curl -LsSf https://astral.sh/uv/install.sh | sh
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: no se encontró 'uv'. Instálalo con:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo "[1/3] Creando entorno virtual con Python 3.10..."
uv venv .venv --python 3.10

echo "[2/3] Instalando dependencias..."
uv pip install --python .venv/bin/python -r requirements.txt

echo "[3/3] Verificando instalación (tools/verify_setup.py)..."
.venv/bin/python tools/verify_setup.py

echo ""
echo "Listo. Comandos útiles (ver README.md):"
echo "  .venv/bin/python -m src.run_game --config configs/play.yaml       # ver el juego"
echo "  .venv/bin/python -m src.run_game --config configs/evaluate.yaml   # nuestro agente en evaluación"
echo "  .venv/bin/python tools/evaluate_matrix.py --layouts scenario_4 --partners greedy random_motion --seeds 3 --horizon 400"
