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

echo "[3/3] Verificando que el agente carga sus pesos..."
.venv/bin/python -c "import sys; sys.path.insert(0, '.'); import numpy as np; from policies.student_agent import StudentAgent; a = StudentAgent({}); a.reset(); print('OK: StudentAgent decide ->', a.act(np.zeros(96, dtype=np.float32)))"

echo ""
echo "Listo. Comandos útiles (ver README.md):"
echo "  .venv/bin/python -m src.evaluate_competition --config configs/competition.yaml --scenario 1"
echo "  .venv/bin/python -m src.evaluate_competition --config configs/competition.yaml --scenario 1 --render"
