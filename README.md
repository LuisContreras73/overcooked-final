# Overcooked-AI — Agente Final

Agente autónomo para la competencia de Overcooked-AI (Proyecto Final de Deep Learning).
El agente es una red neuronal entrenada por **Imitation Learning (Behavioral Cloning)**
con una capa de reglas de seguridad. Corre en **numpy puro** (no necesita torch ni GPU
para jugar) y decide en **menos de 3 ms por acción**.

## 1. Instalación

Requiere **git** y [uv](https://docs.astral.sh/uv/). En Windows (PowerShell):

```powershell
git clone https://github.com/LuisContreras73/overcooked-final.git
cd overcooked-final
.\setup.ps1
```

En Linux/Mac: `bash setup.sh`

Si PowerShell bloquea el script: `powershell -ExecutionPolicy Bypass -File setup.ps1`.
Si no tienes uv: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (y reabre la terminal).

Esto crea `.venv` con Python 3.10 e instala las dependencias exactas
(`overcooked-ai`, `numpy<2`, etc.). **No usar el Python global** (3.13+ no es compatible con `numpy<2`).

> El aviso "Gym has been unmaintained..." y las líneas "Computing MotionPlanner..."
> son normales e inofensivos.

## 2. El agente (código + pesos)

- **`policies/student_agent.py`** — la clase `StudentAgent` (`__init__(config)`, `reset()`,
  `act(obs) -> int` en {0..5}).
- **`models/bc_policy.npz`** — los pesos del modelo. La clase los encuentra automáticamente.

La submission está declarada en **`configs/competition.yaml`**:

```yaml
submissions:
  - name: grupo_XX          # cambiar por el nombre del grupo
    path: policies/student_agent.py
    class_name: StudentAgent
```

## 3. Ejecución (evaluador oficial)

```powershell
# Un escenario (1..4):
python -m src.evaluate_competition --config configs/competition.yaml --scenario 1

# Con renderización (ventana):
python -m src.evaluate_competition --config configs/competition.yaml --scenario 1 --render

# Todos los escenarios habilitados:
python -m src.evaluate_competition --config configs/competition.yaml --all-scenarios
```

(En Windows anteponer `.venv\Scripts\python.exe -m ...`; en Linux/Mac `.venv/bin/python -m ...`.)

Imprime el score oficial por escenario:
`Score = 10000·sopas + 10·(horizon − t_última) + (horizon − t_primera) − penalización`.

## 4. Estructura

- `src/` — evaluador y runner del curso (`evaluate_competition`, `scoring`, ...).
- `policies/` — `student_agent.py` (nuestro agente) y los agentes base del curso.
- `configs/` — `competition.yaml` (submission + escenarios) y `configs/layouts/`.
- `models/bc_policy.npz` — pesos entrenados.
- `tests/` — pruebas del scoring y los wrappers.
