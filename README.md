# Overcooked-AI — Agente Final

Agente autónomo para la competencia de Overcooked-AI (Proyecto Final de Deep Learning).
El agente es una red neuronal entrenada por **Imitation Learning (Behavioral Cloning)**
con una capa de reglas de seguridad; corre en **numpy puro** (no necesita torch ni GPU
para jugar) y decide en **menos de 3 ms por acción**.

## 1. Instalación (una sola vez)

Solo hace falta **git** y [uv](https://docs.astral.sh/uv/). En Windows (PowerShell):

```powershell
git clone https://github.com/LuisContreras73/overcooked-final.git
cd overcooked-final
.\setup.ps1
```

En Linux/Mac: `bash setup.sh`

Si PowerShell bloquea el script: `powershell -ExecutionPolicy Bypass -File setup.ps1`.
Si no tienes uv: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (y reabre la terminal).

Esto crea `.venv` con Python 3.10 e instala las dependencias exactas
(`overcooked-ai`, `numpy<2`, etc.). **No uses tu Python global** (3.13+ no es compatible con `numpy<2`).

> Al correr cualquier comando verás el aviso "Gym has been unmaintained..." y líneas
> "Computing MotionPlanner..." — son **normales e inofensivas**, no indican error.

## 2. El agente que se entrega

- **`policies/student_agent.py`** — la clase `StudentAgent` (formato de la plantilla del
  curso: `__init__(config)`, `reset()`, `act(obs) -> int` con acciones 0-5).
- **`models/bc_policy.npz`** — los pesos del modelo. La clase los encuentra automáticamente
  (busca `bc_policy.npz` junto al `.py` o en `models/`).

## 3. Cómo se ejecuta en la evaluación

El profesor evalúa con un YAML como este (solo cambia el bloque `environment` según
el layout que revele). El agente va en el asiento que corresponda con `type: python_class`:

```yaml
environment:
  layout_name: null
  layout_file: configs/layouts/scenario_4.layout   # el layout del profesor
  horizon: 400                                       # el horizon que indique
  old_dynamics: true
policies:
  agent_0:
    type: python_class
    path: policies/student_agent.py
    class_name: StudentAgent
    max_action_time_ms: 100
    invalid_action: stay
    timeout_action: stay
  agent_1:
    type: builtin
    name: greedy_full_task     # o el compañero de esa ronda
observation:
  type: featurized
  include_agent_index: true
```

Se corre con:

```powershell
.venv\Scripts\python.exe -m src.run_game --config configs\evaluate.yaml
```

## 4. Probar con un layout NUEVO que mande el profesor

1. Copia el archivo `.layout` que envíe a `configs\layouts\` (ej. `scenario_5.layout`).
2. Valida que carga y precalcula los planners:
   ```powershell
   .venv\Scripts\python.exe tools\check_layouts.py --only scenario_5
   ```
3. Prueba al agente en ese layout contra varios compañeros:
   ```powershell
   .venv\Scripts\python.exe tools\evaluate_matrix.py --weights models\bc_policy.npz --layouts scenario_5 --partners greedy random_motion --seeds 3 --horizon 400
   ```
   Reporta sopas promedio, el score estilo competencia y la latencia por acción.

## 5. Ver jugar al agente (ventana)

```powershell
.venv\Scripts\python.exe -m src.run_game --config configs\play.yaml
```

## 6. Empaquetar la entrega (clase + pesos)

```powershell
.venv\Scripts\python.exe tools\package_agent.py --weights models\bc_policy.npz --name agente_final
```

Crea `delivery\agente\agente_final\` con `student_agent.py` + `bc_policy.npz` + un LEEME,
y **verifica el paquete de forma aislada** (simula la máquina de evaluación).

## Estructura

- `src/`, `policies/` — runner del curso y agentes.
- `configs/` — YAMLs de ejecución; `configs/layouts/` — escenarios `.layout`.
- `models/bc_policy.npz` — el modelo entrenado.
- `tools/` — verificar (`verify_setup.py`, `check_layouts.py`), probar (`evaluate_matrix.py`)
  y empaquetar (`package_agent.py`).
