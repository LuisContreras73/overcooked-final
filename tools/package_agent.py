"""Arma la carpeta de ENTREGA DEL AGENTE para la competencia y la verifica.

Formato confirmado por el profesor: una clase como la plantilla (StudentAgent
con __init__/reset/act) + el archivo de pesos. Este script:

  1. copia policies/student_agent.py y los pesos (renombrados a bc_policy.npz,
     el nombre que la clase busca junto al .py) a delivery/agente/<nombre>/,
  2. VERIFICA el paquete fuera del repo: lo copia a una carpeta temporal
     aislada, importa la clase desde ahi (igual que hace el policy_loader del
     profesor), la instancia SIN config, y le pide 200 acciones midiendo
     latencia — simula lo que pasara en la maquina de evaluacion,
  3. escribe un LEEME con el snippet YAML exacto para el harness.

Uso:
    .venv\\Scripts\\python.exe tools/package_agent.py --weights models/bc_v0.npz --name agente_v0
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def verify_bundle(bundle_dir: Path) -> bool:
    """Carga la clase desde una copia AISLADA del bundle y la ejercita."""
    ok = True
    with tempfile.TemporaryDirectory(prefix="agent_verify_") as tmp:
        tmp_dir = Path(tmp)
        for f in bundle_dir.iterdir():
            shutil.copy2(f, tmp_dir / f.name)

        agent_file = tmp_dir / "student_agent.py"
        spec = importlib.util.spec_from_file_location("delivered_student_agent", agent_file)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            cls = module.StudentAgent
        except Exception as exc:
            print(f"  FAIL: no se pudo importar la clase desde el bundle aislado: {exc}")
            return False

        try:
            t0 = time.perf_counter()
            agent = cls({})  # sin weights_path: debe encontrar bc_policy.npz junto al .py
            init_ms = 1000 * (time.perf_counter() - t0)
            print(f"  OK  : instanciado sin config (init {init_ms:.0f} ms, incluye warm-up)")
        except Exception as exc:
            print(f"  FAIL: no se pudo instanciar sin config: {exc}")
            return False

        in_dim = int(agent.meta["in_dim"])
        rng = np.random.default_rng(0)
        latencies = []
        actions_seen = set()
        try:
            agent.reset()
            for i in range(200):
                obs_vec = rng.normal(size=in_dim).astype(np.float32)
                obs = {"obs": obs_vec, "agent_index": i % 2} if i % 2 else obs_vec
                t0 = time.perf_counter()
                action = agent.act(obs)
                latencies.append(1000 * (time.perf_counter() - t0))
                if not isinstance(action, int) or not (0 <= action <= 5):
                    print(f"  FAIL: accion invalida devuelta: {action!r}")
                    return False
                actions_seen.add(action)
            agent.reset()
        except Exception as exc:
            print(f"  FAIL: error ejecutando act(): {type(exc).__name__}: {exc}")
            return False

        p99 = float(np.percentile(latencies, 99))
        print(f"  OK  : 200 acciones (dict y array), todas en [0,5]; acciones distintas: {sorted(actions_seen)}")
        print(f"  OK  : latencia p99 {p99:.2f} ms / max {max(latencies):.2f} ms (limite 100 ms)")
        if p99 > 20:
            print("  AVISO: p99 > 20 ms, revisar antes de competir")
            ok = False
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/bc_policy.npz", help="pesos a empaquetar")
    parser.add_argument("--name", default="agente", help="nombre de la carpeta de entrega")
    parser.add_argument("--out", default="delivery/agente")
    args = parser.parse_args()

    weights = REPO_ROOT / args.weights
    agent_src = REPO_ROOT / "policies" / "student_agent.py"
    if not weights.exists():
        print(f"No existe {weights}. Entrena primero con tools/train_bc.py")
        return 1

    bundle_dir = REPO_ROOT / args.out / args.name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    shutil.copy2(agent_src, bundle_dir / "student_agent.py")
    shutil.copy2(weights, bundle_dir / "bc_policy.npz")

    leeme = f"""ENTREGA DEL AGENTE - Overcooked-AI

Archivos:
  student_agent.py  -> clase StudentAgent (formato de la plantilla del curso:
                       __init__(config), reset(), act(obs) -> int en 0..5)
  bc_policy.npz     -> pesos del modelo (numpy puro; NO requiere torch ni GPU)

Los dos archivos deben quedar EN LA MISMA CARPETA (la clase busca
bc_policy.npz junto al .py automaticamente, sin configuracion extra).

Configuracion en el YAML del runner del curso:

    policies:
      agent_1:
        type: python_class
        path: <ruta>/student_agent.py
        class_name: StudentAgent
        max_action_time_ms: 100
        invalid_action: stay
        timeout_action: stay

Dependencias de inferencia: solo numpy (>=1.20). Latencia por accion < 2 ms en CPU.
"""
    (bundle_dir / "LEEME.txt").write_text(leeme, encoding="utf-8")

    print(f"Bundle creado en {bundle_dir.relative_to(REPO_ROOT)}")
    print("Verificando el bundle en una carpeta temporal aislada (simula el harness del profesor):")
    ok = verify_bundle(bundle_dir)
    print("\nVEREDICTO:", "LISTO PARA ENTREGAR" if ok else "REVISAR PROBLEMAS ARRIBA")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
