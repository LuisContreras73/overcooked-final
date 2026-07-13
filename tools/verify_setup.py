"""Doctor del entorno: verifica que la instalacion y el AGENTE funcionan aqui.

Corre esto despues de setup.ps1 / setup.sh (o cuando algo falle). No necesita
internet ni ventana.

Uso:
    .venv\\Scripts\\python.exe tools/verify_setup.py
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, label: str, detail: str = ""):
    RESULTS.append((ok, label))
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" - {detail}" if detail else ""))
    return ok


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()

    print("=" * 70)
    print("VERIFICACION DEL ENTORNO Y DEL AGENTE - Overcooked-AI")
    print("=" * 70)

    # ---- 1. Python ---------------------------------------------------------
    print("\n1. Interprete de Python")
    ver = sys.version_info
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    check(ver.major == 3 and ver.minor in (10, 11, 12),
          f"Python {platform.python_version()} (se espera 3.10-3.12)",
          "" if ver.minor in (10, 11, 12) else "usa .venv\\Scripts\\python.exe, no tu Python global")
    check(in_venv, "Corriendo dentro del .venv" if in_venv else "NO estas en el .venv",
          "" if in_venv else "invoca con .venv\\Scripts\\python.exe tools/verify_setup.py")

    # ---- 2. Dependencias ---------------------------------------------------
    print("\n2. Dependencias")
    deps_ok = True
    for module, label in [("numpy", "numpy"), ("pygame", "pygame"), ("yaml", "PyYAML"),
                          ("scipy", "scipy"), ("PIL", "Pillow"), ("imageio", "imageio"),
                          ("overcooked_ai_py", "overcooked-ai")]:
        try:
            importlib.import_module(module)
            check(True, f"import {label}")
        except Exception as exc:
            deps_ok = check(False, f"import {label}", f"{type(exc).__name__}: {exc}") and deps_ok
    if deps_ok:
        import numpy
        check(int(numpy.__version__.split(".")[0]) < 2, f"numpy {numpy.__version__} es < 2")
    if not deps_ok:
        print("\nHay dependencias rotas: corre setup.ps1 (Windows) o setup.sh (Linux/Mac) y repite.")
        return summary()

    # ---- 3. Codigo del proyecto -------------------------------------------
    print("\n3. Codigo del proyecto")
    try:
        from src.environment import build_env
        from src.observations import ObservationBuilder
        from src.runner import run_from_config
        check(True, "src/ importa correctamente")
    except Exception as exc:
        check(False, "src/ importa correctamente", f"{type(exc).__name__}: {exc}")
        return summary()

    # ---- 4. El AGENTE carga sus pesos y decide -----------------------------
    print("\n4. Agente (StudentAgent + pesos)")
    import numpy as np
    try:
        from policies.student_agent import StudentAgent
        agent = StudentAgent({})
        agent.reset()
        actions = {agent.act(np.zeros(96, dtype=np.float32)) for _ in range(20)}
        ok = all(isinstance(a, int) and 0 <= a <= 5 for a in actions)
        check(ok, f"StudentAgent carga bc_policy.npz y decide (acciones vistas: {sorted(actions)})")
    except Exception as exc:
        check(False, "StudentAgent carga y decide", f"{type(exc).__name__}: {exc}")

    # ---- 5. Rollout headless end-to-end ------------------------------------
    print("\n5. Partida de prueba headless (nuestro agente vs greedy)")
    try:
        result = run_from_config({
            "seed": 0,
            "environment": {"layout_name": "cramped_room", "horizon": 60, "old_dynamics": True},
            "policies": {
                "agent_0": {"type": "python_class", "path": str(REPO_ROOT / "policies" / "student_agent.py"),
                            "class_name": "StudentAgent"},
                "agent_1": {"type": "builtin", "name": "greedy_full_task"},
            },
            "execution": {"num_episodes": 1, "episode_seeds": [0]},
            "observation": {"type": "featurized", "include_agent_index": True},
            "rendering": {"mode": "none"},
            "logging": {"output_dir": "outputs/verify_setup", "save_step_log": False,
                        "save_episode_summary": False, "save_trajectory_pickle": False},
        })
        check(result["num_rollouts"] == 1, "el runner completo funciona con nuestro agente")
    except Exception as exc:
        check(False, "el runner completo funciona", f"{type(exc).__name__}: {exc}")

    return summary()


def summary() -> int:
    failed = [label for ok, label in RESULTS if not ok]
    print("\n" + "=" * 70)
    if failed:
        print(f"RESULTADO: {len(failed)} problema(s):")
        for label in failed:
            print(f"  - {label}")
        print("\nSolucion tipica: corre setup.ps1 (Windows) o setup.sh (Linux/Mac) y repite.")
        return 1
    print(f"RESULTADO: TODO OK ({len(RESULTS)} chequeos). El agente esta listo.")
    print("Siguiente: .venv\\Scripts\\python.exe -m src.run_game --config configs/evaluate.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
