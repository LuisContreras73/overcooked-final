"""Verifica que todos los layouts (oficiales y custom) cargan y son jugables.

Corre una partida corta con dos bots en cada layout y construye la observacion
featurized (la misma que usa el recorder). Ademas de detectar layouts rotos,
esto pre-calcula y cachea los planners de movimiento, para que la primera
grabacion humana no se quede congelada calculandolos.

Uso:
    .venv\\Scripts\\python.exe tools/check_layouts.py
    .venv\\Scripts\\python.exe tools/check_layouts.py --only open_arena --steps 60
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OFFICIAL_LAYOUTS = [
    "asymmetric_advantages",
    "coordination_ring",
    "counter_circuit",
    "cramped_room",
    "forced_coordination",
    "large_room",
    "simple_o",
    "simple_tomato",
    "small_corridor",
    "soup_coordination",
    "tutorial_0",
    "tutorial_1",
    "tutorial_2",
    "tutorial_3",
]

REQUIRED_TILES = {"P": "olla", "D": "platos", "S": "entrega", "1": "jugador 1", "2": "jugador 2"}


def build_run_config(env_cfg: dict, steps: int) -> dict:
    return {
        "seed": 0,
        "mode": "debug",
        "environment": {**env_cfg, "horizon": steps, "old_dynamics": True},
        "policies": {
            "agent_0": {"type": "builtin", "name": "greedy_full_task", "ingredient": "onion"},
            "agent_1": {"type": "builtin", "name": "random_motion"},
        },
        "execution": {"num_episodes": 1, "episode_seeds": [0]},
        "observation": {"type": "featurized", "include_agent_index": True},
        "rendering": {"mode": "none"},
        "logging": {
            "output_dir": "outputs/check_layouts",
            "save_step_log": False,
            "save_episode_summary": False,
            "save_trajectory_pickle": False,
        },
    }


def check_grid_tiles(layout_file: Path) -> list[str]:
    """Chequeos estaticos sobre el archivo .layout (solo custom)."""
    from src.environment import load_custom_layout_dict

    problems = []
    layout_dict = load_custom_layout_dict(layout_file)
    grid = str(layout_dict.get("grid", ""))
    for tile, desc in REQUIRED_TILES.items():
        if tile not in grid:
            problems.append(f"falta tile '{tile}' ({desc})")
    if "O" not in grid and "T" not in grid:
        problems.append("falta dispensador de ingredientes ('O' u 'T')")
    return problems


def check_feature_reachability(env) -> list[str]:
    """Verifica que cada feature (ollas, platos, entrega, ingredientes) tenga al
    menos una celda caminable adyacente ALCANZABLE desde los spawns. Detecta
    layouts irresolubles (p.ej. una entrega rodeada de counters)."""
    from collections import deque

    mdp = env.mdp
    valid = set(mdp.get_valid_player_positions())
    starts = [tuple(p) for p in mdp.start_player_positions]

    reachable: set[tuple[int, int]] = set()
    queue = deque(starts)
    while queue:
        pos = queue.popleft()
        if pos in reachable or pos not in valid:
            continue
        reachable.add(pos)
        x, y = pos
        queue.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])

    features = {
        "olla": mdp.get_pot_locations(),
        "platos": mdp.get_dish_dispenser_locations(),
        "entrega": mdp.get_serving_locations(),
        "cebollas": mdp.get_onion_dispenser_locations(),
        "tomates": mdp.get_tomato_dispenser_locations(),
    }
    problems = []
    for feat_name, positions in features.items():
        for pos in positions:
            x, y = pos
            neighbors = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            if not any(n in reachable for n in neighbors):
                problems.append(f"{feat_name} en {pos} es INALCANZABLE para los jugadores")
    return problems


def check_layout(name: str, env_cfg: dict, steps: int) -> dict:
    from src.environment import build_env
    from src.observations import ObservationBuilder
    from src.runner import run_from_config

    result = {"name": name, "ok": False, "obs_dim": None, "return": None, "error": None, "seconds": 0.0}
    start = time.time()
    try:
        reach_env = build_env({**env_cfg, "horizon": steps, "old_dynamics": True})
        reach_problems = check_feature_reachability(reach_env)
        if reach_problems:
            result["error"] = "; ".join(reach_problems)
            result["seconds"] = time.time() - start
            return result

        run_result = run_from_config(build_run_config(env_cfg, steps))
        result["return"] = run_result["returns_sparse"][0] if run_result["returns_sparse"] else 0.0

        # La observacion featurized es la que se guarda en el dataset: hay que
        # construirla al menos una vez (esto tambien cachea el planner).
        env = build_env({**env_cfg, "horizon": steps, "old_dynamics": True})
        obs_builder = ObservationBuilder(env, {"type": "featurized", "include_agent_index": True})
        obs = obs_builder(env.state, 0)["obs"]
        result["obs_dim"] = int(obs.shape[0])
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if "--debug" in sys.argv:
            traceback.print_exc()
    result["seconds"] = time.time() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40, help="timesteps de la partida de prueba")
    parser.add_argument("--only", type=str, default=None, help="revisar solo el layout con este nombre")
    parser.add_argument("--debug", action="store_true", help="mostrar traceback completo de errores")
    args = parser.parse_args()

    layouts: list[tuple[str, dict, Path | None]] = []
    for name in OFFICIAL_LAYOUTS:
        layouts.append((name, {"layout_name": name, "layout_file": None}, None))
    for layout_file in sorted((REPO_ROOT / "configs" / "layouts").glob("*.layout")):
        layouts.append((layout_file.stem, {"layout_name": None, "layout_file": str(layout_file)}, layout_file))

    if args.only:
        layouts = [item for item in layouts if item[0] == args.only]
        if not layouts:
            print(f"No se encontro el layout '{args.only}'")
            return 1

    print(f"Revisando {len(layouts)} layouts ({args.steps} steps c/u)...\n")
    failures = []
    for name, env_cfg, layout_file in layouts:
        static_problems = check_grid_tiles(layout_file) if layout_file else []
        if static_problems:
            print(f"  FAIL  {name:<24} {'; '.join(static_problems)}")
            failures.append(name)
            continue

        result = check_layout(name, env_cfg, args.steps)
        if result["ok"]:
            kind = "custom " if layout_file else "oficial"
            print(
                f"  OK    {name:<24} [{kind}] obs_dim={result['obs_dim']:<3} "
                f"return={result['return']:<6.1f} ({result['seconds']:.1f}s)"
            )
        else:
            print(f"  FAIL  {name:<24} {result['error']}")
            failures.append(name)

    print()
    if failures:
        print(f"FALLARON {len(failures)} layouts: {', '.join(failures)}")
        return 1
    print(f"Todos los layouts OK ({len(layouts)}). Planners cacheados, listo para grabar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
