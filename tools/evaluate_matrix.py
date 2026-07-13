"""Matriz de evaluacion: nuestro agente x partners x layouts, con el score
EXACTO de la competencia.

    Score = 10000*sopas + 10*(horizon - t_ultima_sopa) + (horizon - t_primera_sopa)
    (0 si no se entrega ninguna sopa; penalizacion aparte por timeouts)

Partners simulados (los de los escenarios 1-4):
    greedy            -> S1
    greedy_sticky     -> S2 (sticky 0.3)
    greedy_caos       -> S3 (sticky 0.25 + random 0.25)
    random_motion     -> S4
    stay              -> caso limite (companero inutil e inmovil)

El agente se evalua EN AMBOS ROLES (asiento 0 y 1). Elegir modelos por el
PEOR caso, no por el promedio.

Uso:
    .venv\\Scripts\\python.exe tools/evaluate_matrix.py
    .venv\\Scripts\\python.exe tools/evaluate_matrix.py --weights models/bc_v1.npz --seeds 3
    .venv\\Scripts\\python.exe tools/evaluate_matrix.py --layouts cramped_room narrow_corridor
    .venv\\Scripts\\python.exe tools/evaluate_matrix.py --layouts-file configs/holdout_layouts.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from overcooked_ai_py.agents.agent import AgentPair  # noqa: E402

from src.environment import build_env  # noqa: E402
from src.observations import ObservationBuilder  # noqa: E402
from src.policy_loader import build_policy  # noqa: E402
from src.runner import set_global_seed  # noqa: E402

PARTNERS = {
    "greedy": {},
    "greedy_sticky": {"sticky_action_prob": 0.3},
    "greedy_caos": {"sticky_action_prob": 0.25, "random_action_prob": 0.25},
    "random_motion": {"name": "random_motion"},
    "stay": {"name": "stay"},
}

DEFAULT_LAYOUTS = [
    "cramped_room",          # S1 probable
    "coordination_ring",     # anillo con cuello de botella
    "small_corridor",        # pasillo hostil (S3 probable)
    "large_room",            # abierto (S4 probable)
    "prof_cramped_v2",       # custom estilo profesor
    "narrow_corridor",       # SIN datos de bot -> holdout real
]

# Atajo: --layouts official evalua los 14 oficiales del curso.
OFFICIAL_LAYOUTS = [
    "asymmetric_advantages", "coordination_ring", "counter_circuit",
    "cramped_room", "forced_coordination", "large_room", "simple_o",
    "simple_tomato", "small_corridor", "soup_coordination",
    "tutorial_0", "tutorial_1", "tutorial_2", "tutorial_3",
]


def partner_config(preset: dict, seed: int, default_ingredient: str = "onion") -> dict:
    # Partner "rival": otro agente BC (p.ej. proxy entrenado con datos de otro
    # grupo) para simular los escenarios 5-6 de la competencia.
    if "python_class_weights" in preset:
        return {
            "type": "python_class",
            "path": str(REPO_ROOT / "policies" / "student_agent.py"),
            "class_name": "StudentAgent",
            "name": "rival_bc",
            "config": {"weights_path": preset["python_class_weights"]},
            "max_action_time_ms": 100,
            "invalid_action": "stay",
            "timeout_action": "stay",
        }
    cfg = {
        "type": "builtin",
        "name": preset.get("name", "greedy_full_task"),
        "ingredient": preset.get("ingredient", default_ingredient),
        "avoid_teammate": True,
        "seed": seed,
        "random_action_prob": preset.get("random_action_prob", 0.0),
        "sticky_action_prob": preset.get("sticky_action_prob", 0.0),
        "max_action_time_ms": 100,
        "invalid_action": "stay",
        "timeout_action": "stay",
    }
    return cfg


def load_layouts_file(path: str) -> list[str]:
    """Lee un YAML con lista 'scenarios' (formato configs/session_plan_*.yaml).

    Cada escenario aporta un layout via 'layout_name' o 'layout_file' (se usa
    el stem; rollout() resuelve configs/layouts/<stem>.layout). Devuelve la
    lista de layouts sin duplicados, en orden.
    """
    import yaml

    yaml_path = Path(path)
    if not yaml_path.exists():
        yaml_path = REPO_ROOT / path
    if not yaml_path.exists():
        raise SystemExit(f"--layouts-file: no existe {path}")
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise SystemExit(f"--layouts-file: {yaml_path} no tiene una lista 'scenarios'")

    layouts: list[str] = []
    for i, sc in enumerate(scenarios):
        if isinstance(sc, str):
            name = sc
        elif isinstance(sc, dict) and sc.get("layout_name"):
            name = str(sc["layout_name"])
        elif isinstance(sc, dict) and sc.get("layout_file"):
            name = Path(str(sc["layout_file"])).stem
        else:
            raise SystemExit(f"--layouts-file: escenario #{i + 1} sin layout_name/layout_file: {sc!r}")
        if name not in layouts:
            layouts.append(name)
    return layouts


def auto_partner_ingredient(mdp) -> str:
    """Ingrediente AUTO para el partner greedy segun el layout.

    'onion' salvo que la cebolla sea INUTIL en este mapa, en cuyo caso (si hay
    dispensador de tomate) devuelve 'tomato'. La cebolla es inutil si:
      - no hay dispensador de cebolla (greedy se queda estatua), o
      - ninguna orden del layout acepta cebolla (p.ej. simple_tomato SI tiene
        dispensador de cebolla pero solo paga sopa de 3 tomates: greedy con
        onion envenena la olla y la celda sale 0 por el partner, no por
        nuestro agente).
    """
    has_onion = bool(mdp.get_onion_dispenser_locations())
    has_tomato = bool(mdp.get_tomato_dispenser_locations())
    order_ingredients: set[str] = set()
    for order in getattr(mdp, "start_all_orders", None) or []:
        ings = order.get("ingredients", []) if isinstance(order, dict) else list(order.ingredients)
        order_ingredients.update(str(i) for i in ings)
    onion_useful = has_onion and (not order_ingredients or "onion" in order_ingredients)
    if not onion_useful and has_tomato:
        return "tomato"
    return "onion"


def rollout(layout: str, partner_preset: dict, agent_cfg: dict, agent_seat: int, seed: int, horizon: int) -> dict:
    layout_file = REPO_ROOT / "configs" / "layouts" / f"{layout}.layout"
    env_cfg = {
        "layout_name": None if layout_file.exists() else layout,
        "layout_file": str(layout_file) if layout_file.exists() else None,
        "horizon": horizon,
        "old_dynamics": True,
    }
    set_global_seed(seed)
    env = build_env(env_cfg)
    obs_builder = ObservationBuilder(env, {"type": "featurized", "include_agent_index": True})

    # Ingrediente AUTO para el partner (ver auto_partner_ingredient). Nuestro
    # agente NO cambia; un preset con "ingredient" explicito tampoco.
    partner_ingredient = auto_partner_ingredient(env.mdp)

    student = build_policy({**agent_cfg, "seed": seed}, env, obs_builder, seed=seed)
    partner = build_policy(
        partner_config(partner_preset, seed + 500, default_ingredient=partner_ingredient),
        env, obs_builder, seed=seed + 500,
    )
    agents = [None, None]
    agents[agent_seat] = student
    agents[1 - agent_seat] = partner

    pair = AgentPair(*agents)
    env.reset(regen_mdp=False)
    pair.reset()
    pair.set_mdp(env.mdp)

    soup_times: list[int] = []
    elapsed: list[float] = []
    done = False
    while not done:
        state = env.state
        joint = pair.joint_action(state)
        actions, infos = zip(*joint)
        agent_info = infos[agent_seat] or {}
        if "elapsed_ms" in agent_info:
            elapsed.append(float(agent_info["elapsed_ms"]))
        _, reward, done, _ = env.step(list(actions), list(infos))
        if reward > 0:
            soup_times.append(state.timestep)

    n = len(soup_times)
    if n == 0:
        score = 0.0
    else:
        score = 10000.0 * n + 10.0 * (horizon - soup_times[-1]) + (horizon - soup_times[0])
    return {
        "soups": n,
        "score": score,
        "p99_ms": float(np.percentile(elapsed, 99)) if elapsed else 0.0,
        "max_ms": max(elapsed) if elapsed else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="models/bc_policy.npz")
    parser.add_argument("--temperature", type=float, default=None,
                        help="override; sin flag se usa el default del agente (como en la competencia)")
    parser.add_argument("--layouts", nargs="*", default=None,
                        help="lista de layouts, o 'official' (14 del curso); default: set interno")
    parser.add_argument("--layouts-file", default=None,
                        help="YAML con lista 'scenarios' (formato session_plan_*.yaml); "
                             "se combina con --layouts si ambos se pasan")
    parser.add_argument("--partners", nargs="*", default=list(PARTNERS.keys()))
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--agent-path", default="policies/student_agent.py")
    parser.add_argument("--agent-builtin", default=None,
                        help="evaluar un bot builtin (coach/greedy_human_model/...) en el asiento de nuestro agente")
    parser.add_argument("--stuck-window", type=int, default=None, help="override del vigilante anti-atasco del agente")
    parser.add_argument("--osc-window", type=int, default=None, help="override del detector de oscilacion del agente")
    parser.add_argument("--rival-weights", default=None,
                        help="pesos de un BC rival; agrega el partner 'rival_bc' (simula escenarios 5-6)")
    args = parser.parse_args()

    layouts: list[str] = []
    if args.layouts is not None:
        layouts = list(OFFICIAL_LAYOUTS) if args.layouts == ["official"] else list(args.layouts)
    if args.layouts_file:
        for name in load_layouts_file(args.layouts_file):
            if name not in layouts:
                layouts.append(name)
    args.layouts = layouts or list(DEFAULT_LAYOUTS)

    if args.rival_weights:
        PARTNERS["rival_bc"] = {"python_class_weights": args.rival_weights}
        if "rival_bc" not in args.partners:
            args.partners = list(args.partners) + ["rival_bc"]

    if args.agent_builtin:
        agent_label = f"builtin:{args.agent_builtin}"
        agent_cfg = {
            "type": "builtin",
            "name": args.agent_builtin,
            "ingredient": "onion",
            "avoid_teammate": True,
            "max_action_time_ms": 0,
            "invalid_action": "stay",
            "timeout_action": "stay",
        }
    else:
        agent_label = args.weights
        student_config = {"weights_path": args.weights}
        if args.temperature is not None:
            student_config["temperature"] = args.temperature
        if args.stuck_window is not None:
            student_config["stuck_window"] = args.stuck_window
        if args.osc_window is not None:
            student_config["osc_window"] = args.osc_window
        agent_cfg = {
            "type": "python_class",
            "path": str(REPO_ROOT / args.agent_path),
            "class_name": "StudentAgent",
            "name": "student_bc",
            "config": student_config,
            "max_action_time_ms": 100,
            "invalid_action": "stay",
            "timeout_action": "stay",
        }

    print(f"Matriz: agente {agent_label} | {len(args.layouts)} layouts x {len(args.partners)} partners "
          f"x {args.seeds} seeds x 2 roles")
    print("=" * 96)
    header = f"{'layout':<20} {'partner':<15} {'rol':>3} {'sopas':>12} {'score prom':>12} {'p99 ms':>8}"
    print(header)
    print("-" * 96)

    cells = []
    t0 = time.time()
    for layout in args.layouts:
        for partner_name in args.partners:
            preset = PARTNERS[partner_name]
            for seat in (0, 1):
                results = []
                for s in range(args.seeds):
                    try:
                        results.append(rollout(layout, preset, agent_cfg, seat, 3000 + s, args.horizon))
                    except Exception as exc:
                        print(f"{layout:<20} {partner_name:<15} {seat:>3}  ERROR: {type(exc).__name__}: {exc}")
                        results.append({"soups": 0, "score": 0.0, "p99_ms": 0.0, "max_ms": 0.0})
                soups = [r["soups"] for r in results]
                scores = [r["score"] for r in results]
                p99 = max(r["p99_ms"] for r in results)
                cell = {
                    "layout": layout,
                    "partner": partner_name,
                    "seat": seat,
                    "soups_mean": mean(soups),
                    "soups": soups,
                    "score_mean": mean(scores),
                    "p99_ms": p99,
                }
                cells.append(cell)
                soups_str = "/".join(str(s) for s in soups)
                print(f"{layout:<20} {partner_name:<15} {seat:>3} {soups_str:>12} {cell['score_mean']:>12.0f} {p99:>8.1f}")

    # ---- Agregados ----------------------------------------------------------
    print("=" * 96)
    print(f"{'partner':<15} {'sopas prom':>10} {'score prom':>12} {'PEOR celda (layout/rol)':>40}")
    print("-" * 96)
    for partner_name in args.partners:
        rows = [c for c in cells if c["partner"] == partner_name]
        worst = min(rows, key=lambda c: c["score_mean"])
        print(
            f"{partner_name:<15} {mean(c['soups_mean'] for c in rows):>10.2f} "
            f"{mean(c['score_mean'] for c in rows):>12.0f} "
            f"{worst['layout'] + ' rol ' + str(worst['seat']) + ' (' + str(round(worst['score_mean'])) + ')':>40}"
        )

    zero_cells = [c for c in cells if c["soups_mean"] == 0]
    at_least_one = 100.0 * sum(1 for c in cells if min(c["soups"]) >= 1) / max(len(cells), 1)
    p99_global = max(c["p99_ms"] for c in cells) if cells else 0.0
    print("-" * 96)
    print(f"Celdas con 0 sopas: {len(zero_cells)}/{len(cells)}  |  % celdas con >=1 sopa en TODAS las seeds: {at_least_one:.0f}%")
    print(f"Latencia p99 global del agente: {p99_global:.1f} ms (limite 100 ms; objetivo < 20 ms)")
    if zero_cells:
        print("Celdas en cero:", ", ".join(f"{c['layout']}|{c['partner']}|rol{c['seat']}" for c in zero_cells))
    print(f"({time.time() - t0:.0f}s)")

    out_dir = REPO_ROOT / "outputs" / "matrix"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"agent": agent_label, "cells": cells}, f, indent=2, ensure_ascii=False)
    print(f"Reporte guardado en {out_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
