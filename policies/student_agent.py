"""StudentAgent: Behavioral Cloning en numpy puro + capa de reglas de seguridad.

Agente para la competencia de Overcooked-AI. Red MLP (ensemble) entrenada por
imitation learning sobre la observacion featurized (96 dims por frame, apilado
de 2 frames), servida en numpy puro (sin torch/GPU en inferencia, < 3 ms por
accion). Contrato act(obs) -> int en {0..5}. Sobre la red hay una capa de
reglas de seguridad que evita los modos de fallo tipicos (bucles, atascos,
sopas/platos abandonados):

1. RESCATE PORTA-SOPA (global): si llevamos una sopa, bloquear el INTERACT que
   la dejaria en un counter y, si tras HOLD_GRACE ticks seguimos sin entregar,
   tomar el control y navegar al punto de entrega (greedy por deltas + bits de
   pared + esquivar al partner). Evidencia: 2/5 episodios-cero recogieron una
   sopa VALIDA y la abandonaron en un counter lejano (seed 3002 t=165, seed
   3017 t=76).

2. ANTI-BUCLE DE INTERACT: si posicion y objeto en mano no cambian y emitimos
   (o se nos suprime) INTERACT >= LOOP_FIRE veces, escapar con una maniobra
   sostenida. Evidencia: 3/5 episodios-cero muestran 120-190 INTERACTs inutiles
   (p.ej. seed 3031: 170 ticks empujando un tomate contra una olla llena de
   [O,O,O], ademas bloqueando fisicamente la purga del partner). Excepcion:
   esperar con plato frente a olla cocinando es productivo y no dispara.

1b. VIGILANTE PORTA-PLATO (global): si llevamos un PLATO durante
   DISH_IDLE_FIRE ticks consecutivos y en TODOS esos ticks TODAS las ollas
   existentes estan vacias, sin cocinar y sin sopa lista, el plato solo
   bloquea las manos (el BC no puede recoger ingredientes): girar hacia una
   pared adyacente (bits [42:46]) y soltar el plato con INTERACT en 2 pasos
   (giro si hace falta, interact al mirar la pared). Un intento por racha
   (cooldown DISH_DROP_COOLDOWN ticks) para no ciclar. Se prefieren paredes
   cuyo delta NO coincida con una olla: interact con plato sobre olla vacia
   no hace nada (inocuo, pero desperdicia el intento).

3. GUARDIA ANTI-COCCION-INVALIDA (solo bajo la HUELLA de counter_circuit):
   suprimir el INTERACT que arrancaria la coccion de una olla de un solo
   ingrediente y el deposito que crearia [O,O,O]/[T,T,T] (las recetas de
   counter_circuit son todas mixtas: [O,T], [O,O,T], [O,T,T]). Evidencia: el
   agente inicio cocciones invalidas en 4/5 episodios-cero y en ~60% de 80
   episodios. La guardia se activa SOLO si: hay tomate a la vista Y existen 2
   ollas separadas exactamente 2 celdas en HORIZONTAL (pot0-pot1 delta ==
   (+-2, 0); la resta de deltas relativas cancela nuestra posicion). Esa huella
   es unica de counter_circuit entre los 14 layouts oficiales (tutorial_1/2/3:
   ollas en vertical; simple_tomato/soup_coordination: 1 olla). Por que no una
   regla generica: tutorial_1 (ordenes solo mixtas) y tutorial_2/3 (cualquier
   receta valida) comparten EXACTAMENTE el mismo grid, asi que ninguna huella
   observable distingue "receta pura invalida" de "pura valida"; una
   prohibicion generica colapso simple_tomato/soup_coordination/tutorial_2-3
   en el official-14 (p.ej. tutorial_2|stay 11->0 sopas).

Indices de la obs featurized (96 dims por frame, 2 jugadores, 2 ollas),
verificados empiricamente comparando cada feature contra el estado real del MDP:

    [0:4]   orientacion propia one-hot (orden N,S,E,W = indices de accion 0-3)
    [4:8]   objeto en mano one-hot (onion, soup, dish, tomato)
    [10:12] dx,dy al tomate mas cercano ((0,0) si no existe/lo llevamos)
    [18:20] dx,dy a la entrega (S) mas cercana ((0,0) si inalcanzable)
    [22:32] olla 0: exists, is_empty, is_full, is_cooking, is_ready,
            n_onions, n_tomatoes, cook_time_remaining, dx, dy
    [32:42] olla 1: idem
    [42:46] paredes adyacentes N,S,E,W (1 = celda no caminable)
    [92:94] posicion relativa del partner (dx,dy)
    [94:96] posicion absoluta propia

Configuracion YAML identica a student_agent.py (weights_path, temperature,
stuck_window, osc_window).

Soporte de ENSEMBLE (tools/make_ensemble.py): si el meta_json del npz trae
ensemble_size > 1, se cargan W{i}_m{m}/b{i}_m{m} + mean_m{m}/std_m{m} por
miembro y _forward devuelve el PROMEDIO de los logits (cada miembro con su
propia normalizacion). Con ensemble_size ausente o 1 el comportamiento es
bit-identico al formato clasico (W{i}/b{i} + mean/std).
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

MOVE_ACTIONS = [0, 1, 2, 3]  # N, S, E, W (== indices de Direction.ALL_DIRECTIONS)
STAY, INTERACT = 4, 5

# Vectores unitarios por indice de direccion/accion (x crece a la derecha,
# y crece hacia abajo). Verificado: Action.INDEX_TO_ACTION[:4] == estos.
DIR_VECS = ((0, -1), (0, 1), (1, 0), (-1, 0))

# ---- indices verificados del frame featurized (96 dims) --------------------
IDX_ORIENT = slice(0, 4)
IDX_HELD = slice(4, 8)          # one-hot: onion=0, soup=1, dish=2, tomato=3
HELD_ONION, HELD_SOUP, HELD_DISH, HELD_TOMATO = 0, 1, 2, 3
IDX_TOMATO_DELTA = slice(10, 12)
IDX_SERVING_DELTA = slice(18, 20)
POT_BASE = (22, 32)             # offsets de olla 0 y olla 1
POT_EXISTS, POT_EMPTY, POT_FULL, POT_COOKING, POT_READY = 0, 1, 2, 3, 4
POT_N_ONIONS, POT_N_TOMATOES, POT_COOK_TIME, POT_DX, POT_DY = 5, 6, 7, 8, 9
IDX_WALLS = slice(42, 46)
IDX_PARTNER_REL = slice(92, 94)
FRAME_DIM_EXPECTED = 96

# ---- umbrales de las contramedidas -----------------------------------------
HOLD_GRACE = 10       # ticks llevando sopa antes de tomar el control total
HOLD_GIVE_UP = 80     # tras esto, devolver el control al BC (valvula de escape)
LOOP_FIRE = 8         # interacts inutiles consecutivos para disparar escape
LOOP_ESCAPE_TICKS = 4
LOOP_ESCAPE_MAX = 8   # duracion escalada si reincide rapido
LOOP_REFIRE_WINDOW = 40
GUARD_BUDGET = 20     # ticks maximos de retraso por (olla, composicion)
DISH_IDLE_FIRE = 15   # ticks con plato y ollas muertas antes de soltarlo
DISH_DROP_COOLDOWN = 30  # ticks entre intentos de soltado (1 por racha)


def _resolve_weights_path(config: dict) -> Path:
    """Busca el archivo de pesos, en este orden:

    1. config['weights_path'] o config['model_path'] (el harness de competencia
       inyecta 'model_path'); absoluta, o relativa al cwd, a la carpeta de este
       .py y a la raiz del repo,
    2. 'bc_policy.npz' JUNTO a este archivo .py (formato de entrega),
    3. models/bc_policy.npz relativo a la raiz del repo.
    """
    here = Path(__file__).resolve().parent
    configured = config.get("weights_path") or config.get("model_path")
    if configured:
        p = Path(configured)
        candidates = [p] if p.is_absolute() else [Path.cwd() / p, here / p, here / p.name, REPO_ROOT / p]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        searched = "\n  - ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Pesos '{configured}' no encontrados. Rutas buscadas:\n  - {searched}"
        )

    for candidate in (here / "bc_policy.npz", REPO_ROOT / "models" / "bc_policy.npz"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No se encontro bc_policy.npz (ni junto a student_agent.py ni en models/)."
    )


class StudentAgent:
    def __init__(self, config=None):
        self.config = dict(config or {})
        weights_path = _resolve_weights_path(self.config)

        with np.load(weights_path, allow_pickle=False) as data:
            self.meta = json.loads(str(data["meta_json"]))
            ensemble_size = int(self.meta.get("ensemble_size", 1))
            if ensemble_size > 1:
                # Ensemble (tools/make_ensemble.py): por miembro m se guardan
                # W{i}_m{m}/b{i}_m{m} + mean_m{m}/std_m{m}; cada red conserva
                # SU normalizacion y en _forward se promedian los LOGITS.
                n_lin = self.meta.get("n_linear_members") or [int(self.meta["n_linear"])] * ensemble_size
                self._members = []
                for m in range(ensemble_size):
                    w = [(data[f"W{i}_m{m}"], data[f"b{i}_m{m}"]) for i in range(int(n_lin[m]))]
                    mean = data[f"mean_m{m}"].astype(np.float32)
                    std = data[f"std_m{m}"].astype(np.float32)
                    self._members.append((w, mean, std))
            else:
                self._members = None
                n_linear = int(self.meta["n_linear"])
                self.weights = [(data[f"W{i}"], data[f"b{i}"]) for i in range(n_linear)]
                self.mean = data["mean"].astype(np.float32)
                self.std = data["std"].astype(np.float32)

        self.in_dim = int(self.meta["in_dim"])
        self.stack = max(1, int(self.meta.get("stack", 1)))
        self.frame_dim = int(self.meta.get("frame_dim", self.in_dim // self.stack))
        self._frames: deque[np.ndarray] = deque(maxlen=self.stack)

        self.temperature = float(self.config.get("temperature", 0.1))  # 0.1 por defecto: rompe bucles sin costar precision (barrido 2026-07-13)
        self.stuck_window = int(self.config.get("stuck_window", 6))
        self.osc_window = int(self.config.get("osc_window", 8))
        self.rng = np.random.default_rng(self.config.get("seed", None))

        # Vigilante de progreso original (posicion absoluta en [94:96]).
        self._pos_history: list[tuple[float, float]] = []
        self._move_attempts = 0
        self._unstuck_left = 0
        self._unstuck_action = STAY
        self._escape_cycle = list(MOVE_ACTIONS)
        self.rng.shuffle(self._escape_cycle)
        self._escape_idx = 0

        # ---- estado nuevo (v3) ----
        self._tomato_seen = False       # gate: layout con tomate a la vista
        self._hold_soup_ticks = 0       # cuantos ticks llevamos la sopa actual
        self._dish_idle_ticks = 0       # ticks seguidos con plato y ollas muertas
        self._dish_drop_last_t = -10_000  # tick del ultimo intento de soltado
        self._nav_last_move = -1        # persistencia/anti-reversa del navegador
        self._loop_key = None           # (pos, held_bits) del bucle de interact
        self._loop_interacts = 0
        self._loop_last_fire_t = -10_000
        self._loop_escape_len = LOOP_ESCAPE_TICKS
        self._tick = 0
        # modo de la guardia anti-coccion:
        #   'cc_fingerprint' (default): dura, solo bajo la huella de counter_circuit
        #   'pure_hard': dura en todo layout con tomate (rompe recetas puras validas)
        #   'onion_delay': retraso acotado solo-cebolla | 'off': desactivada
        self.cook_guard = str(self.config.get("cook_guard", "cc_fingerprint"))
        self._guard_spent: dict[int, list] = {}  # pot_base -> [composicion, ticks gastados]
        self._cc_fingerprint = False  # 2 ollas separadas (+-2,0): counter_circuit

        # Warm-up numpy.
        self._forward(np.zeros(int(self.meta["in_dim"]), dtype=np.float32))

    # ------------------------------------------------------------------
    def reset(self):
        self._pos_history = []
        self._move_attempts = 0
        self._unstuck_left = 0
        self._frames.clear()
        self._tomato_seen = False
        self._hold_soup_ticks = 0
        self._dish_idle_ticks = 0
        self._dish_drop_last_t = -10_000
        self._nav_last_move = -1
        self._loop_key = None
        self._loop_interacts = 0
        self._loop_last_fire_t = -10_000
        self._loop_escape_len = LOOP_ESCAPE_TICKS
        self._tick = 0
        self._guard_spent = {}
        self._cc_fingerprint = False

    def act(self, obs) -> int:
        vec = self._extract(obs)
        logits = self._forward(self._stacked(vec))
        action = int(self._pick(logits))
        self._tick += 1

        # Las heuristicas leen indices del frame de 96 dims; con otra
        # dimension (p.ej. verificador del bundle) actuamos como el BC puro.
        frame_ok = vec.size == FRAME_DIM_EXPECTED

        pos = (float(vec[-2]), float(vec[-1]))
        self._pos_history.append(pos)
        if len(self._pos_history) > self.osc_window:
            self._pos_history.pop(0)

        if frame_ok:
            if not self._tomato_seen and (
                vec[10] != 0.0 or vec[11] != 0.0 or vec[4 + HELD_TOMATO] > 0.5
                or vec[POT_BASE[0] + POT_N_TOMATOES] > 0.5 or vec[POT_BASE[1] + POT_N_TOMATOES] > 0.5
            ):
                self._tomato_seen = True
            holding_soup = vec[4 + HELD_SOUP] > 0.5
            self._hold_soup_ticks = self._hold_soup_ticks + 1 if holding_soup else 0
            holding_dish = vec[4 + HELD_DISH] > 0.5
            self._dish_idle_ticks = (
                self._dish_idle_ticks + 1
                if holding_dish and self._pots_idle_empty(vec) else 0
            )
            if not self._cc_fingerprint and vec[POT_BASE[0] + POT_EXISTS] > 0.5 and vec[POT_BASE[1] + POT_EXISTS] > 0.5:
                ddx = float(vec[POT_BASE[0] + POT_DX]) - float(vec[POT_BASE[1] + POT_DX])
                ddy = float(vec[POT_BASE[0] + POT_DY]) - float(vec[POT_BASE[1] + POT_DY])
                if abs(ddx) == 2.0 and ddy == 0.0:
                    self._cc_fingerprint = True

        # Maniobra de escape en curso: sostenerla para salir de verdad.
        if self._unstuck_left > 0:
            self._unstuck_left -= 1
            return int(self._unstuck_action)

        if frame_ok:
            action = self._apply_countermeasures(vec, action)

        if action in MOVE_ACTIONS:
            self._move_attempts += 1
        elif action == STAY or action == INTERACT:
            self._move_attempts = max(0, self._move_attempts - 1)

        if self._is_stuck() and self._move_attempts >= 3:
            return int(self._escape(avoid=action, vec=vec if frame_ok else None))

        return int(action)

    # ------------------------------------------------------------------
    # Contramedidas v3
    # ------------------------------------------------------------------
    def _apply_countermeasures(self, vec: np.ndarray, action: int) -> int:
        facing = int(np.argmax(vec[IDX_ORIENT]))
        held = vec[IDX_HELD]

        # ---- 1. rescate porta-sopa ------------------------------------
        if held[HELD_SOUP] > 0.5 and self._hold_soup_ticks <= HOLD_GIVE_UP:
            sx, sy = float(vec[18]), float(vec[19])
            if sx != 0.0 or sy != 0.0:  # (0,0) = entrega inalcanzable: no intervenir
                adjacent = abs(sx) + abs(sy) == 1.0
                if adjacent:
                    want = DIR_VECS.index((int(sx), int(sy)))
                    return INTERACT if facing == want else want
                if action == INTERACT:
                    # el drop en counter perderia la sopa: navegar en su lugar
                    self._note_interact_for_loop(vec, suppressed=True)
                    return self._nav_step(vec, sx, sy)
                if self._hold_soup_ticks > HOLD_GRACE:
                    return self._nav_step(vec, sx, sy)
            return action
        self._nav_last_move = -1

        # ---- 1b. vigilante porta-plato: ollas muertas -> soltar --------
        if (
            held[HELD_DISH] > 0.5
            and self._dish_idle_ticks >= DISH_IDLE_FIRE
            and self._tick - self._dish_drop_last_t >= DISH_DROP_COOLDOWN
        ):
            step = self._dish_drop_step(vec, facing)
            if step is not None:
                return step

        # ---- 2/3. interacciones frente a una olla ----------------------
        pot = self._facing_pot(vec, facing)
        if action == INTERACT and pot is not None:
            b = pot
            empty_hand = float(held.sum()) < 0.5
            n_on = float(vec[b + POT_N_ONIONS])
            n_to = float(vec[b + POT_N_TOMATOES])
            cooking = vec[b + POT_COOKING] > 0.5
            ready = vec[b + POT_READY] > 0.5
            idle_nonempty = (not cooking) and (not ready) and (n_on + n_to) >= 1.0

            hard_active = self.cook_guard == "pure_hard" or (
                self.cook_guard == "cc_fingerprint" and self._cc_fingerprint
            )
            if self._tomato_seen and self.cook_guard != "off":
                if hard_active:
                    # prohibicion dura de composiciones puras (recetas mixtas seguras)
                    if empty_hand and idle_nonempty and (n_on == 0.0 or n_to == 0.0):
                        self._note_interact_for_loop(vec, suppressed=True)
                        return self._loop_escape_or(vec, facing, STAY)
                    if held[HELD_ONION] > 0.5 and n_on >= 2.0 and n_to == 0.0:
                        self._note_interact_for_loop(vec, suppressed=True)
                        return self._loop_escape_or(vec, facing, STAY)
                    if held[HELD_TOMATO] > 0.5 and n_to >= 2.0 and n_on == 0.0:
                        self._note_interact_for_loop(vec, suppressed=True)
                        return self._loop_escape_or(vec, facing, STAY)
                elif self.cook_guard == "onion_delay":
                    # 'onion_delay': retrasar (no prohibir) coccion/tercer onion de
                    # una olla PURA de cebolla, dando tiempo a mezclarla con tomate
                    would_cook_pure_onion = empty_hand and idle_nonempty and n_to == 0.0 and n_on >= 1.0
                    would_poison_ooo = held[HELD_ONION] > 0.5 and n_on >= 2.0 and n_to == 0.0
                    if would_cook_pure_onion or would_poison_ooo:
                        comp = (n_on, n_to)
                        st = self._guard_spent.get(b)
                        if st is None or st[0] != comp:
                            st = [comp, 0]
                            self._guard_spent[b] = st
                        if st[1] < GUARD_BUDGET:
                            st[1] += 1
                            self._note_interact_for_loop(vec, suppressed=True)
                            return self._loop_escape_or(vec, facing, STAY)
                        # presupuesto agotado: dejar pasar el interact original

            # interact que NO hace nada (olla llena/cocinando/lista con
            # ingrediente en mano, olla no lista con nada util que hacer...)
            useless = (
                ((held[HELD_ONION] > 0.5 or held[HELD_TOMATO] > 0.5)
                 and (cooking or ready or (n_on + n_to) >= 3.0))
                or (empty_hand and (cooking or ready or (n_on + n_to) == 0.0))
                or (held[HELD_DISH] > 0.5 and not ready)
            )
            productive_wait = held[HELD_DISH] > 0.5 and cooking
            if useless and not productive_wait:
                self._note_interact_for_loop(vec, suppressed=False)
                return self._loop_escape_or(vec, facing, action)
            if not useless:
                self._loop_reset()
            return action

        if action == INTERACT:
            # interact generico: cuenta para el detector de bucle (pos+mano
            # estaticas), p.ej. empujar un dispensador con la mano ocupada
            self._note_interact_for_loop(vec, suppressed=False)
            return self._loop_escape_or(vec, int(np.argmax(vec[IDX_ORIENT])), action)

        return action

    # ---- detector de bucle de interact --------------------------------
    def _note_interact_for_loop(self, vec: np.ndarray, suppressed: bool) -> None:
        key = (float(vec[-2]), float(vec[-1]), tuple(np.round(vec[IDX_HELD]).astype(int)))
        if key == self._loop_key:
            self._loop_interacts += 1
        else:
            self._loop_key = key
            self._loop_interacts = 1

    def _loop_reset(self) -> None:
        self._loop_key = None
        self._loop_interacts = 0

    def _loop_escape_or(self, vec: np.ndarray, facing: int, default: int) -> int:
        if self._loop_interacts < LOOP_FIRE:
            return default
        # reincidencia rapida -> escape mas largo (bucles A-B-C de largo periodo)
        if self._tick - self._loop_last_fire_t <= LOOP_REFIRE_WINDOW:
            self._loop_escape_len = min(self._loop_escape_len * 2, LOOP_ESCAPE_MAX)
        else:
            self._loop_escape_len = LOOP_ESCAPE_TICKS
        self._loop_last_fire_t = self._tick
        self._loop_reset()

        candidates = self._free_dirs(vec, avoid=facing)
        if not candidates:
            return STAY
        choice = int(candidates[int(self.rng.integers(0, len(candidates)))])
        self._unstuck_action = choice
        self._unstuck_left = self._loop_escape_len - 1
        self._pos_history = []
        self._move_attempts = 0
        return choice

    # ---- navegacion greedy hacia la entrega ----------------------------
    def _nav_step(self, vec: np.ndarray, dx: float, dy: float) -> int:
        """Un paso hacia (dx,dy) usando bits de pared y esquivando al partner.

        Preferencia: eje con mayor |delta|; empates/bloqueos -> el otro eje;
        luego cualquier direccion libre evitando revertir el ultimo paso.
        """
        prefs: list[int] = []
        x_dir = 2 if dx > 0 else 3  # E / W
        y_dir = 1 if dy > 0 else 0  # S / N
        if abs(dx) >= abs(dy) and dx != 0:
            prefs.append(x_dir)
        if dy != 0:
            prefs.append(y_dir)
        if dx != 0 and x_dir not in prefs:
            prefs.append(x_dir)
        # persistencia: mantener la direccion anterior antes que revertirla
        if self._nav_last_move in MOVE_ACTIONS and self._nav_last_move not in prefs:
            prefs.append(self._nav_last_move)
        reverse = {0: 1, 1: 0, 2: 3, 3: 2}.get(self._nav_last_move, -1)
        for d in MOVE_ACTIONS:
            if d not in prefs and d != reverse:
                prefs.append(d)
        if reverse >= 0 and reverse not in prefs:
            prefs.append(reverse)

        free = self._free_dirs(vec, avoid=None)
        for d in prefs:
            if d in free:
                self._nav_last_move = d
                return d
        self._nav_last_move = -1
        return STAY

    def _free_dirs(self, vec: np.ndarray, avoid: int | None) -> list[int]:
        """Direcciones sin pared y sin partner encima."""
        walls = vec[IDX_WALLS]
        px, py = float(vec[92]), float(vec[93])
        out = []
        for d in MOVE_ACTIONS:
            if d == avoid:
                continue
            if walls[d] > 0.5:
                continue
            if (float(DIR_VECS[d][0]), float(DIR_VECS[d][1])) == (px, py):
                continue  # celda del partner: choque seguro
            out.append(d)
        return out

    # ---- vigilante porta-plato -----------------------------------------
    def _pots_idle_empty(self, vec: np.ndarray) -> bool:
        """True si TODAS las ollas existentes estan vacias, sin cocinar y sin
        sopa lista (con esas ollas, un plato en mano no sirve de nada)."""
        for b in POT_BASE:
            if vec[b + POT_EXISTS] <= 0.5:
                continue
            if (
                vec[b + POT_COOKING] > 0.5
                or vec[b + POT_READY] > 0.5
                or float(vec[b + POT_N_ONIONS]) + float(vec[b + POT_N_TOMATOES]) >= 0.5
            ):
                return False
        return True

    def _dish_drop_step(self, vec: np.ndarray, facing: int) -> int | None:
        """Un paso para soltar el plato contra una pared adyacente.

        INTERACT si ya miramos una pared aceptable; si no, la accion de giro
        hacia la mejor pared (moverse contra una celda no caminable solo
        rota). None si no hay pared adyacente este tick. Se prefieren paredes
        cuyo delta NO coincida con una olla: interact con plato sobre olla
        vacia no hace nada (inocuo, pero quemaria el intento).
        """
        walls = vec[IDX_WALLS]
        pot_dirs: set[int] = set()
        for b in POT_BASE:
            if vec[b + POT_EXISTS] > 0.5:
                delta = (float(vec[b + POT_DX]), float(vec[b + POT_DY]))
                for d, v in enumerate(DIR_VECS):
                    if (float(v[0]), float(v[1])) == delta:
                        pot_dirs.add(d)
        non_pot = [d for d in MOVE_ACTIONS if walls[d] > 0.5 and d not in pot_dirs]
        pot_walls = [d for d in MOVE_ACTIONS if walls[d] > 0.5 and d in pot_dirs]
        if not non_pot and not pot_walls:
            return None
        if facing in non_pot or (not non_pot and facing in pot_walls):
            self._dish_drop_last_t = self._tick  # un intento por racha
            return INTERACT
        return (non_pot + pot_walls)[0]

    def _facing_pot(self, vec: np.ndarray, facing: int) -> int | None:
        """Offset base de la olla adyacente que estamos mirando, o None."""
        fx, fy = DIR_VECS[facing]
        for b in POT_BASE:
            if vec[b + POT_EXISTS] > 0.5 and float(vec[b + POT_DX]) == fx and float(vec[b + POT_DY]) == fy:
                return b
        return None

    # ------------------------------------------------------------------
    # Vigilante original (sin cambios funcionales)
    # ------------------------------------------------------------------
    def _is_stuck(self) -> bool:
        """Clavado (misma celda) u oscilando entre 2 celdas, pese a intentar moverse."""
        h = self._pos_history
        if len(h) >= self.stuck_window and len(set(h[-self.stuck_window:])) == 1:
            return True
        if len(h) >= self.osc_window and len(set(h[-self.osc_window:])) == 2:
            a, b = h[-1], h[-2]
            if a != b and all(h[-i] == (a if i % 2 == 1 else b) for i in range(1, self.osc_window + 1)):
                return True
        return False

    def _escape(self, avoid: int, vec: np.ndarray | None = None) -> int:
        """Direccion distinta cada vez (ciclo barajado), sostenida 2 ticks.

        v3: si el frame es legible, filtra direcciones con pared o con el
        partner encima (el escape del baseline podia "escapar" contra un muro).
        """
        allowed = None
        if vec is not None:
            free = self._free_dirs(vec, avoid=avoid if avoid in MOVE_ACTIONS else None)
            if free:
                allowed = set(free)
        candidate = None
        for _ in range(len(self._escape_cycle)):
            c = self._escape_cycle[self._escape_idx % len(self._escape_cycle)]
            self._escape_idx += 1
            if c == avoid:
                continue
            if allowed is not None and c not in allowed:
                continue
            candidate = c
            break
        if candidate is None:
            pool = sorted(allowed) if allowed else [a for a in MOVE_ACTIONS if a != avoid]
            candidate = int(self.rng.choice(pool)) if pool else STAY
        self._unstuck_action = candidate
        self._unstuck_left = 2
        self._pos_history = []
        self._move_attempts = 0
        return candidate

    # ------------------------------------------------------------------
    def _extract(self, obs) -> np.ndarray:
        if isinstance(obs, dict):
            obs = obs.get("obs", obs)
        vec = np.asarray(obs, dtype=np.float32).reshape(-1)
        return vec

    def _stacked(self, frame: np.ndarray) -> np.ndarray:
        if self.stack <= 1:
            return frame
        if frame.size == self.in_dim:
            return frame
        if not self._frames:
            self._frames.extend([frame] * self.stack)
        else:
            self._frames.append(frame)
        return np.concatenate(self._frames)

    def _forward(self, vec: np.ndarray) -> np.ndarray:
        if self._members is not None:
            # Ensemble: promedio de LOGITS; cada miembro con su propia mean/std.
            acc = None
            for weights, mean, std in self._members:
                x = (vec - mean) / std
                for i, (W, b) in enumerate(weights):
                    x = W @ x + b
                    if i < len(weights) - 1:
                        x = np.maximum(x, 0.0)
                acc = x if acc is None else acc + x
            return acc / len(self._members)
        x = (vec - self.mean) / self.std
        for i, (W, b) in enumerate(self.weights):
            x = W @ x + b
            if i < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
        return x

    def _pick(self, logits: np.ndarray) -> int:
        if self.temperature <= 0:
            return int(np.argmax(logits))
        z = logits / self.temperature
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        return int(self.rng.choice(len(p), p=p))

