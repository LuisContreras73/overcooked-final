"""CoachPolicy: bot experto "como jugaria un humano que sabe" (extension del equipo).

Mejora al greedy del curso en las tres cosas que este no sabe hacer:

1. RECETAS MIXTAS: lee las ordenes del layout (mdp.start_all_orders) y llena
   cada olla para completar una orden valida (p.ej. 1 cebolla + 1 tomate),
   arrancando la coccion SOLO cuando el contenido coincide con una orden.
   Prefiere las ordenes mas cortas (sopas rapidas = mas score).
2. CEDER EL PASO: si lleva varios ticks sin moverse teniendo un objetivo
   (bloqueado por el companero), retrocede/se hace a un lado 2 ticks.
3. TAREA COMPLEMENTARIA: si el companero ya trae el ultimo ingrediente que
   falta, no lo duplica: se adelanta por el plato.
4. HANDOFF (layouts tipo forced_coordination): si NINGUNA olla me es
   alcanzable pero el companero SI llega a alguna, juego de "abastecedor":
   cruzo ingredientes y platos por los counters de pase (counters con una
   celda caminable adyacente en mi lado Y otra en el lado del companero).
   El lado receptor ya sabia recoger objetos de counters (paso 6 / paso 4),
   asi que el pase cierra el ciclo completo.
5. APARCAR EL PLATO: con un plato en mano y NINGUNA olla alcanzable con
   contenido/cocinando/lista (p.ej. tras un purge o un start hostil), si una
   orden es completable (dispensadores alcanzables) suelta el plato en el
   counter libre mas cercano (evitando counters de pase en geometrias tipo
   handoff), llena/arranca la olla y retoma el plato del counter despues.

Se usa para GENERAR DATOS de entrenamiento (tools/generate_bot_demos.py) en
los layouts que greedy_human_model / greedy_full_task no saben jugar.
"""

from __future__ import annotations

from collections import Counter, deque

import numpy as np

from overcooked_ai_py.mdp.actions import Action, Direction

from policies.basic_policies import GreedyFullTaskPolicy


def _ingredient_counts(ingredients) -> Counter:
    return Counter(str(i) for i in ingredients)


class CoachPolicy(GreedyFullTaskPolicy):
    def __init__(self, ingredient: str = "onion", avoid_teammate: bool = True, seed=None):
        super().__init__(ingredient=ingredient, avoid_teammate=avoid_teammate, seed=seed)
        self._orders_cache = None
        self._pos_history: deque = deque(maxlen=4)
        self._yield_left = 0
        self._yield_action = Action.STAY
        self._comp_cache: dict = {}
        self._pass_cache: dict = {}

    def reset(self):
        super().reset()
        self._orders_cache = None
        self._pos_history = deque(maxlen=4)
        self._yield_left = 0
        self._comp_cache = {}
        self._pass_cache = {}

    # ------------------------------------------------------------------
    # Ordenes del layout
    # ------------------------------------------------------------------

    def _orders(self) -> list[Counter]:
        """Ordenes validas como Counters de ingredientes, cortas primero."""
        if self._orders_cache is not None:
            return self._orders_cache
        raw = getattr(self.mdp, "start_all_orders", None) or []
        orders = []
        for order in raw:
            ings = order.get("ingredients", []) if isinstance(order, dict) else list(order.ingredients)
            if ings:
                orders.append(_ingredient_counts(ings))
        if not orders:
            # Sin ordenes explicitas: cualquier receta vale -> 3 del ingrediente
            # con dispensador disponible (clasico).
            if self.mdp.get_onion_dispenser_locations():
                orders.append(Counter({"onion": 3}))
            if self.mdp.get_tomato_dispenser_locations():
                orders.append(Counter({"tomato": 3}))
        orders.sort(key=lambda c: sum(c.values()))
        self._orders_cache = orders
        return orders

    def _dispenser_for(self, ingredient: str) -> list[tuple[int, int]]:
        if ingredient == "onion":
            return list(self.mdp.get_onion_dispenser_locations())
        if ingredient == "tomato":
            return list(self.mdp.get_tomato_dispenser_locations())
        return []

    def _reachable_orders(self) -> list[Counter]:
        """Solo ordenes cuyos ingredientes tienen dispensador en el mapa."""
        result = []
        for order in self._orders():
            if all(self._dispenser_for(ing) for ing in order):
                result.append(order)
        return result or self._orders()

    # ------------------------------------------------------------------
    # Alcanzabilidad: nunca elegir objetivos a los que no hay camino
    # (p.ej. la olla del corredor del companero en tutorial_1)
    # ------------------------------------------------------------------

    def _is_reachable(self, state, target: tuple[int, int]) -> bool:
        player = state.players[self.agent_index]
        if self._is_adjacent(player.position, target):
            return True
        valid = set(self.mdp.get_valid_player_positions())
        goals = {p for p in self._adjacent_positions(target) if p in valid}
        if not goals:
            return False
        # Alcanzabilidad ESTATICA (ignora al companero: un bloqueo temporal
        # no convierte un objetivo en invalido).
        return self._bfs_shortest_path(player.position, goals, valid, set()) is not None

    def _filter_reachable(self, state, positions) -> list[tuple[int, int]]:
        return [p for p in positions if self._is_reachable(state, p)]

    # ------------------------------------------------------------------
    # Estado de las ollas
    # ------------------------------------------------------------------

    def _pot_info(self, state, comp=None) -> list[dict]:
        """Ollas alcanzables con su contenido/estado.

        Con comp=None filtra por MI alcanzabilidad (BFS desde mi posicion);
        con un componente caminable explicito (frozenset de celdas) filtra por
        ese componente — util para razonar sobre las ollas del COMPANERO.
        """
        pots = []
        for pos in self.mdp.get_pot_locations():
            if comp is None:
                if not self._is_reachable(state, pos):
                    continue
            elif not self._comp_reaches(comp, pos):
                continue
            if state.has_object(pos):
                soup = state.get_object(pos)
                pots.append(
                    {
                        "pos": pos,
                        "contents": _ingredient_counts(soup.ingredients),
                        "cooking": bool(getattr(soup, "is_cooking", False)),
                        "ready": bool(getattr(soup, "is_ready", False)),
                    }
                )
            else:
                pots.append({"pos": pos, "contents": Counter(), "cooking": False, "ready": False})
        return pots

    def _target_order_for(self, contents: Counter) -> Counter | None:
        """La orden mas corta que aun puede completarse desde este contenido."""
        for order in self._reachable_orders():
            if all(contents[k] <= order[k] for k in contents) and sum(contents.values()) <= sum(order.values()):
                return order
        return None

    def _missing(self, contents: Counter, order: Counter) -> Counter:
        return Counter({k: order[k] - contents.get(k, 0) for k in order if order[k] > contents.get(k, 0)})

    # ------------------------------------------------------------------
    # Handoff por counters de pase (layouts tipo forced_coordination):
    # un lado tiene dispensadores y el otro ollas+entrega. El lado sin
    # ollas abastece al otro cruzando objetos por los counters compartidos.
    # ------------------------------------------------------------------

    def _component(self, start: tuple[int, int]) -> frozenset:
        """Celdas caminables conectadas a `start` (flood fill, cacheado)."""
        cached = self._comp_cache.get(start)
        if cached is not None:
            return cached
        valid = set(self.mdp.get_valid_player_positions())
        if start not in valid:
            self._comp_cache[start] = frozenset()
            return self._comp_cache[start]
        seen = {start}
        queue = deque([start])
        while queue:
            pos = queue.popleft()
            for direction in Direction.ALL_DIRECTIONS:
                nxt = Action.move_in_direction(pos, direction)
                if nxt in valid and nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        comp = frozenset(seen)
        for pos in comp:
            self._comp_cache[pos] = comp
        return comp

    def _comp_reaches(self, comp: frozenset, target: tuple[int, int]) -> bool:
        """True si el componente tiene una celda caminable adyacente a target."""
        return any(p in comp for p in self._adjacent_positions(target))

    def _pass_counters(self, my_comp: frozenset, mate_comp: frozenset) -> list[tuple[int, int]]:
        """Counters con celda adyacente caminable en MI lado Y en el del companero."""
        key = (my_comp, mate_comp)
        cached = self._pass_cache.get(key)
        if cached is None:
            cached = [
                c
                for c in self.mdp.get_counter_locations()
                if self._comp_reaches(my_comp, c) and self._comp_reaches(mate_comp, c)
            ]
            self._pass_cache[key] = cached
        return cached

    def _handoff_context(self, state):
        """(my_comp, mate_comp, mate_idx) si me toca jugar de abastecedor.

        Se activa SOLO cuando ninguna olla me es alcanzable pero el companero
        si llega a alguna; en cualquier otro caso devuelve None y el coach
        juega exactamente igual que antes.
        """
        pot_locs = self.mdp.get_pot_locations()
        if not pot_locs or len(state.players) < 2:
            return None
        my_comp = self._component(state.players[self.agent_index].position)
        if any(self._comp_reaches(my_comp, p) for p in pot_locs):
            return None
        for idx, other in enumerate(state.players):
            if idx == self.agent_index:
                continue
            mate_comp = self._component(other.position)
            if any(self._comp_reaches(mate_comp, p) for p in pot_locs):
                return my_comp, mate_comp, idx
        return None

    def _handoff_source(self, state, name: str, my_comp: frozenset, pass_counters):
        """Fuente alcanzable de `name` SIN robar lo ya puesto en counters de pase."""
        player = state.players[self.agent_index]
        sources = [
            c
            for c in self._counter_objects_by_name(state, name)
            if c not in pass_counters and self._comp_reaches(my_comp, c)
        ]
        if name == "dish":
            dispensers = self.mdp.get_dish_dispenser_locations()
        else:
            dispensers = self._dispenser_for(name)
        sources += [d for d in dispensers if self._comp_reaches(my_comp, d)]
        return self._nearest(player.position, sources) if sources else None

    def _handoff_needed(self, mate_pots, waiting: Counter, mate_holds) -> Counter:
        """Ingredientes que aun hay que cruzar para las ollas del companero."""
        idle = [p for p in mate_pots if not p["cooking"] and not p["ready"]]
        needed = Counter()
        for p in sorted(idle, key=lambda q: -sum(q["contents"].values())):
            order = self._target_order_for(p["contents"])
            if order is not None:
                needed.update(self._missing(p["contents"], order))
        if not needed and not idle:
            # Todas las ollas cocinando/listas: pre-abastecer la orden corta.
            orders = self._reachable_orders()
            if orders:
                needed.update(orders[0])
        # Restar lo que ya viaja: counters de pase + mano del companero.
        supply = Counter({k: v for k, v in waiting.items() if k in ("onion", "tomato")})
        if mate_holds in ("onion", "tomato"):
            supply[mate_holds] += 1
        needed.subtract(supply)
        return Counter({k: v for k, v in needed.items() if v > 0})

    def _handoff_target(self, state, my_comp: frozenset, mate_comp: frozenset, mate_idx: int):
        player = state.players[self.agent_index]
        held = player.held_object
        mate = state.players[mate_idx]
        mate_holds = None if mate.held_object is None else mate.held_object.name

        pass_counters = self._pass_counters(my_comp, mate_comp)
        if not pass_counters:
            return None  # sin frontera compartida no hay pase posible

        free_pass = [c for c in pass_counters if not state.has_object(c)]
        waiting = Counter(
            state.get_object(c).name for c in pass_counters if state.has_object(c)
        )
        waiting_ing = sum(v for k, v in waiting.items() if k in ("onion", "tomato"))

        mate_pots = self._pot_info(state, comp=mate_comp)
        mate_ready = any(p["ready"] for p in mate_pots)

        # Platos que aun deben cruzar: una por olla cocinando/lista que no
        # tenga ya un plato "en vuelo" (en counter de pase o en mano del mate).
        # Se RESERVAN slots de pase para ellos: si los ingredientes ocupan
        # todos los counters, el plato nunca cruza y el juego se bloquea.
        n_pots_busy = sum(1 for p in mate_pots if p["cooking"] or p["ready"])
        dishes_in_flight = waiting.get("dish", 0) + (1 if mate_holds == "dish" else 0)
        mate_has_dish_source = any(
            self._comp_reaches(mate_comp, d)
            for d in self.mdp.get_dish_dispenser_locations()
        )
        reserved = 0 if mate_has_dish_source else max(0, n_pots_busy - dishes_in_flight)

        # A) Con algo en la mano: cruzarlo por el counter de pase LIBRE mas cercano.
        if held is not None:
            if held.name == "soup":
                # (raro) sopa en mano: entregar yo mismo si puedo.
                serving = [
                    s
                    for s in self.mdp.get_serving_locations()
                    if self._comp_reaches(my_comp, s)
                ]
                if serving:
                    return self._nearest(player.position, serving)
            useful = held.name in ("soup", "dish") or any(
                o.get(held.name, 0) > 0 for o in self._orders()
            )
            if useful:
                # Un ingrediente no puede quitarle el slot a un plato pendiente.
                slots_ok = len(free_pass) > (reserved if held.name in ("onion", "tomato") else 0)
                if free_pass and slots_ok:
                    return self._nearest(player.position, free_pass)
                return None  # sin slot seguro: esperar a que el mate consuma
            # Objeto inutil: dejarlo en un counter libre que NO sea de pase.
            junk_spots = [
                c
                for c in self.mdp.get_counter_locations()
                if c not in pass_counters
                and not state.has_object(c)
                and self._comp_reaches(my_comp, c)
            ]
            return self._nearest(player.position, junk_spots) if junk_spots else None

        # B) Manos vacias: decidir QUE pasar.
        # Plato si falta uno para una sopa cocinando/lista del otro lado, o si
        # ya se acumulan >=2 ingredientes sin sopa lista (alternancia).
        need_dish = not mate_has_dish_source and (
            reserved > 0
            or (waiting_ing >= 2 and not mate_ready and dishes_in_flight == 0)
        )
        if need_dish:
            target = self._handoff_source(state, "dish", my_comp, pass_counters)
            if target is not None:
                return target

        # Ingrediente que falta para completar una orden en las ollas del mate,
        # solo si al colocarlo quedaria slot libre para los platos reservados.
        if len(free_pass) > reserved:
            needed = self._handoff_needed(mate_pots, waiting, mate_holds)
            for ing, _count in needed.most_common():
                target = self._handoff_source(state, ing, my_comp, pass_counters)
                if target is not None:
                    return target
        return None

    # ------------------------------------------------------------------
    # Aparcar el plato: con plato en mano y TODAS las ollas vacias, el
    # plato estorba. Si yo mismo puedo completar una orden (dispensadores
    # alcanzables), lo suelto en un counter libre cercano, lleno la olla y
    # lo retomo despues (los pasos 4/7 ya recogen platos de counters).
    # ------------------------------------------------------------------

    def _order_completable(self, state) -> bool:
        """True si alguna orden tiene TODOS sus dispensadores alcanzables por mi."""
        for order in self._orders():
            if all(
                self._filter_reachable(state, self._dispenser_for(ing))
                for ing in order
            ):
                return True
        return False

    def _dish_park_spot(self, state) -> tuple[int, int] | None:
        """Counter LIBRE mas cercano para aparcar el plato.

        Si el companero esta en OTRO componente caminable (geometria tipo
        handoff), se evitan los counters de pase para no bloquear los pases;
        solo se usan como ultimo recurso.
        """
        player = state.players[self.agent_index]
        free = self._filter_reachable(
            state,
            [c for c in self.mdp.get_counter_locations() if not state.has_object(c)],
        )
        if not free:
            return None
        my_comp = self._component(player.position)
        avoid: set = set()
        for idx, other in enumerate(state.players):
            if idx == self.agent_index:
                continue
            mate_comp = self._component(other.position)
            if mate_comp and mate_comp != my_comp:
                avoid.update(self._pass_counters(my_comp, mate_comp))
        preferred = [c for c in free if c not in avoid]
        return self._nearest(player.position, preferred or free)

    # ------------------------------------------------------------------
    # Decision principal
    # ------------------------------------------------------------------

    def _choose_target(self, state):
        handoff = self._handoff_context(state)
        if handoff is not None:
            return self._handoff_target(state, *handoff)

        player = state.players[self.agent_index]
        held = player.held_object
        pots = self._pot_info(state)
        idle_pots = [p for p in pots if not p["cooking"] and not p["ready"]]

        # 1) Con sopa en mano: entregar.
        if held is not None and held.name == "soup":
            return self._nearest(player.position, self._filter_reachable(state, self.mdp.get_serving_locations()))

        # 2) Con plato: recoger sopa lista, o esperar junto a la que cocina.
        if held is not None and held.name == "dish":
            ready = [p["pos"] for p in pots if p["ready"]]
            if ready:
                return self._nearest(player.position, ready)
            cooking = [p["pos"] for p in pots if p["cooking"]]
            if cooking:
                return self._nearest(player.position, cooking)
            # Olla con algo dentro: esperar cerca (alguien la completara).
            almost = [p["pos"] for p in idle_pots if sum(p["contents"].values()) > 0]
            if almost:
                return self._nearest(player.position, almost)
            # 2b) TODAS las ollas alcanzables vacias (p.ej. tras un purge o un
            #     start_state hostil) y una orden ES completable por mi:
            #     APARCAR el plato en un counter libre cercano y seguir el
            #     flujo normal (llenar la olla, arrancarla). El plato se
            #     retoma de counter en los pasos 4/7 cuando la sopa avance.
            #     Sin esto el coach se quedaba con el plato para siempre.
            if idle_pots and self._order_completable(state):
                return self._dish_park_spot(state)
            return None

        # 3) Con ingrediente: llevarlo a una olla donde complete una orden.
        if held is not None and held.name in ("onion", "tomato"):
            candidates = []
            for p in idle_pots:
                order = self._target_order_for(p["contents"])
                if order and self._missing(p["contents"], order).get(held.name, 0) > 0:
                    candidates.append(p["pos"])
            if candidates:
                return self._nearest(player.position, candidates)
            # Ingrediente inutil ahora mismo: dejarlo en un counter cercano libre.
            free_counters = self._filter_reachable(
                state, [pos for pos in self.mdp.get_counter_locations() if not state.has_object(pos)]
            )
            return self._nearest(player.position, free_counters) if free_counters else None

        # ---- Manos vacias -------------------------------------------------
        # 4) Sopa lista sin plato en mano: ir por plato (o plato de un counter).
        if any(p["ready"] for p in pots):
            counter_dishes = self._filter_reachable(state, self._counter_objects_by_name(state, "dish"))
            if counter_dishes:
                return self._nearest(player.position, counter_dishes)
            dishes = self._filter_reachable(state, self.mdp.get_dish_dispenser_locations())
            if dishes:
                return self._nearest(player.position, dishes)

        # 5) Olla cuyo contenido YA cumple una orden: arrancar la coccion.
        for p in idle_pots:
            contents = p["contents"]
            if sum(contents.values()) > 0 and any(contents == o for o in self._reachable_orders()):
                return p["pos"]

        # 5b) Olla ENVENENADA (contenido que no encaja en ninguna orden, p.ej.
        #     por sabotaje del partner random o un start_state hostil):
        #     arrancarla igual para purgarla — luego se recoge con plato y se
        #     entrega aunque valga 0, liberando la olla.
        for p in idle_pots:
            if sum(p["contents"].values()) > 0 and self._target_order_for(p["contents"]) is None:
                return p["pos"]

        # 6) Alimentar la olla mas avanzada, con tarea complementaria:
        #    si el companero ya trae el ultimo ingrediente que falta, ir por plato.
        teammate_holds = None
        for idx, other in enumerate(state.players):
            if idx != self.agent_index and other.held_object is not None:
                teammate_holds = other.held_object.name

        best = None
        for p in sorted(idle_pots, key=lambda q: -sum(q["contents"].values())):
            order = self._target_order_for(p["contents"])
            if order is None:
                continue
            missing = self._missing(p["contents"], order)
            if not missing:
                continue
            if (
                teammate_holds in missing
                and sum(missing.values()) == 1
            ):
                # El companero completa la olla: yo me adelanto por el plato.
                dishes = self._filter_reachable(state, self.mdp.get_dish_dispenser_locations())
                if dishes:
                    return self._nearest(player.position, dishes)
            for ing in missing:
                counter_items = self._counter_objects_by_name(state, ing)
                sources = self._filter_reachable(state, counter_items + self._dispenser_for(ing))
                if sources:
                    best = self._nearest(player.position, sources)
                    break
            if best:
                return best

        # 7) Todas cocinando: pre-posicionarse con plato (de counter o dispensador).
        #    Incluir platos de counter cubre el lado receptor del handoff: el
        #    plato pasado se recoge YA, liberando el counter de pase.
        if any(p["cooking"] for p in pots):
            counter_dishes = self._filter_reachable(state, self._counter_objects_by_name(state, "dish"))
            if counter_dishes:
                return self._nearest(player.position, counter_dishes)
            dishes = self._filter_reachable(state, self.mdp.get_dish_dispenser_locations())
            if dishes:
                return self._nearest(player.position, dishes)
        return None

    # ------------------------------------------------------------------
    # Ceder el paso
    # ------------------------------------------------------------------

    def action(self, state):
        # Mantener una maniobra de desbloqueo en curso.
        if self._yield_left > 0:
            self._yield_left -= 1
            return self._yield_action, {"policy_name": "coach", "yielding": True}

        action, info = super().action(state)
        info = dict(info or {})
        info["policy_name"] = "coach"

        pos = state.players[self.agent_index].position
        self._pos_history.append((pos, info.get("target")))

        if (
            len(self._pos_history) == self._pos_history.maxlen
            and all(h[0] == pos for h in self._pos_history)
            and any(h[1] is not None for h in self._pos_history)
            and action not in (Action.INTERACT,)
        ):
            # Atascado con objetivo: hacerse a un lado hacia una celda libre.
            valid = set(self.mdp.get_valid_player_positions())
            occupied = {
                other.position for i, other in enumerate(state.players) if i != self.agent_index
            }
            options = []
            for direction in Direction.ALL_DIRECTIONS:
                nxt = Action.move_in_direction(pos, direction)
                if nxt in valid and nxt not in occupied:
                    options.append(direction)
            if options:
                idx = int(self.rng.integers(0, len(options)))
                self._yield_action = options[idx]
                self._yield_left = 1  # este tick + 1 mas
                self._pos_history.clear()
                return self._yield_action, {"policy_name": "coach", "yielding": True}

        return action, info
