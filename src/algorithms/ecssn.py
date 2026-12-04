from __future__ import annotations

import math
from collections import deque

import networkx as nx

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard

from .base import IEvacuationAlgorithm


class ECSSNAlgorithm(IEvacuationAlgorithm):
    """Emergency Evacuation System for Clogging-Free and Shortest-Safe Path Navigation.

    Implements the ECSSN algorithm (Jindal et al., 2022) using three steps per tick:
      1. Dijkstra per exit (reversed graph, base_weight) for distance maps.
      2. Multi-source BFS from hazards for safety-level maps.
      3. Three-pass cascaded path planning (Algorithm 3 of the paper).

    Safety is enforced via layers, not edge weights — keeping the distance map
    pure (geometry only)
    """

    def __init__(self, num_safety_layers: int | None = None) -> None:
        self.num_safety_layers = num_safety_layers
        # All three caches are static: base_weight geometry and hazard positions
        # never change once the simulation starts.
        self._cached_per_exit_dist: dict[Exit, dict[tuple[int, int], float]] | None = None
        self._cached_distance_map: dict[tuple[int, int], float] | None = None
        self._cached_safety_level_map: dict[tuple[int, int], float] | None = None

    # ------------------------------------------------------------------
    # Step 1 — Distance maps
    # ------------------------------------------------------------------

    @staticmethod
    def _build_per_exit_maps(
        grid: GridManager,
        exits: list[Exit],
    ) -> dict[Exit, dict[tuple[int, int], float]]:
        """Runs Dijkstra from each exit on the reversed graph using base_weight.

        Returns a per-exit dict {node: distance_to_that_exit}.
        Nodes absent from a dict are unreachable from that exit (→ math.inf via .get).
        Running Dijkstra per exit (instead of multi-source) serves double duty:
        path planning AND assigned_exit derivation without extra computation.
        """
        reversed_graph = grid.graph.reverse(copy=True)
        per_exit_dist: dict[Exit, dict[tuple[int, int], float]] = {}

        for exit_ in exits:
            if exit_.pos not in reversed_graph:
                continue
            lengths = nx.single_source_dijkstra_path_length(
                reversed_graph, exit_.pos, weight="base_weight"
            )
            per_exit_dist[exit_] = dict(lengths)

        return per_exit_dist

    # ------------------------------------------------------------------
    # Step 2 — Safety-level map
    # ------------------------------------------------------------------

    def _build_safety_level_map(
        self,
        grid: GridManager,
        hazards: list[Hazard],
    ) -> dict[tuple[int, int], float]:
        """Builds safety-level map via multi-source BFS from all hazard nodes.

        Level 0 = hazard node.
        Level k = k hops from the nearest hazard (BFS hop count).
        Nodes beyond num_safety_layers OR unreachable from any hazard are NOT
        inserted in the dict — callers treat missing nodes as level math.inf (safe).
        """
        safety_level: dict[tuple[int, int], float] = {}
        queue: deque[tuple[tuple[int, int], int]] = deque()
        visited: set[tuple[int, int]] = set()

        for hazard in hazards:
            if hazard.pos in grid.graph:
                # Normal case: hazard cell is present — seed BFS at level 0.
                if hazard.pos not in visited:
                    visited.add(hazard.pos)
                    safety_level[hazard.pos] = 0
                    queue.append((hazard.pos, 0))
            else:
                # Hazard cell was removed from graph (impassable).
                # Seed its graph-present neighbours at level 1.
                hx, hy = hazard.pos
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        neighbour = (hx + dx, hy + dy)
                        if neighbour in grid.graph and neighbour not in visited:
                            visited.add(neighbour)
                            safety_level[neighbour] = 1
                            queue.append((neighbour, 1))

        while queue:
            node, level = queue.popleft()
            if self.num_safety_layers is None or level < self.num_safety_layers:
                for neighbor in grid.graph.successors(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        safety_level[neighbor] = level + 1
                        queue.append((neighbor, level + 1))

        return safety_level

    # ------------------------------------------------------------------
    # Step 3a — Crowd per safety layer
    # ------------------------------------------------------------------

    @staticmethod
    def _build_safety_layer_crowd(
        grid: GridManager,
        safety_level_map: dict[tuple[int, int], float],
    ) -> dict[float, int]:
        """Counts active agents per safety layer by iterating over all N grid cells.

        Follows the paper's O(N) approach (Theorem 3): iterates the full node set
        (size N) and checks occupancy per cell via a O(1) dict lookup. Cost is
        O(N) regardless of agent count, matching the paper's complexity claim.
        Returns {level: agent_count}.
        """
        crowd: dict[float, int] = {}
        for node in grid.graph.nodes:
            entity = grid.occupancyMap.get(node)
            if entity is None or not isinstance(entity, Agent) or entity.is_evacuated:
                continue
            level = safety_level_map.get(node, math.inf)
            crowd[level] = crowd.get(level, 0) + 1
        return crowd

    # ------------------------------------------------------------------
    # Step 3b — Neighbor selection with pluggable constraints
    # ------------------------------------------------------------------

    @staticmethod
    def _best_neighbor(
        neighbors: list[tuple[int, int]],
        min_dist: float,
        distance_map: dict[tuple[int, int], float],
        safety_level_map: dict[tuple[int, int], float],
        crowd_per_level: dict[float, int],
        current_level: float,
        *,
        require_safety: bool,
        require_crowd: bool,
    ) -> tuple[int, int] | None:
        """Returns the neighbor with the minimum distance to the nearest exit
        that satisfies the active constraints.

        require_safety: neighbor's safety level must be > 1
                        (excludes hazard nodes and their immediate adjacents).
        require_crowd:  crowd at neighbor's safety layer must be ≤ crowd at
                        current node's safety layer (prevents piling into crowded bands).

        Returns None if no neighbor satisfies all active constraints.
        """
        best: tuple[int, int] | None = None
        best_dist = min_dist
        current_crowd = crowd_per_level.get(current_level, 0)

        for neighbor in neighbors:
            neighbor_dist = distance_map.get(neighbor, math.inf)
            if neighbor_dist >= best_dist:
                continue

            neighbor_level = safety_level_map.get(neighbor, math.inf)

            if require_safety and neighbor_level <= 1:
                continue

            if require_crowd and crowd_per_level.get(neighbor_level, 0) > current_crowd:
                continue

            best_dist = neighbor_dist
            best = neighbor

        return best

    # ------------------------------------------------------------------
    # Step 3c — Algorithm 3: three-pass cascaded path planning
    # ------------------------------------------------------------------

    @staticmethod
    def _find_next_move(
        current: tuple[int, int],
        neighbors: list[tuple[int, int]],
        distance_map: dict[tuple[int, int], float],
        safety_level_map: dict[tuple[int, int], float],
        crowd_per_level: dict[float, int],
    ) -> tuple[int, int]:
        """Implements Algorithm 3 of Jindal et al. (2022).

        Applies three passes in cascade, relaxing one constraint per pass:
          Pass 1 (full):        safety > 1  AND  crowd-balanced
          Pass 2 (relax crowd): safety > 1
          Pass 3 (fallback):    only progress toward exit (any neighbor closer)

        Returns current position if all passes fail (agent is blocked this tick).
        """
        current_dist = distance_map.get(current, math.inf)
        current_level = safety_level_map.get(current, math.inf)

        shared: dict = dict(
            neighbors=neighbors,
            min_dist=current_dist,
            distance_map=distance_map,
            safety_level_map=safety_level_map,
            crowd_per_level=crowd_per_level,
            current_level=current_level,
        )

        result = ECSSNAlgorithm._best_neighbor(**shared, require_safety=True, require_crowd=True)
        if result is not None:
            return result

        result = ECSSNAlgorithm._best_neighbor(**shared, require_safety=True, require_crowd=False)
        if result is not None:
            return result

        result = ECSSNAlgorithm._best_neighbor(**shared, require_safety=False, require_crowd=False)
        if result is not None:
            return result

        return current

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute_next_moves(
        self,
        grid: GridManager,
        agents: list[Agent],
        exits: list[Exit],
        hazards: list[Hazard],
    ) -> dict[Agent, tuple[int, int]]:
        requested_moves: dict[Agent, tuple[int, int]] = {}

        if not exits:
            for agent in agents:
                if not agent.is_evacuated:
                    requested_moves[agent] = agent.current_pos
            return requested_moves

        # --- Step 1: distance maps via Dijkstra per exit ---
        # Cached: base_weight is static geometry, never changes between ticks.
        if self._cached_per_exit_dist is None:
            self._cached_per_exit_dist = self._build_per_exit_maps(grid, exits)
            self._cached_distance_map = {
                node: min(
                    (self._cached_per_exit_dist[e].get(node, math.inf) for e in self._cached_per_exit_dist),
                    default=math.inf,
                )
                for node in grid.graph.nodes
            }
        per_exit_dist = self._cached_per_exit_dist
        distance_map = self._cached_distance_map

        # --- Step 2: safety-level map via MBFS ---
        # Cached: hazard positions are static (static risk mode).
        if self._cached_safety_level_map is None:
            self._cached_safety_level_map = self._build_safety_level_map(grid, hazards)
        safety_level_map = self._cached_safety_level_map

        # --- Step 3: crowd per safety layer (snapshot of current state) ---
        # O(N): iterates all grid nodes, not agents — matches paper's Theorem 3.
        active_agents = [a for a in agents if not a.is_evacuated]
        crowd_per_level = self._build_safety_layer_crowd(grid, safety_level_map)

        exit_positions = {e.pos for e in exits}

        for agent in active_agents:
            current_pos = agent.current_pos

            if current_pos not in grid.graph:
                requested_moves[agent] = current_pos
                continue

            # Assign nearest exit for metrics (argmin over per_exit_dist).
            best_exit: Exit | None = None
            best_dist = math.inf
            for exit_, dist_map in per_exit_dist.items():
                d = dist_map.get(current_pos, math.inf)
                if d < best_dist:
                    best_dist = d
                    best_exit = exit_
            agent.assigned_exit = best_exit

            # Checagem de células livres de outros pedestres (ou células de saída).
            # DECISÃO ARQUITETURAL / MODELAGEM:
            # No artigo original do ECSSN (Jindal et al.), "vizinhos não bloqueados" (unblocked neighbors)
            # no Estágio 3 são tratados microscopicamente como células não ocupadas por outro pedestre
            # no instante t (a menos que seja a saída), forçando o pedestre a buscar ativamente desvios
            # locais para rotas alternativas desimpedidas.
            #
            # COMO VOLTAR AO FUNCIONAMENTO DE FLUXO LIVRE PURO:
            # Caso deseje que o ECSSN atue em modo de "fluxo livre" (ignorando a presença imediata de outros
            # pedestres e delegando toda a retenção e avanço em fila indiana exclusivamente ao MovementArbitrator
            # do autômato celular, em simetria com Dijkstra e BEME), basta substituir o filtro abaixo por:
            #     neighbors = list(grid.get_neighbors(current_pos))
            neighbors = [
                n
                for n in grid.get_neighbors(current_pos)
                if not grid.is_cell_occupied(n) or n in exit_positions
            ]
            requested_moves[agent] = self._find_next_move(
                current=current_pos,
                neighbors=neighbors,
                distance_map=distance_map,
                safety_level_map=safety_level_map,
                crowd_per_level=crowd_per_level,
            )

        return requested_moves
