from __future__ import annotations

import heapq
import math

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard

from .base import IEvacuationAlgorithm


class DijkstraAlgorithm(IEvacuationAlgorithm):
    """Dijkstra Evacuation Algorithm with Super-Node Destination & Reverse Search.

    Computes the global minimum distance from every cell to the nearest exit in a
    single execution by initializing a priority queue with all exit cells at distance 0
    (conceptually connecting a virtual super-node to all exits with weight 0) and
    expanding outward via reverse search and edge relaxation.

    Concurrently tracks the assigned exit for each cell based on the exit from which
    the minimum-distance tree branch originated.
    """

    def __init__(self, weight_attr: str = "base_weight") -> None:
        self.weight_attr = weight_attr
        # Global distance map and exit assignment are computed once on the first tick
        # and cached, as grid geometry and exit locations remain static.
        self._cached_dist_map: dict[tuple[int, int], float] | None = None
        self._cached_assigned_exits: dict[tuple[int, int], Exit] | None = None

    # ------------------------------------------------------------------
    # Step 1 — Super-Node Destination Reverse Dijkstra
    # ------------------------------------------------------------------

    @staticmethod
    def run_dijkstra_super_node(
        grid: GridManager,
        exits: list[Exit],
        weight_attr: str = "base_weight",
    ) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], Exit]]:
        """Executes reverse Dijkstra from all exits simultaneously.

        Corresponds to the LaTeX pseudocode:
          Phase 1:
            Q <- new MinHeapPriorityQueue()
            for each v in M:
              if v in E: distMap[v] <- 0; Q.insert(v, 0)
              else: distMap[v] <- inf
          Phase 2:
            while Q is not empty:
              u <- Q.extractMin()
              for each adjacent non-obstacle v in ngb(u):
                w <- ObterCustoDeslocamento(u, v)
                if distMap[u] + w < distMap[v]:
                  distMap[v] <- distMap[u] + w
                  Q.updateOrInsert(v, distMap[v])
            return distMap

        Returns:
            dist_map: {node: minimum_distance_to_nearest_exit}
            assigned_exit_map: {node: closest_exit}
        """
        if not exits:
            return {}, {}

        # Fase 1: Inicialização da Fila de Prioridades e Matriz
        dist_map: dict[tuple[int, int], float] = {node: math.inf for node in grid.graph.nodes}
        assigned_exit_map: dict[tuple[int, int], Exit] = {}
        queue: list[tuple[float, int, tuple[int, int]]] = []
        counter = 0

        for exit_ in exits:
            if exit_.pos in grid.graph:
                dist_map[exit_.pos] = 0.0
                assigned_exit_map[exit_.pos] = exit_
                heapq.heappush(queue, (0.0, counter, exit_.pos))
                counter += 1

        # Fase 2: Expansão Reversa e Relaxamento de Arestas
        while queue:
            d, _, u = heapq.heappop(queue)
            if d > dist_map[u]:
                continue

            for v in grid.get_neighbors(u):
                # ObterCustoDeslocamento(u, v): in directed grid, pedestrian advances v -> u.
                w = float(grid.graph[v][u].get(weight_attr, math.dist(u, v)))
                cand_dist = dist_map[u] + w

                if cand_dist < dist_map[v] - 1e-9:
                    dist_map[v] = cand_dist
                    assigned_exit_map[v] = assigned_exit_map[u]
                    heapq.heappush(queue, (cand_dist, counter, v))
                    counter += 1
                elif abs(cand_dist - dist_map[v]) <= 1e-9:
                    # Deterministic tie-breaker: prefer exit with smaller position tuple
                    curr_exit = assigned_exit_map.get(v)
                    cand_exit = assigned_exit_map.get(u)
                    if (
                        curr_exit is not None
                        and cand_exit is not None
                        and cand_exit.pos < curr_exit.pos
                    ):
                        assigned_exit_map[v] = cand_exit

        return dist_map, assigned_exit_map

    # ------------------------------------------------------------------
    # Step 2 — Agent Movement Selection
    # ------------------------------------------------------------------

    @staticmethod
    def _get_next_hop(
        grid: GridManager,
        agent: Agent,
        assigned_exit: Exit,
        dist_map: dict[tuple[int, int], float],
    ) -> tuple[int, int]:
        """Chooses the next adjacent cell that minimizes remaining distance to the exit.

        Constraints:
          - Prevents immediate backtracking to path_history[-2].
          - Assumes free flow: chooses the adjacent cell strictly minimizing remaining
            distance without proactively dodging other agents (cell conflicts are
            resolved by MovementArbitrator).
          - If no valid neighbor strictly reduces distance, the agent waits (current_pos).
        """
        current_pos = agent.current_pos
        if current_pos not in grid.graph:
            return current_pos

        backtrack_node: tuple[int, int] | None = (
            agent.path_history[-2] if len(agent.path_history) >= 2 else None
        )

        current_dist = dist_map.get(current_pos, math.inf)
        best_neighbor: tuple[int, int] | None = None
        best_dist = current_dist

        for neighbor in grid.get_neighbors(current_pos):
            if neighbor == backtrack_node:
                continue
            neighbor_dist = dist_map.get(neighbor, math.inf)
            if neighbor_dist < best_dist - 1e-9:
                best_dist = neighbor_dist
                best_neighbor = neighbor

        return best_neighbor if best_neighbor is not None else current_pos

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
        del hazards  # Hazards are removed as impassable cells from grid.graph

        requested_moves: dict[Agent, tuple[int, int]] = {}
        active_agents = [a for a in agents if not a.is_evacuated]

        if not exits:
            for agent in active_agents:
                requested_moves[agent] = agent.current_pos
            return requested_moves

        if self._cached_dist_map is None or self._cached_assigned_exits is None:
            self._cached_dist_map, self._cached_assigned_exits = self.run_dijkstra_super_node(
                grid, exits, self.weight_attr
            )

        dist_map = self._cached_dist_map
        assigned_exits = self._cached_assigned_exits

        for agent in active_agents:
            current_pos = agent.current_pos
            if current_pos not in grid.graph:
                requested_moves[agent] = current_pos
                continue

            assigned_exit = assigned_exits.get(current_pos)
            if assigned_exit is None or dist_map.get(current_pos, math.inf) == math.inf:
                requested_moves[agent] = current_pos
                continue

            agent.assigned_exit = assigned_exit
            requested_moves[agent] = self._get_next_hop(
                grid, agent, assigned_exit, dist_map
            )

        return requested_moves
