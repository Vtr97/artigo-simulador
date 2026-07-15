from __future__ import annotations

import math

import networkx as nx

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard

from .base import IEvacuationAlgorithm


class BellmanFordAlgorithm(IEvacuationAlgorithm):
    def __init__(self) -> None:
        # Distance and predecessor maps are computed once on the first tick and
        # reused for the entire simulation, since the risk map is static.
        self._cached_dist: dict[Exit, dict[tuple[int, int], float]] | None = None
        self._cached_pred: dict[Exit, dict[tuple[int, int], tuple[int, int] | None]] | None = None

    @staticmethod
    def _run_bellman_ford(
        graph: nx.DiGraph,
        source: tuple[int, int],
    ) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], tuple[int, int] | None]]:
        """Runs Bellman-Ford on a directed weighted graph.

        Returns:
            dist: shortest known distance from source to every node
            pred: predecessor map in the shortest-path tree
        """
        dist: dict[tuple[int, int], float] = {node: math.inf for node in graph.nodes}
        pred: dict[tuple[int, int], tuple[int, int] | None] = {
            node: None for node in graph.nodes
        }
        dist[source] = 0.0

        node_count = len(graph.nodes)
        for _ in range(node_count - 1):
            any_relaxed = False
            for u, v, data in graph.edges(data=True):
                if dist[u] == math.inf:
                    continue
                weight = float(data.get("base_weight", 1.0))
                if dist[u] + weight < dist[v]:
                    dist[v] = dist[u] + weight
                    pred[v] = u
                    any_relaxed = True

            if not any_relaxed:
                break

        for u, v, data in graph.edges(data=True):
            if dist[u] == math.inf:
                continue
            weight = float(data.get("base_weight", 1.0))
            if dist[u] + weight < dist[v]:
                raise ValueError("Negative-weight cycle detected in graph")

        return dist, pred

    def _build_per_exit_maps(
        self,
        grid: GridManager,
        exits: list[Exit],
    ) -> tuple[
        dict[Exit, dict[tuple[int, int], float]],
        dict[Exit, dict[tuple[int, int], tuple[int, int] | None]],
    ]:
        reversed_graph = grid.graph.reverse(copy=True)
        per_exit_dist: dict[Exit, dict[tuple[int, int], float]] = {}
        per_exit_pred: dict[Exit, dict[tuple[int, int], tuple[int, int] | None]] = {}

        for exit_ in exits:
            if exit_.pos not in reversed_graph:
                continue
            dist, pred = self._run_bellman_ford(reversed_graph, exit_.pos)
            per_exit_dist[exit_] = dist
            per_exit_pred[exit_] = pred

        return per_exit_dist, per_exit_pred

    @staticmethod
    def _select_best_exit(
        current_pos: tuple[int, int],
        exits: list[Exit],
        per_exit_dist: dict[Exit, dict[tuple[int, int], float]],
    ) -> tuple[Exit | None, float]:
        best_exit: Exit | None = None
        best_dist = math.inf

        for exit_ in exits:
            dist_map = per_exit_dist.get(exit_)
            if dist_map is None:
                continue
            candidate_dist = dist_map.get(current_pos, math.inf)
            if candidate_dist < best_dist:
                best_dist = candidate_dist
                best_exit = exit_

        return best_exit, best_dist

    @staticmethod
    def _get_backtrack_node(agent: Agent) -> tuple[int, int] | None:
        if len(agent.path_history) < 2:
            return None
        return agent.path_history[-2]

    @staticmethod
    def _is_blocked_by_occupancy(
        grid: GridManager,
        node: tuple[int, int],
        target_exit: Exit,
    ) -> bool:
        if node == target_exit.pos:
            return False
        return isinstance(grid.occupancyMap.get(node), Agent)

    def _choose_alternative_without_backtracking(
        self,
        grid: GridManager,
        current_pos: tuple[int, int],
        backtrack_node: tuple[int, int],
        dist_map: dict[tuple[int, int], float],
        target_exit: Exit,
    ) -> tuple[int, int] | None:
        best_alternative: tuple[int, int] | None = None
        best_alternative_dist = math.inf

        for neighbor in grid.get_neighbors(current_pos):
            if neighbor == backtrack_node:
                continue
            if self._is_blocked_by_occupancy(grid, neighbor, target_exit):
                continue
            neighbor_dist = dist_map.get(neighbor, math.inf)
            if neighbor_dist < best_alternative_dist:
                best_alternative_dist = neighbor_dist
                best_alternative = neighbor

        return best_alternative

    def _compute_move_for_agent(
        self,
        grid: GridManager,
        agent: Agent,
        exits: list[Exit],
        per_exit_dist: dict[Exit, dict[tuple[int, int], float]],
        per_exit_pred: dict[Exit, dict[tuple[int, int], tuple[int, int] | None]],
    ) -> tuple[int, int]:
        current_pos = agent.current_pos
        if current_pos not in grid.graph:
            return current_pos

        best_exit, best_dist = self._select_best_exit(current_pos, exits, per_exit_dist)
        if best_exit is None or best_dist == math.inf:
            return current_pos

        agent.assigned_exit = best_exit
        next_hop = per_exit_pred[best_exit].get(current_pos)
        if next_hop is None:
            return current_pos

        backtrack_node = self._get_backtrack_node(agent)
        if backtrack_node is not None and next_hop == backtrack_node:
            next_hop = self._choose_alternative_without_backtracking(
                grid=grid,
                current_pos=current_pos,
                backtrack_node=backtrack_node,
                dist_map=per_exit_dist[best_exit],
                target_exit=best_exit,
            )

        if next_hop is None:
            return current_pos
        if self._is_blocked_by_occupancy(grid, next_hop, best_exit):
            return current_pos

        return next_hop

    def compute_next_moves(
        self,
        grid: GridManager,
        agents: list[Agent],
        exits: list[Exit],
        hazards: list[Hazard],
    ) -> dict[Agent, tuple[int, int]]:
        del hazards
        requested_moves: dict[Agent, tuple[int, int]] = {}

        if not exits:
            for agent in agents:
                if agent.is_evacuated:
                    continue
                requested_moves[agent] = agent.current_pos
            return requested_moves

        if self._cached_dist is None:
            self._cached_dist, self._cached_pred = self._build_per_exit_maps(grid, exits)

        per_exit_dist = self._cached_dist
        per_exit_pred = self._cached_pred

        for agent in agents:
            if agent.is_evacuated:
                continue

            requested_moves[agent] = self._compute_move_for_agent(
                grid=grid,
                agent=agent,
                exits=exits,
                per_exit_dist=per_exit_dist,
                per_exit_pred=per_exit_pred,
            )

        return requested_moves