from __future__ import annotations

import math
from collections import deque

import networkx as nx

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard


class MetricsCollector:
    def __init__(
        self,
        agents: list[Agent],
        exits: list[Exit],
        grid: GridManager,
    ) -> None:
        self._agents = list(agents)
        self._exits = list(exits)
        self._grid = grid

        self._evacuation_ticks: dict[int, int] = {}
        self._crowd_snapshots: list[int] = []
        self._algo_times: list[float] = []
        self._finalized = False

        self._theoretical_dist: dict[int, float] = self._build_theoretical_distances()

    def _build_theoretical_distances(self) -> dict[int, float]:
        distances: dict[int, float] = {}

        if not self._exits:
            for agent in self._agents:
                distances[agent.id] = math.inf
            return distances

        # Run Dijkstra once per exit on the reversed graph (O(K × E log V)),
        # then look up each agent's position — much cheaper than one Dijkstra
        # per (agent, exit) pair (O(N × K × E log V)).
        reversed_graph = self._grid.graph.reverse(copy=False)
        per_exit_dist: dict[object, dict[tuple[int, int], float]] = {}
        for exit_ in self._exits:
            if exit_.pos not in reversed_graph:
                continue
            lengths = nx.single_source_dijkstra_path_length(
                reversed_graph, exit_.pos, weight="base_weight"
            )
            per_exit_dist[exit_] = dict(lengths)

        for agent in self._agents:
            best = min(
                (per_exit_dist[e].get(agent.current_pos, math.inf) for e in per_exit_dist),
                default=math.inf,
            )
            distances[agent.id] = float(best)

        return distances

    def record_state(
        self,
        tick: int,
        agents: list[Agent],
        exits: list[Exit],
        grid: GridManager,
    ) -> None:
        del tick
        del grid

        if not exits:
            self._crowd_snapshots.append(0)
            return

        max_assigned = 0
        for exit_ in exits:
            assigned = sum(
                1
                for agent in agents
                if (not agent.is_evacuated and agent.assigned_exit is exit_)
            )
            if assigned > max_assigned:
                max_assigned = assigned

        self._crowd_snapshots.append(max_assigned)

    def record_algorithm_time(self, elapsed: float) -> None:
        self._algo_times.append(float(elapsed))

    def notify_evacuation(self, tick: int, agent: Agent) -> None:
        self._evacuation_ticks[agent.id] = tick

    def finalize(self) -> None:
        self._finalized = True

    def calculate_tet(self) -> int | None:
        if not self._evacuation_ticks:
            return None
        return max(self._evacuation_ticks.values())

    def calculate_mce(self) -> int:
        if not self._crowd_snapshots:
            return 0
        return max(self._crowd_snapshots)

    def calculate_execution_time(self) -> dict[str, float | int]:
        ticks = len(self._algo_times)
        total = float(sum(self._algo_times))
        mean = total / ticks if ticks else 0.0
        return {
            "total": total,
            "mean_per_tick": mean,
            "ticks": ticks,
        }

    def calculate_aps(self) -> float:
        stretches: list[float] = []

        for agent in self._agents:
            if not agent.is_evacuated:
                continue
            theoretical = self._theoretical_dist.get(agent.id, math.inf)
            if theoretical in (0.0, math.inf):
                continue
            real_dist = sum(
                math.dist(agent.path_history[i], agent.path_history[i + 1])
                for i in range(len(agent.path_history) - 1)
            )
            stretches.append(real_dist / theoretical)

        if not stretches:
            return 0.0
        return float(sum(stretches) / len(stretches))

    def _build_risk_map(
        self,
        nodes: set[tuple[int, int]],
        hazards: list[Hazard],
    ) -> dict[tuple[int, int], float]:
        risk_map: dict[tuple[int, int], float] = {node: 0.0 for node in nodes}
        graph = self._grid.graph

        for hazard in hazards:
            if hazard.pos in graph:
                queue: deque[tuple[tuple[int, int], int]] = deque([(hazard.pos, 0)])
                visited: set[tuple[int, int]] = {hazard.pos}
            else:
                # Hazard cell was removed from the graph (impassable).
                # Seed graph-present neighbours at hop 1 so risk still propagates.
                queue = deque()
                visited = {hazard.pos}
                hx, hy = hazard.pos
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (hx + dx, hy + dy)
                        if nb in graph:
                            visited.add(nb)
                            queue.append((nb, 1))

            while queue:
                node, hops = queue.popleft()

                if hops > 0 and node in nodes:
                    d = math.dist(node, hazard.pos)
                    if d > 0:
                        risk_map[node] += hazard.intensity / (d ** 3)

                if hops >= hazard.risk_radius:
                    continue

                for neighbor in graph.neighbors(node):
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
                    queue.append((neighbor, hops + 1))

        return risk_map

    def calculate_average_risk(self, hazards: list[Hazard]) -> float:
        if not self._agents:
            return 0.0

        unique_nodes: set[tuple[int, int]] = set()
        for agent in self._agents:
            unique_nodes.update(agent.path_history)

        if not unique_nodes:
            return 0.0

        risk_map = self._build_risk_map(unique_nodes, hazards)
        per_agent_risk: list[float] = []

        for agent in self._agents:
            total = 0.0
            for node in agent.path_history:
                total += risk_map.get(node, 0.0)
            per_agent_risk.append(total)

        if not per_agent_risk:
            return 0.0

        return float(sum(per_agent_risk) / len(per_agent_risk))

    def get_summary(self, hazards: list[Hazard] | None = None) -> dict[str, object]:
        summary: dict[str, object] = {
            "tet": self.calculate_tet(),
            "mce": self.calculate_mce(),
            "aps": self.calculate_aps(),
            "execution_time": self.calculate_execution_time(),
            "finalized": self._finalized,
        }

        if hazards is not None:
            summary["average_path_risk"] = self.calculate_average_risk(hazards)

        return summary
