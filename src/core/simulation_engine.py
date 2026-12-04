from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from core.grid_manager import GridManager
from core.movement_arbitrator import MovementArbitrator
from entities import Agent, Exit, Hazard, Obstacle
from utils.metrics_collector import MetricsCollector

if TYPE_CHECKING:
    from algorithms.base import IEvacuationAlgorithm


class SimulationEngine:
    """Orchestrates the simulation tick loop between GridManager, algorithm,
    MovementArbitrator, and MetricsCollector."""

    def __init__(
        self,
        grid_manager: GridManager,
        algorithm: IEvacuationAlgorithm,
        agents: list[Agent],
        exits: list[Exit],
        hazards: list[Hazard],
        obstacles: list[Obstacle] | None = None,
        seed: int | None = None,
    ) -> None:
        self._grid = grid_manager
        self._algorithm = algorithm
        self._agents = list(agents)
        self._exits = list(exits)
        self._hazards = list(hazards)

        self._arbitrator = MovementArbitrator(seed=seed)
        self._metrics = MetricsCollector(agents, exits, grid_manager)

        for obs in (obstacles or []):
            self._grid.add_obstacle(obs)

        # Exits and agents occupy cells; hazards only affect edge weights.
        for entity in [*exits, *agents]:
            self._grid.place_entity(entity)

        # Static risk mode: weights are computed once and remain fixed.
        # Risk BFS must run before hazard cells are removed from the graph.
        self._grid.update_risk_map(hazards)
        for hazard in hazards:
            self._grid.make_impassable(hazard.pos)

        self.current_tick: int = 0
        self._exit_map: dict[tuple[int, int], Exit] = {e.pos: e for e in exits}
        self._pending_exit_removal: list[Agent] = []

    @property
    def _active_agents(self) -> list[Agent]:
        return [a for a in self._agents if not a.is_evacuated]

    def step(self) -> bool:
        """Advances the simulation by one tick following the 4-step sequence:
        1. Removal at exit from previous tick (scheduled for t+1).
        2. Algorithm execution & movement desire.
        3. Stochastic cell conflict resolution & movement execution with diagonal cost.
        4. Metric recording & scheduling exit removals.

        Returns False when all agents have evacuated (simulation is complete).
        """
        # Step 4 from previous tick / transition into step t:
        # Agents that reached an exit cell in tick t-1 are evacuated at tick t.
        for agent in self._pending_exit_removal:
            exit_node = agent.current_pos
            if exit_node in self._exit_map:
                self._exit_map[exit_node].evacuate(agent)
                self._grid.occupancyMap[exit_node] = self._exit_map[exit_node]
            self._metrics.notify_evacuation(self.current_tick, agent)
        self._pending_exit_removal.clear()

        # Check if simulation is complete
        if not self._active_agents:
            return False

        # Identify ready agents vs agents currently in diagonal transit
        ready_agents: list[Agent] = []
        busy_agents: list[Agent] = []
        for agent in self._active_agents:
            if agent.is_ready_to_move:
                ready_agents.append(agent)
            else:
                busy_agents.append(agent)

        # 1. Algorithm execution: query routes for ready agents
        requested: dict[Agent, tuple[int, int]] = {}
        if ready_agents:
            t0 = time.perf_counter()
            algo_requested = self._algorithm.compute_next_moves(
                self._grid, ready_agents, self._exits, self._hazards
            )
            self._metrics.record_algorithm_time(time.perf_counter() - t0)
            requested.update(algo_requested)
        else:
            self._metrics.record_algorithm_time(0.0)

        # 2. Movement desire:
        # Busy agents spend 1 tick finishing transit and desire to stay in current_pos
        for agent in busy_agents:
            agent.time_until_next_move -= 1.0
            requested[agent] = agent.current_pos

        # 3. Stochastic cell conflict resolution & occupancy check
        occupied_cells = set(self._grid.occupancyMap.keys())
        exit_cells = set(self._exit_map.keys())
        approved = self._arbitrator.resolve_conflicts(
            requested,
            occupied_cells=occupied_cells,
            exit_cells=exit_cells,
        )

        # Apply approved moves in two phases to support chain movement (conveyor belt)
        moving_agents: list[tuple[Agent, tuple[int, int]]] = []
        for agent, new_pos in approved.items():
            old_pos = agent.current_pos

            if new_pos == old_pos:
                # Agent stayed in place (blocked or finishing transit)
                continue

            # Calculate physical displacement cost: sqrt(2) if diagonal, 1.0 if cardinal
            dist = math.sqrt(2) if (new_pos[0] != old_pos[0] and new_pos[1] != old_pos[1]) else 1.0
            credit = max(0.0, -agent.time_until_next_move)
            effective_time = dist - credit
            agent.time_until_next_move = effective_time - 1.0

            self._grid.remove_entity(old_pos)
            agent.update_position(new_pos)
            moving_agents.append((agent, new_pos))

        for agent, new_pos in moving_agents:
            if new_pos in self._exit_map:
                self._grid.occupancyMap[new_pos] = self._exit_map[new_pos]
                if agent.is_ready_to_move:
                    self._pending_exit_removal.append(agent)
            else:
                self._grid.place_entity(agent)

        # Also check any busy agents currently sitting at an exit that just finished transit
        for agent in busy_agents:
            if (
                agent.current_pos in self._exit_map
                and agent.is_ready_to_move
                and agent not in self._pending_exit_removal
            ):
                self._pending_exit_removal.append(agent)

        # 4. Record snapshot for metrics.
        self._metrics.record_state(
            self.current_tick, self._agents, self._exits, self._grid
        )
        self.current_tick += 1
        return True

    def run(self, max_ticks: int = 10_000) -> dict:
        """Runs the simulation until all agents evacuate or max_ticks is reached.

        Returns a summary dict with performance metrics:
        tet, mce, aps, execution_time, average_path_risk, finalized.
        """
        while self.current_tick < max_ticks:
            if not self.step():
                break

        # Safety flush of any agents that reached an exit in the final tick
        for agent in self._pending_exit_removal:
            exit_node = agent.current_pos
            if exit_node in self._exit_map:
                self._exit_map[exit_node].evacuate(agent)
                self._grid.occupancyMap[exit_node] = self._exit_map[exit_node]
            self._metrics.notify_evacuation(self.current_tick, agent)
        self._pending_exit_removal.clear()

        self._metrics.finalize()
        return self._metrics.get_summary(self._hazards)

