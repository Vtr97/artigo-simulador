from __future__ import annotations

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
    ) -> None:
        self._grid = grid_manager
        self._algorithm = algorithm
        self._agents = list(agents)
        self._exits = list(exits)
        self._hazards = list(hazards)

        self._arbitrator = MovementArbitrator()
        self._metrics = MetricsCollector(agents, exits, grid_manager)

        for obs in (obstacles or []):
            self._grid.add_obstacle(obs)

        # Exits and hazards are permanent; agents are transient.
        for entity in [*exits, *hazards, *agents]:
            self._grid.place_entity(entity)

        # Static risk mode: weights are computed once and remain fixed.
        self._grid.update_risk_map(hazards)

        self.current_tick: int = 0
        self._exit_map: dict[tuple[int, int], Exit] = {e.pos: e for e in exits}

    @property
    def _active_agents(self) -> list[Agent]:
        return [a for a in self._agents if not a.is_evacuated]

    def step(self) -> bool:
        """Advances the simulation by one tick.

        Returns False when all agents have evacuated (simulation is complete).
        """
        if not self._active_agents:
            return False

        # 1. Compute intended moves and record algorithm wall-clock time.
        t0 = time.perf_counter()
        requested = self._algorithm.compute_next_moves(
            self._grid, self._active_agents, self._exits, self._hazards
        )
        self._metrics.record_algorithm_time(time.perf_counter() - t0)

        # 2. Arbitrate conflicts (lower agent id wins).
        approved = self._arbitrator.resolve_conflicts(requested)

        # 3. Apply approved moves.
        for agent, new_pos in approved.items():
            old_pos = agent.current_pos

            if new_pos == old_pos:
                # Agent was blocked by arbitration — stays in place.
                # update_position is intentionally NOT called to avoid inflating
                # path_history and skewing the APS metric.
                continue

            if new_pos in self._exit_map:
                # Agent reaches the exit: occupies it for this tick (width=1),
                # then is evacuated at the end of the tick.
                self._grid.remove_entity(old_pos)
                agent.update_position(new_pos)  # include exit in path_history for APS
                self._exit_map[new_pos].evacuate(agent)
                self._metrics.notify_evacuation(self.current_tick, agent)
            else:
                # Normal movement to a free cell.
                self._grid.remove_entity(old_pos)
                agent.update_position(new_pos)
                self._grid.place_entity(agent)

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

        self._metrics.finalize()
        return self._metrics.get_summary(self._hazards)
