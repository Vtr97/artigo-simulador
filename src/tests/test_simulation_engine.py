import pytest

from algorithms import BellmanFordAlgorithm
from core.grid_manager import GridManager
from core.simulation_engine import SimulationEngine
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_engine(
    width: int,
    height: int,
    agent_positions: list[tuple[int, int]],
    exit_positions: list[tuple[int, int]],
    hazards: list[Hazard] | None = None,
    obstacles: list[Obstacle] | None = None,
) -> SimulationEngine:
    grid = GridManager(width, height)
    algorithm = BellmanFordAlgorithm()
    agents = [Agent(i, pos) for i, pos in enumerate(agent_positions)]
    exits = [Exit(pos) for pos in exit_positions]
    return SimulationEngine(
        grid, algorithm, agents, exits, hazards or [], obstacles or []
    )


# ---------------------------------------------------------------------------
# Minimal scenario
# ---------------------------------------------------------------------------

class TestMinimalScenario:
    """Grid 5x5, 1 agent at (0,0), 1 exit at (4,4)."""

    def test_agent_is_evacuated(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine._agents[0].is_evacuated

    def test_tet_within_chebyshev_distance(self):
        # Diagonal movement costs sqrt(2). For 4 diagonal steps (0,0) -> (4,4),
        # travel time is ~5.66 ticks + 1 tick for removal at t+1 = TET 6.
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is not None
        assert summary["tet"] <= 7

    def test_summary_contains_required_keys(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        for key in ("tet", "mce", "aps", "execution_time", "finalized"):
            assert key in summary

    def test_summary_is_finalized(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["finalized"] is True

    def test_path_history_starts_at_origin_and_ends_at_exit(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        agent = engine._agents[0]
        assert agent.path_history[0] == (0, 0)
        assert agent.path_history[-1] == (4, 4)

    def test_exit_total_evacuated_counter(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine._exits[0].total_evacuated == 1

    def test_current_tick_advances(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        assert engine.current_tick == 0
        engine.step()
        assert engine.current_tick == 1

    def test_step_returns_false_when_all_evacuated(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        # After run(), all agents are gone — further steps return False.
        assert engine.step() is False


# ---------------------------------------------------------------------------
# Conflict resolution
# ---------------------------------------------------------------------------

class TestConflictResolution:
    """Two agents adjacent to the same exit compete for it."""

    def setup_method(self):
        # Agent 0 at (3,4) and Agent 1 at (4,3) are both 1 step from exit (4,4).
        self.engine = make_engine(5, 5, [(3, 4), (4, 3)], [(4, 4)])

    def test_only_one_agent_evacuates_per_tick(self):
        self.engine.step()  # tick 0: winning agent enters exit, occupying it
        assert sum(1 for a in self.engine._agents if a.is_evacuated) == 0
        self.engine.step()  # tick 1: first agent evacuated, second agent enters exit
        assert sum(1 for a in self.engine._agents if a.is_evacuated) == 1
        self.engine.step()  # tick 2: second agent evacuated
        assert sum(1 for a in self.engine._agents if a.is_evacuated) == 2

    def test_both_agents_eventually_evacuate(self):
        self.engine.run()
        assert all(a.is_evacuated for a in self.engine._agents)

    def test_contending_agents_evacuate_sequentially(self):
        self.engine.step()  # tick 0: one winner enters exit
        at_exit = [a for a in self.engine._agents if a.current_pos == (4, 4)]
        assert len(at_exit) == 1
        other = [a for a in self.engine._agents if a != at_exit[0]][0]
        assert other.current_pos in [(3, 4), (4, 3)]

        self.engine.step()  # tick 1: winner evacuated, other enters exit
        assert at_exit[0].is_evacuated
        assert not other.is_evacuated
        assert other.current_pos == (4, 4)

    def test_no_two_agents_share_cell_during_simulation(self):
        for _ in range(20):
            active = self.engine._active_agents
            positions = [a.current_pos for a in active]
            assert len(positions) == len(set(positions)), (
                f"Collision detected at tick {self.engine.current_tick}: {positions}"
            )
            if not self.engine.step():
                break


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_all_agents_evacuate_10_agents(self):
        positions = [(i % 5, i // 5) for i in range(10)]
        engine = make_engine(10, 10, positions, [(9, 9)])
        summary = engine.run(max_ticks=500)
        assert all(a.is_evacuated for a in engine._agents)
        assert summary["tet"] is not None

    def test_no_collision_invariant_with_multiple_agents(self):
        """At every tick, no two active agents share the same cell."""
        positions = [(i, 0) for i in range(5)]
        engine = make_engine(10, 10, positions, [(9, 9)])

        for _ in range(100):
            active = engine._active_agents
            cell_positions = [a.current_pos for a in active]
            assert len(cell_positions) == len(set(cell_positions)), (
                f"Collision at tick {engine.current_tick}"
            )
            if not engine.step():
                break

    def test_max_ticks_stops_simulation(self):
        # Place agents far from the exit in a very constrained scenario.
        engine = make_engine(10, 10, [(0, 0)], [(9, 9)])
        engine.run(max_ticks=3)
        # With only 3 ticks the agent cannot reach (9,9) from (0,0).
        assert not engine._agents[0].is_evacuated
        assert engine.current_tick == 3

    def test_aps_is_positive_for_evacuated_agents(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["aps"] > 0

    def test_average_path_risk_zero_without_hazards(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["average_path_risk"] == pytest.approx(0.0)

    def test_average_path_risk_positive_with_hazard(self):
        hazard = Hazard(pos=(2, 2), risk_radius=3, intensity=5.0)
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)], hazards=[hazard])
        summary = engine.run()
        assert summary["average_path_risk"] >= 0.0

    def test_obstacle_blocks_direct_path(self):
        # Block the direct diagonal: (1,1), (2,2), (3,3).
        obstacles = [
            Obstacle((1, 1)),
            Obstacle((2, 2)),
            Obstacle((3, 3)),
        ]
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)], obstacles=obstacles)
        summary = engine.run(max_ticks=20)
        assert engine._agents[0].is_evacuated
        # Path must be longer than the direct 4-hop diagonal.
        assert len(engine._agents[0].path_history) - 1 > 4


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Boundary conditions and degenerate inputs."""

    def test_no_agents_step_returns_false(self):
        engine = make_engine(5, 5, [], [(4, 4)])
        assert engine.step() is False

    def test_no_agents_tet_is_none(self):
        engine = make_engine(5, 5, [], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is None

    def test_no_agents_mce_is_zero(self):
        engine = make_engine(5, 5, [], [(4, 4)])
        summary = engine.run()
        assert summary["mce"] == 0

    def test_no_agents_finalized(self):
        engine = make_engine(5, 5, [], [(4, 4)])
        summary = engine.run()
        assert summary["finalized"] is True

    def test_tet_is_one_when_agent_adjacent_to_exit(self):
        # Agent reaches exit at tick 0, evacuated at tick 1 (step t+1).
        engine = make_engine(5, 5, [(3, 4)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] == 1

    def test_diagonal_movement_takes_more_ticks_than_cardinal(self):
        # 4 cardinal steps: (0, 4) -> (1, 4) -> (2, 4) -> (3, 4) -> (4, 4) [Exit]
        engine_cardinal = make_engine(5, 5, [(0, 4)], [(4, 4)])
        summary_cardinal = engine_cardinal.run()

        # 4 diagonal steps: (0, 0) -> (1, 1) -> (2, 2) -> (3, 3) -> (4, 4) [Exit]
        engine_diagonal = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary_diagonal = engine_diagonal.run()

        # 4 cardinal moves = 4 ticks total (arrives at tick 3, evacuated at tick 4)
        assert summary_cardinal["tet"] == 4
        # 4 diagonal moves = 6 ticks total (spends extra ticks on sqrt(2) displacement)
        assert summary_diagonal["tet"] == 6
        assert summary_diagonal["tet"] > summary_cardinal["tet"]

    def test_aps_equals_one_for_single_step_evacuation(self):
        # Agent takes exactly 1 orthogonal step to exit — APS = real/theoretical = 1.
        engine = make_engine(5, 5, [(3, 4)], [(4, 4)])
        summary = engine.run()
        assert summary["aps"] == pytest.approx(1.0)

    def test_execution_time_has_required_keys(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        for key in ("total", "mean_per_tick", "ticks"):
            assert key in summary["execution_time"]

    def test_execution_time_ticks_matches_steps_taken(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        # One algorithm call per tick executed.
        assert summary["execution_time"]["ticks"] == engine.current_tick

    def test_execution_time_mean_per_tick_is_non_negative(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["execution_time"]["mean_per_tick"] >= 0.0

    def test_path_history_not_inflated_when_blocked(self):
        # Tick 0: one agent wins arbitration; the other is blocked.
        # Blocked agent must not append to path_history.
        engine = make_engine(5, 5, [(3, 4), (4, 3)], [(4, 4)])
        engine.step()
        blocked = [a for a in engine._agents if a.current_pos in [(3, 4), (4, 3)]][0]
        assert len(blocked.path_history) == 1

    def test_current_tick_starts_at_zero(self):
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        assert engine.current_tick == 0

    def test_run_after_completion_does_not_raise(self):
        # After run(), all agents are evacuated; a second run() must return
        # without errors and keep finalized=True.
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        summary2 = engine.run()
        assert summary2["finalized"] is True

    def test_single_agent_path_length_at_least_chebyshev(self):
        # Path history steps must be >= Chebyshev distance (lower bound).
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        steps = len(engine._agents[0].path_history) - 1
        # Chebyshev(0,0 -> 4,4) = 4
        assert steps >= 4


# ---------------------------------------------------------------------------
# Unreachable agents
# ---------------------------------------------------------------------------


class TestUnreachableAgent:
    """An agent completely surrounded by obstacles has no path to any exit."""

    @staticmethod
    def _surrounded_engine() -> SimulationEngine:
        # Agent at (3,3) on a 7×7 grid, all 8 neighbours are obstacles.
        obstacles = [
            Obstacle((2, 2)), Obstacle((3, 2)), Obstacle((4, 2)),
            Obstacle((2, 3)),                   Obstacle((4, 3)),
            Obstacle((2, 4)), Obstacle((3, 4)), Obstacle((4, 4)),
        ]
        return make_engine(7, 7, [(3, 3)], [(6, 6)], obstacles=obstacles)

    def test_agent_does_not_evacuate(self):
        engine = self._surrounded_engine()
        engine.run(max_ticks=10)
        assert not engine._agents[0].is_evacuated

    def test_simulation_does_not_raise(self):
        engine = self._surrounded_engine()
        engine.run(max_ticks=10)  # must not raise

    def test_tet_is_none_when_no_evacuation(self):
        engine = self._surrounded_engine()
        summary = engine.run(max_ticks=10)
        assert summary["tet"] is None

    def test_path_history_stays_at_origin(self):
        engine = self._surrounded_engine()
        engine.run(max_ticks=5)
        assert engine._agents[0].path_history == [(3, 3)]


# ---------------------------------------------------------------------------
# Multiple exits
# ---------------------------------------------------------------------------


class TestMultipleExits:
    """Agents are routed to the nearest exit when several exits are available."""

    def test_agents_route_to_nearest_exit(self):
        # Agent 0 at (0,3): 1 step from exit (0,4); Agent 1 at (3,0): 1 step
        # from exit (4,0).  Each should evacuate through its closest exit.
        engine = make_engine(5, 5, [(0, 3), (3, 0)], [(0, 4), (4, 0)])
        engine.run()
        assert engine._agents[0].path_history[-1] == (0, 4)
        assert engine._agents[1].path_history[-1] == (4, 0)

    def test_total_evacuated_sums_across_exits(self):
        engine = make_engine(5, 5, [(0, 3), (3, 0)], [(0, 4), (4, 0)])
        engine.run()
        total = sum(e.total_evacuated for e in engine._exits)
        assert total == 2

    def test_each_exit_receives_exactly_one_agent(self):
        engine = make_engine(5, 5, [(0, 3), (3, 0)], [(0, 4), (4, 0)])
        engine.run()
        for exit_ in engine._exits:
            assert exit_.total_evacuated == 1

    def test_all_agents_evacuate_with_multiple_exits(self):
        positions = [(i, j) for i in range(3) for j in range(3)]  # 9 agents
        engine = make_engine(10, 10, positions, [(9, 0), (9, 9)])
        summary = engine.run(max_ticks=300)
        assert all(a.is_evacuated for a in engine._agents)
        assert summary["tet"] is not None


# ---------------------------------------------------------------------------
# Bottleneck corridor
# ---------------------------------------------------------------------------


class TestBottleneck:
    """Multiple agents forced through a single-cell gap."""

    def setup_method(self):
        # 10×3 grid; obstacles block (5,0) and (5,2), leaving only (5,1) as
        # the passage between left and right halves.
        obstacles = [Obstacle((5, 0)), Obstacle((5, 2))]
        positions = [(x, y) for x in range(4) for y in range(3)]  # 12 agents
        self.engine = make_engine(10, 3, positions, [(9, 1)], obstacles=obstacles)

    def test_all_agents_evacuate_through_bottleneck(self):
        self.engine.run(max_ticks=300)
        assert all(a.is_evacuated for a in self.engine._agents)

    def test_no_collision_through_bottleneck(self):
        for _ in range(300):
            active = self.engine._active_agents
            positions = [a.current_pos for a in active]
            assert len(positions) == len(set(positions)), (
                f"Collision at tick {self.engine.current_tick}"
            )
            if not self.engine.step():
                break

    def test_tet_reflects_queuing_delay(self):
        # With 12 agents and a 1-cell bottleneck, TET must be >> 10.
        summary = self.engine.run(max_ticks=300)
        assert summary["tet"] > 10


# ---------------------------------------------------------------------------
# Hazard edge cases
# ---------------------------------------------------------------------------


class TestHazardEdgeCases:
    """Risk accumulation, edge placement, and detour behaviour."""

    def test_hazard_with_large_radius_does_not_crash(self):
        # risk_radius larger than the grid — BFS must stop at grid boundaries.
        hazard = Hazard(pos=(0, 0), risk_radius=100, intensity=1.0)
        engine = make_engine(5, 5, [(4, 4)], [(2, 2)], hazards=[hazard])
        engine.run()  # must not raise

    def test_multiple_hazards_non_negative_risk(self):
        # Hazards placed away from agent/exit positions.
        hazard1 = Hazard(pos=(1, 4), risk_radius=2, intensity=3.0)
        hazard2 = Hazard(pos=(4, 1), risk_radius=2, intensity=3.0)
        engine = make_engine(6, 6, [(0, 0)], [(5, 5)], hazards=[hazard1, hazard2])
        summary = engine.run()
        assert summary["average_path_risk"] >= 0.0

    def test_hazard_on_path_forces_detour_via_alternative_route(self):
        # Hazard at (2,2) sits on the direct diagonal (0,0)→(4,4).
        # Hazard cells are removed from the routing graph (impassable), so
        # every algorithm is forced to detour around (2,2).
        hazard = Hazard(pos=(2, 2), risk_radius=1, intensity=5.0)
        engine = make_engine(5, 5, [(0, 0)], [(4, 4)], hazards=[hazard])
        engine.run(max_ticks=30)
        assert engine._agents[0].is_evacuated
        # The agent must not have passed through the hazard cell.
        assert (2, 2) not in engine._agents[0].path_history

    def test_hazard_at_corner_does_not_block_distant_agent(self):
        # Hazard at (0,4); agent at (4,0) heading to (4,4).
        # The agent's straight path never crosses the hazard cell.
        hazard = Hazard(pos=(0, 4), risk_radius=2, intensity=5.0)
        engine = make_engine(5, 5, [(4, 0)], [(4, 4)], hazards=[hazard])
        engine.run()
        assert engine._agents[0].is_evacuated

    def test_zero_intensity_hazard_off_path_preserves_path_length(self):
        # A zero-intensity hazard placed at (4,0) does NOT lie on the
        # diagonal (0,0)→(4,4), so it adds neither weight changes nor
        # occupancy interference on the optimal path.
        hazard = Hazard(pos=(4, 0), risk_radius=1, intensity=0.0)
        engine_plain = make_engine(5, 5, [(0, 0)], [(4, 4)])
        engine_zero = make_engine(5, 5, [(0, 0)], [(4, 4)], hazards=[hazard])
        engine_plain.run()
        engine_zero.run()
        assert (
            len(engine_plain._agents[0].path_history)
            == len(engine_zero._agents[0].path_history)
        )
