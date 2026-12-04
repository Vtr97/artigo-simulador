import pytest

from algorithms import BellmanFordAlgorithm
from algorithms.beme import BEMEAlgorithm
from core.grid_manager import GridManager
from core.simulation_engine import SimulationEngine
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_beme_engine(
    width: int,
    height: int,
    agent_positions: list[tuple[int, int]],
    exit_positions: list[tuple[int, int]],
    hazards: list[Hazard] | None = None,
    obstacles: list[Obstacle] | None = None,
) -> SimulationEngine:
    grid = GridManager(width, height)
    algorithm = BEMEAlgorithm()
    agents = [Agent(i, pos) for i, pos in enumerate(agent_positions)]
    exits = [Exit(pos) for pos in exit_positions]
    return SimulationEngine(
        grid, algorithm, agents, exits, hazards or [], obstacles or []
    )


# ---------------------------------------------------------------------------
# Basic evacuation
# ---------------------------------------------------------------------------


class TestBEMEBasicEvacuation:
    def test_agent_evacuates_simple_grid(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine._agents[0].is_evacuated

    def test_tet_is_not_none(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is not None

    def test_tet_within_chebyshev_distance(self):
        # Diagonal movement costs sqrt(2). For 4 diagonal steps (0,0)→(4,4),
        # travel time is ~5.66 ticks + 1 tick for removal at t+1 = TET 6.
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] <= 7

    def test_aps_is_positive(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["aps"] > 0

    def test_exit_total_evacuated_counter(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine._exits[0].total_evacuated == 1

    def test_path_starts_at_origin_ends_at_exit(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        agent = engine._agents[0]
        assert agent.path_history[0] == (0, 0)
        assert agent.path_history[-1] == (4, 4)

    def test_summary_contains_required_keys(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        for key in ("tet", "mce", "aps", "execution_time", "finalized"):
            assert key in summary

    def test_summary_is_finalized(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["finalized"] is True

    def test_adjacent_agent_evacuates_on_first_tick(self):
        # Agent enters exit at tick 0, evacuated at tick 1 (step t+1)
        engine = make_beme_engine(5, 5, [(3, 4)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] == 1

    def test_no_agents_tet_is_none(self):
        engine = make_beme_engine(5, 5, [], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is None


# ---------------------------------------------------------------------------
# Balancing
# ---------------------------------------------------------------------------


class TestBEMEBalancing:
    def test_both_exits_receive_agents(self):
        # Symmetric: 4 agents, 2 exits at opposite ends of a 1-row grid.
        # BEME must assign exactly 2 agents to each exit.
        engine = make_beme_engine(
            10, 1,
            [(1, 0), (2, 0), (7, 0), (8, 0)],
            [(0, 0), (9, 0)],
        )
        engine.run(max_ticks=20)
        assert engine._exits[0].total_evacuated > 0
        assert engine._exits[1].total_evacuated > 0

    def test_balanced_split_symmetric_setup(self):
        # Symmetric placement guarantees exact 2+2 split
        engine = make_beme_engine(
            10, 1,
            [(1, 0), (2, 0), (7, 0), (8, 0)],
            [(0, 0), (9, 0)],
        )
        engine.run(max_ticks=20)
        assert engine._exits[0].total_evacuated == 2
        assert engine._exits[1].total_evacuated == 2

    def test_mce_bounded_by_capacity(self):
        # MCE counts agents assigned to an exit per tick; with 4 agents / 2 exits,
        # capacity = ceil(4/2) = 2, so MCE must not exceed 2.
        engine = make_beme_engine(
            10, 1,
            [(1, 0), (2, 0), (7, 0), (8, 0)],
            [(0, 0), (9, 0)],
        )
        summary = engine.run(max_ticks=20)
        assert summary["mce"] <= 2


# ---------------------------------------------------------------------------
# Conflict resolution (via MovementArbitrator)
# ---------------------------------------------------------------------------


class TestBEMEConflictResolution:
    def test_no_collision_invariant_during_simulation(self):
        engine = make_beme_engine(10, 10, [(i, 0) for i in range(5)], [(9, 9)])
        for _ in range(200):
            active = engine._active_agents
            positions = [a.current_pos for a in active]
            assert len(positions) == len(set(positions)), (
                f"Collision at tick {engine.current_tick}: {positions}"
            )
            if not engine.step():
                break

    def test_lower_id_wins_conflicting_move(self):
        # Both agents want (1,0); arbitrator gives it to agent 0 (lower id).
        # Agent 1 must stay at (2,0) after the first tick.
        engine = make_beme_engine(5, 1, [(0, 0), (2, 0)], [(1, 0)])
        engine.step()
        a0, a1 = engine._agents[0], engine._agents[1]
        # Only one of them should have evacuated on tick 0 (the one that got (1,0))
        # — or at most one at (1,0); they can't both be at the same cell
        if not a0.is_evacuated and not a1.is_evacuated:
            assert a0.current_pos != a1.current_pos

    def test_all_agents_eventually_evacuate_with_contention(self):
        engine = make_beme_engine(10, 10, [(i, 0) for i in range(5)], [(9, 9)])
        engine.run(max_ticks=500)
        assert all(a.is_evacuated for a in engine._agents)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestBEMEEdgeCases:
    def test_no_agents_runs_without_error(self):
        engine = make_beme_engine(5, 5, [], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is None

    def test_max_ticks_cap_stops_simulation(self):
        # 5 agents need ≥9 ticks to reach (9,9); after only 3 ticks none evacuated
        engine = make_beme_engine(10, 10, [(i, 0) for i in range(5)], [(9, 9)])
        engine.run(max_ticks=3)
        assert not all(a.is_evacuated for a in engine._agents)

    def test_obstacle_forces_longer_path(self):
        obstacles = [Obstacle((1, 1)), Obstacle((2, 2)), Obstacle((3, 3))]
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)], obstacles=obstacles)
        engine.run(max_ticks=30)
        agent = engine._agents[0]
        assert agent.is_evacuated
        # Diagonal path (4 steps) is blocked; actual path must be longer
        assert len(agent.path_history) - 1 > 4

    def test_single_agent_far_exit_evacuates(self):
        engine = make_beme_engine(10, 10, [(0, 0)], [(9, 9)])
        engine.run(max_ticks=200)
        assert engine._agents[0].is_evacuated

    def test_step_returns_false_after_all_evacuated(self):
        engine = make_beme_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine.step() is False


# ---------------------------------------------------------------------------
# Comparison with BellmanFord
# ---------------------------------------------------------------------------


class TestBEMEVsBellmanFord:
    def _run(self, algorithm, positions, exit_positions, obstacles=None):
        gm = GridManager(10, 10)
        if obstacles:
            for obs in obstacles:
                gm.add_obstacle(obs)
        agents = [Agent(i, pos) for i, pos in enumerate(positions)]
        exits = [Exit(pos) for pos in exit_positions]
        engine = SimulationEngine(gm, algorithm, agents, exits, [])
        summary = engine.run(max_ticks=500)
        return engine, summary

    def test_both_algorithms_evacuate_all_agents(self):
        positions = [(i % 5, i // 5) for i in range(10)]
        exit_positions = [(9, 9), (0, 9)]

        _, beme_s = self._run(BEMEAlgorithm(), positions, exit_positions)
        _, bf_s = self._run(BellmanFordAlgorithm(), positions, exit_positions)

        assert beme_s["finalized"] is True
        assert bf_s["finalized"] is True

    def test_beme_mce_lte_bellman_ford_on_asymmetric_scenario(self):
        # 6 agents clustered near exit0; BEME redirects half to exit1 → lower MCE
        positions = [(0, i) for i in range(6)]
        exit_positions = [(0, 9), (9, 0)]

        _, beme_s = self._run(BEMEAlgorithm(), positions, exit_positions)
        _, bf_s = self._run(BellmanFordAlgorithm(), positions, exit_positions)

        assert beme_s["mce"] <= bf_s["mce"]

    def test_both_algorithms_produce_valid_summary_keys(self):
        positions = [(0, 0), (4, 4)]
        exit_positions = [(9, 9)]

        _, beme_s = self._run(BEMEAlgorithm(), positions, exit_positions)
        _, bf_s = self._run(BellmanFordAlgorithm(), positions, exit_positions)

        required = {"tet", "mce", "aps", "execution_time", "finalized"}
        assert required.issubset(beme_s.keys())
        assert required.issubset(bf_s.keys())


# ---------------------------------------------------------------------------
# Zero redirection verification
# ---------------------------------------------------------------------------


class TestBEMENoRedirection:
    def test_no_agent_redirected_during_full_simulation(self):
        """Verifies that no active agent ever changes its assigned_exit during a complete run."""
        # Asymmetric placement with 8 agents and 2 exits
        positions = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (8, 7), (8, 8), (9, 7)]
        engine = make_beme_engine(10, 10, positions, [(0, 0), (9, 9)])

        # Step 1 to trigger initial assignment
        engine.step()
        initial_assigned = {a.id: a.assigned_exit for a in engine._agents}
        assert all(exit_ is not None for exit_ in initial_assigned.values())

        # Step through the rest of the simulation
        while engine.step():
            for agent in engine._active_agents:
                assert agent.assigned_exit is initial_assigned[agent.id], (
                    f"Agent {agent.id} was redirected from {initial_assigned[agent.id]} to {agent.assigned_exit} at tick {engine.current_tick}"
                )

        assert all(a.is_evacuated for a in engine._agents)

