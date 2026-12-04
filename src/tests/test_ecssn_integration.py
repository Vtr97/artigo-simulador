import math

import pytest

from algorithms import BellmanFordAlgorithm
from algorithms.ecssn import ECSSNAlgorithm
from core.grid_manager import GridManager
from core.simulation_engine import SimulationEngine
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_ecssn_engine(
    width: int,
    height: int,
    agent_positions: list[tuple[int, int]],
    exit_positions: list[tuple[int, int]],
    hazards: list[Hazard] | None = None,
    obstacles: list[Obstacle] | None = None,
    num_safety_layers: int = 4,
) -> SimulationEngine:
    grid = GridManager(width, height)
    algorithm = ECSSNAlgorithm(num_safety_layers=num_safety_layers)
    agents = [Agent(i, pos) for i, pos in enumerate(agent_positions)]
    exits = [Exit(pos) for pos in exit_positions]
    return SimulationEngine(
        grid, algorithm, agents, exits, hazards or [], obstacles or []
    )


# ---------------------------------------------------------------------------
# Basic evacuation
# ---------------------------------------------------------------------------


class TestECSSNBasicEvacuation:
    def test_agent_evacuates_simple_grid(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine._agents[0].is_evacuated

    def test_tet_is_not_none(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is not None

    def test_tet_within_chebyshev_distance(self):
        # Diagonal movement costs sqrt(2). For 4 diagonal steps (0,0)→(4,4),
        # travel time is ~5.66 ticks + 1 tick for removal at t+1 = TET 6.
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] <= 7

    def test_aps_is_positive(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["aps"] > 0

    def test_exit_total_evacuated_counter(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine._exits[0].total_evacuated == 1

    def test_path_starts_at_origin_ends_at_exit(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        agent = engine._agents[0]
        assert agent.path_history[0] == (0, 0)
        assert agent.path_history[-1] == (4, 4)

    def test_summary_contains_required_keys(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        for key in ("tet", "mce", "aps", "execution_time", "finalized"):
            assert key in summary

    def test_summary_is_finalized(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["finalized"] is True

    def test_adjacent_agent_evacuates_on_first_tick(self):
        # Agent enters exit at tick 0, evacuated at tick 1 (step t+1)
        engine = make_ecssn_engine(5, 5, [(3, 4)], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] == 1

    def test_no_agents_tet_is_none(self):
        engine = make_ecssn_engine(5, 5, [], [(4, 4)])
        summary = engine.run()
        assert summary["tet"] is None


# ---------------------------------------------------------------------------
# Hazard avoidance
# ---------------------------------------------------------------------------


class TestECSSNWithHazards:
    def test_agent_evacuates_with_hazard_on_direct_path(self):
        # Hazard at center; agent must navigate around it.
        hazard = Hazard(pos=(2, 2), risk_radius=1, intensity=5.0)
        engine = make_ecssn_engine(5, 5, [(0, 2)], [(4, 2)], hazards=[hazard])
        engine.run(max_ticks=50)
        assert engine._agents[0].is_evacuated

    def test_path_avoids_safety_level_1_nodes(self):
        # Agent at corner (0,0), exit at opposite corner (4,4), hazard at center (2,2).
        # From (0,0), safe neighbors (1,0) and (0,1) have LOWER distanceMap than (0,0)
        # because the detour via row 0 or column 0 beats going through the hazard zone.
        # Passes 1/2 always find safe options, so level-1 nodes are never visited.
        hazard = Hazard(pos=(2, 2), risk_radius=1, intensity=5.0)
        algorithm = ECSSNAlgorithm(num_safety_layers=1)
        gm = GridManager(5, 5)
        agent = Agent(0, (0, 0))
        exit_ = Exit((4, 4))
        engine = SimulationEngine(gm, algorithm, [agent], [exit_], [hazard])
        engine.run(max_ticks=50)

        assert agent.is_evacuated

        safety_map = algorithm._build_safety_level_map(engine._grid, [hazard])
        level_1_nodes = {n for n, lvl in safety_map.items() if lvl == 1}

        for pos in agent.path_history:
            assert pos not in level_1_nodes, (
                f"Agent visited safety-level-1 node {pos}"
            )

    def test_average_path_risk_non_negative_with_hazard(self):
        hazard = Hazard(pos=(2, 2), risk_radius=2, intensity=5.0)
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)], hazards=[hazard])
        summary = engine.run()
        assert summary["average_path_risk"] >= 0.0

    def test_average_path_risk_zero_without_hazards(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        summary = engine.run()
        assert summary["average_path_risk"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Multi-agent
# ---------------------------------------------------------------------------


class TestECSSNMultiAgent:
    def test_no_collision_invariant_during_simulation(self):
        engine = make_ecssn_engine(10, 10, [(i, 0) for i in range(5)], [(9, 9)])
        for _ in range(200):
            active = engine._active_agents
            positions = [a.current_pos for a in active]
            assert len(positions) == len(set(positions)), (
                f"Collision at tick {engine.current_tick}: {positions}"
            )
            if not engine.step():
                break

    def test_all_10_agents_evacuate(self):
        positions = [(i % 5, i // 5) for i in range(10)]
        engine = make_ecssn_engine(10, 10, positions, [(9, 9)])
        engine.run(max_ticks=500)
        assert all(a.is_evacuated for a in engine._agents)

    def test_multi_exit_each_receives_nearest_agent(self):
        # Agent 0 at x=0 is nearest to exit at x=2; agent 1 at x=8 nearest to x=6.
        engine = make_ecssn_engine(9, 1, [(0, 0), (8, 0)], [(2, 0), (6, 0)])
        engine.run(max_ticks=20)
        assert engine._exits[0].total_evacuated == 1
        assert engine._exits[1].total_evacuated == 1

    def test_step_returns_false_after_all_evacuated(self):
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)])
        engine.run()
        assert engine.step() is False

    def test_obstacle_forces_longer_path(self):
        obstacles = [Obstacle((1, 1)), Obstacle((2, 2)), Obstacle((3, 3))]
        engine = make_ecssn_engine(5, 5, [(0, 0)], [(4, 4)], obstacles=obstacles)
        engine.run(max_ticks=30)
        agent = engine._agents[0]
        assert agent.is_evacuated
        assert len(agent.path_history) - 1 > 4  # longer than the blocked diagonal


# ---------------------------------------------------------------------------
# Comparison with BellmanFord (correctness parity)
# ---------------------------------------------------------------------------


class TestECSSNVsBellmanFord:
    def _run_with_algorithm(self, algorithm, positions, exit_positions, hazards):
        gm = GridManager(10, 10)
        agents = [Agent(i, pos) for i, pos in enumerate(positions)]
        exits = [Exit(pos) for pos in exit_positions]
        engine = SimulationEngine(gm, algorithm, agents, exits, hazards)
        summary = engine.run(max_ticks=500)
        return engine, summary

    def test_both_evacuate_all_agents_no_hazards(self):
        positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
        exit_positions = [(9, 9)]
        _, summary_bf = self._run_with_algorithm(
            BellmanFordAlgorithm(), positions, exit_positions, []
        )
        _, summary_ec = self._run_with_algorithm(
            ECSSNAlgorithm(), positions, exit_positions, []
        )
        assert summary_bf["tet"] is not None
        assert summary_ec["tet"] is not None

    def test_both_evacuate_all_agents_with_hazard(self):
        hazard = Hazard(pos=(4, 4), risk_radius=2, intensity=5.0)
        positions = [(0, 0), (1, 0), (0, 1), (2, 0)]
        exit_positions = [(9, 9)]
        engine_bf, _ = self._run_with_algorithm(
            BellmanFordAlgorithm(), positions, exit_positions, [hazard]
        )
        engine_ec, _ = self._run_with_algorithm(
            ECSSNAlgorithm(), positions, exit_positions, [hazard]
        )
        assert all(a.is_evacuated for a in engine_bf._agents)
        assert all(a.is_evacuated for a in engine_ec._agents)

    def test_ecssn_aps_is_finite_and_positive(self):
        positions = [(i % 3, i // 3) for i in range(9)]
        _, summary = self._run_with_algorithm(
            ECSSNAlgorithm(), positions, [(9, 9)], []
        )
        assert summary["aps"] > 0
        assert math.isfinite(summary["aps"])
