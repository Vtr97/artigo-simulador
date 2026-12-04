import math
import pytest

from algorithms.dijkstra import DijkstraAlgorithm
from algorithms.beme import BEMEAlgorithm
from algorithms.ecssn import ECSSNAlgorithm
from core.grid_manager import GridManager
from core.simulation_engine import SimulationEngine
from entities import Agent, Exit, Hazard, Obstacle


class TestDijkstraFreeFlow:
    def test_dijkstra_desires_shortest_path_ignoring_occupancy(self):
        """Dijkstra assumes free flow: desires the next shortest-path cell,
        even if an agent currently stands there."""
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        agent1 = Agent(id=1, pos=(0, 0))
        agent2 = Agent(id=2, pos=(1, 0))
        gm.place_entity(agent1)
        gm.place_entity(agent2)

        algo = DijkstraAlgorithm()
        moves = algo.compute_next_moves(gm, [agent1, agent2], [exit_], [])

        # Agent 2 desires (2, 0)
        assert moves[agent2] == (2, 0)
        # Agent 1 desires (1, 0) — free flow, does not proactively dodge
        assert moves[agent1] == (1, 0)

    def test_dijkstra_chain_movement_in_simulation(self):
        """Tests that two agents in line advance in chain (conveyor belt)
        in a single tick when the front cell is free."""
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        agent1 = Agent(id=1, pos=(0, 0))
        agent2 = Agent(id=2, pos=(1, 0))

        engine = SimulationEngine(gm, DijkstraAlgorithm(), [agent1, agent2], [exit_], [])
        # Step advances simulation by 1 tick
        engine.step()

        # Both agents advance simultaneously in chain:
        # Agent 2 moved from (1, 0) to (2, 0)
        # Agent 1 moved from (0, 0) to (1, 0)
        assert agent2.current_pos == (2, 0)
        assert agent1.current_pos == (1, 0)


class TestBEMEAllocatedRoute:
    def test_beme_routes_toward_allocated_exit_with_free_flow(self):
        """BEME assigns exit based on capacity and routes pedestrian toward that exit."""
        gm = GridManager(7, 1)
        exit_left = Exit((0, 0))
        exit_right = Exit((6, 0))
        # 2 agents: with NoP=2 and NoE=2, capacity per exit is ceil(2/2) = 1
        agent1 = Agent(id=1, pos=(2, 0))  # closer to left
        agent2 = Agent(id=2, pos=(4, 0))  # closer to right

        algo = BEMEAlgorithm()
        moves = algo.compute_next_moves(gm, [agent1, agent2], [exit_left, exit_right], [])

        assert agent1.assigned_exit == exit_left
        assert agent2.assigned_exit == exit_right
        assert moves[agent1] == (1, 0)
        assert moves[agent2] == (5, 0)


class TestECSSNUnboundedSafetyLayers:
    def test_ecssn_safety_layers_unbounded_by_default(self):
        """Verifies that num_safety_layers=None creates safety layers across the entire grid."""
        gm = GridManager(10, 10)
        hazard = Hazard(pos=(0, 0), intensity=1.0)
        algo = ECSSNAlgorithm()  # num_safety_layers is None by default

        safety_map = algo._build_safety_level_map(gm, [hazard])

        # (0, 0) is level 0
        assert safety_map[(0, 0)] == 0
        # (1, 0) is level 1
        assert safety_map[(1, 0)] == 1
        # (5, 5) is 5 hops away (Chebyshev distance in Moore neighborhood)
        assert safety_map[(5, 5)] == 5
        # (9, 9) is 9 hops away — not clipped at 4!
        assert safety_map[(9, 9)] == 9

    def test_ecssn_three_pass_cascade_avoids_hazard(self):
        """ECSSN prioritizes safety > 1 when approaching exit unless desperate."""
        gm = GridManager(6, 6)
        exit_ = Exit((5, 5))
        hazard = Hazard(pos=(0, 0), intensity=5.0)
        # Hazard is at (0, 0).
        # Agent at (0, 2) has neighbors:
        # (0, 1) and (1, 1) are at level 1 (adjacent to hazard)
        # (1, 2), (0, 3), (1, 3) are at level >= 2 (safe)
        agent = Agent(id=1, pos=(0, 2))

        algo = ECSSNAlgorithm()
        moves = algo.compute_next_moves(gm, [agent], [exit_], [hazard])

        # Next hop must be a safe neighbor (level > 1), avoiding (0, 1) and (1, 1)
        assert moves[agent] in [(1, 2), (1, 3)]
        safety_map = algo._build_safety_level_map(gm, [hazard])
        assert safety_map[moves[agent]] > 1
