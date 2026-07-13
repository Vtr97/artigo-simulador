import networkx as nx
import pytest

from algorithms import BellmanFordAlgorithm
from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard, Obstacle


class TestBellmanFordAlgorithm:
    def test_straight_path_next_move(self):
        gm = GridManager(3, 1)
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 0))

        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])

        assert requested[agent] == (1, 0)

    def test_risk_avoidance_prefers_safer_route(self):
        gm = GridManager(3, 3)
        gm.update_risk_map([Hazard((1, 0), risk_radius=1, intensity=100.0)])
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 1))
        exit_ = Exit((2, 1))

        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])

        assert requested[agent] != (1, 1)

    def test_no_path_agent_stays_in_place(self):
        gm = GridManager(3, 3)
        for pos in [(0, 1), (1, 0), (1, 1)]:
            gm.add_obstacle(Obstacle(pos))

        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 2))

        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])

        assert requested[agent] == (0, 0)

    def test_anti_backtracking_avoids_previous_node(self):
        gm = GridManager(3, 3)
        gm.add_obstacle(Obstacle((2, 1)))
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (1, 1))
        agent.path_history = [(0, 1), (1, 1)]
        exit_ = Exit((0, 0))

        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])

        assert requested[agent] != (0, 1)


class TestBellmanFordCore:
    def test_negative_cycle_detection(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0), weight=1.0)
        graph.add_edge((1, 0), (0, 0), weight=-3.0)

        with pytest.raises(ValueError, match="Negative-weight cycle"):
            BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))