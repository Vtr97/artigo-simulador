import math

import networkx as nx
import pytest

from algorithms import BellmanFordAlgorithm
from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# _run_bellman_ford
# ---------------------------------------------------------------------------

class TestRunBellmanFord:
    def test_source_distance_is_zero(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0), weight=1.0)
        dist, _ = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert dist[(0, 0)] == 0.0

    def test_predecessor_of_source_is_none(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0), weight=1.0)
        _, pred = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert pred[(0, 0)] is None

    def test_single_hop_distance(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0), weight=2.5)
        dist, _ = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert dist[(1, 0)] == pytest.approx(2.5)

    def test_multi_hop_shortest_path(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0), weight=1.0)
        graph.add_edge((1, 0), (2, 0), weight=1.0)
        graph.add_edge((0, 0), (2, 0), weight=5.0)
        dist, pred = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert dist[(2, 0)] == pytest.approx(2.0)
        assert pred[(2, 0)] == (1, 0)

    def test_unreachable_node_has_inf_distance(self):
        graph = nx.DiGraph()
        graph.add_node((0, 0))
        graph.add_node((1, 0))
        dist, _ = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert dist[(1, 0)] == math.inf

    def test_single_node_graph(self):
        graph = nx.DiGraph()
        graph.add_node((0, 0))
        dist, pred = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert dist[(0, 0)] == 0.0
        assert pred[(0, 0)] is None

    def test_default_weight_when_missing(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0))
        dist, _ = BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))
        assert dist[(1, 0)] == pytest.approx(1.0)

    def test_negative_cycle_detection(self):
        graph = nx.DiGraph()
        graph.add_edge((0, 0), (1, 0), weight=1.0)
        graph.add_edge((1, 0), (0, 0), weight=-3.0)
        with pytest.raises(ValueError, match="Negative-weight cycle"):
            BellmanFordAlgorithm._run_bellman_ford(graph, (0, 0))


# ---------------------------------------------------------------------------
# _build_per_exit_maps
# ---------------------------------------------------------------------------

class TestBuildPerExitMaps:
    def test_exit_in_graph_produces_entry(self):
        gm = GridManager(3, 1)
        algo = BellmanFordAlgorithm()
        exit_ = Exit((2, 0))
        per_exit_dist, per_exit_pred = algo._build_per_exit_maps(gm, [exit_])
        assert exit_ in per_exit_dist
        assert exit_ in per_exit_pred

    def test_dist_from_exit_to_itself_is_zero(self):
        gm = GridManager(3, 1)
        algo = BellmanFordAlgorithm()
        exit_ = Exit((2, 0))
        per_exit_dist, _ = algo._build_per_exit_maps(gm, [exit_])
        assert per_exit_dist[exit_][(2, 0)] == pytest.approx(0.0)

    def test_exit_not_in_graph_is_skipped(self):
        gm = GridManager(3, 1)
        algo = BellmanFordAlgorithm()
        exit_ = Exit((9, 9))
        per_exit_dist, _ = algo._build_per_exit_maps(gm, [exit_])
        assert exit_ not in per_exit_dist

    def test_multiple_exits_all_in_result(self):
        gm = GridManager(5, 1)
        algo = BellmanFordAlgorithm()
        exit_a = Exit((0, 0))
        exit_b = Exit((4, 0))
        per_exit_dist, _ = algo._build_per_exit_maps(gm, [exit_a, exit_b])
        assert exit_a in per_exit_dist
        assert exit_b in per_exit_dist

    def test_empty_exits_list(self):
        gm = GridManager(3, 3)
        algo = BellmanFordAlgorithm()
        per_exit_dist, per_exit_pred = algo._build_per_exit_maps(gm, [])
        assert per_exit_dist == {}
        assert per_exit_pred == {}


# ---------------------------------------------------------------------------
# _select_best_exit
# ---------------------------------------------------------------------------

class TestSelectBestExit:
    def test_single_exit_selected(self):
        exit_ = Exit((2, 0))
        per_exit_dist = {exit_: {(0, 0): 2.0, (2, 0): 0.0}}
        best, dist = BellmanFordAlgorithm._select_best_exit((0, 0), [exit_], per_exit_dist)
        assert best is exit_
        assert dist == pytest.approx(2.0)

    def test_selects_closer_exit(self):
        exit_near = Exit((1, 0))
        exit_far = Exit((5, 0))
        per_exit_dist = {
            exit_near: {(0, 0): 1.0},
            exit_far: {(0, 0): 5.0},
        }
        best, _ = BellmanFordAlgorithm._select_best_exit((0, 0), [exit_near, exit_far], per_exit_dist)
        assert best is exit_near

    def test_no_exits_returns_none_and_inf(self):
        best, dist = BellmanFordAlgorithm._select_best_exit((0, 0), [], {})
        assert best is None
        assert dist == math.inf

    def test_unreachable_node_returns_none_and_inf(self):
        exit_ = Exit((2, 0))
        per_exit_dist = {exit_: {(0, 0): math.inf}}
        best, dist = BellmanFordAlgorithm._select_best_exit((0, 0), [exit_], per_exit_dist)
        assert best is None
        assert dist == math.inf

    def test_exit_missing_from_dist_map_skipped(self):
        exit_ = Exit((2, 0))
        best, dist = BellmanFordAlgorithm._select_best_exit((0, 0), [exit_], {})
        assert best is None
        assert dist == math.inf


# ---------------------------------------------------------------------------
# _get_backtrack_node
# ---------------------------------------------------------------------------

class TestGetBacktrackNode:
    def test_single_history_entry_returns_none(self):
        agent = Agent(1, (1, 1))
        assert BellmanFordAlgorithm._get_backtrack_node(agent) is None

    def test_empty_history_returns_none(self):
        agent = Agent(1, (1, 1))
        agent.path_history = []
        assert BellmanFordAlgorithm._get_backtrack_node(agent) is None

    def test_two_entries_returns_previous(self):
        agent = Agent(1, (0, 0))
        agent.update_position((1, 0))
        assert BellmanFordAlgorithm._get_backtrack_node(agent) == (0, 0)

    def test_longer_history_returns_second_to_last(self):
        agent = Agent(1, (0, 0))
        agent.update_position((1, 0))
        agent.update_position((2, 0))
        assert BellmanFordAlgorithm._get_backtrack_node(agent) == (1, 0)


# ---------------------------------------------------------------------------
# _is_blocked_by_occupancy
# ---------------------------------------------------------------------------

class TestIsBlockedByOccupancy:
    def test_empty_cell_not_blocked(self):
        gm = GridManager(3, 3)
        exit_ = Exit((2, 0))
        assert BellmanFordAlgorithm._is_blocked_by_occupancy(gm, (1, 0), exit_) is False

    def test_occupied_non_exit_cell_is_blocked(self):
        gm = GridManager(3, 3)
        gm.place_entity(Agent(1, (1, 0)))
        exit_ = Exit((2, 0))
        assert BellmanFordAlgorithm._is_blocked_by_occupancy(gm, (1, 0), exit_) is True

    def test_occupied_exit_cell_not_blocked(self):
        gm = GridManager(3, 3)
        exit_ = Exit((2, 0))
        gm.place_entity(exit_)
        assert BellmanFordAlgorithm._is_blocked_by_occupancy(gm, (2, 0), exit_) is False


# ---------------------------------------------------------------------------
# compute_next_moves (integration)
# ---------------------------------------------------------------------------

class TestComputeNextMoves:
    def test_straight_path_next_move(self):
        gm = GridManager(3, 1)
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 0))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert requested[agent] == (1, 0)

    def test_empty_agents_list_returns_empty_dict(self):
        gm = GridManager(3, 3)
        algo = BellmanFordAlgorithm()
        exit_ = Exit((2, 2))
        requested = algo.compute_next_moves(gm, [], [exit_], hazards=[])
        assert requested == {}

    def test_no_exits_agents_stay_in_place(self):
        gm = GridManager(3, 3)
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        requested = algo.compute_next_moves(gm, [agent], [], hazards=[])
        assert requested[agent] == (0, 0)

    def test_evacuated_agent_skipped(self):
        gm = GridManager(3, 3)
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        agent._evacuated = True
        exit_ = Exit((2, 2))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert agent not in requested

    def test_no_path_agent_stays_in_place(self):
        gm = GridManager(3, 3)
        for pos in [(0, 1), (1, 0), (1, 1)]:
            gm.add_obstacle(Obstacle(pos))
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 2))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert requested[agent] == (0, 0)

    def test_risk_avoidance_prefers_safer_route(self):
        gm = GridManager(3, 3)
        gm.update_risk_map([Hazard((1, 0), risk_radius=1, intensity=100.0)])
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 1))
        exit_ = Exit((2, 1))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert requested[agent] != (1, 1)

    def test_anti_backtracking_avoids_previous_node(self):
        gm = GridManager(3, 3)
        gm.add_obstacle(Obstacle((2, 1)))
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (1, 1))
        agent.path_history = [(0, 1), (1, 1)]
        exit_ = Exit((0, 0))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert requested[agent] != (0, 1)

    def test_agent_selects_nearest_of_two_exits(self):
        gm = GridManager(5, 1)
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (0, 0))
        exit_near = Exit((1, 0))
        exit_far = Exit((4, 0))
        requested = algo.compute_next_moves(gm, [agent], [exit_near, exit_far], hazards=[])
        assert requested[agent] == (1, 0)

    def test_multiple_agents_move_toward_exit(self):
        gm = GridManager(5, 1)
        algo = BellmanFordAlgorithm()
        agent_a = Agent(1, (0, 0))
        agent_b = Agent(2, (2, 0))
        exit_ = Exit((4, 0))
        requested = algo.compute_next_moves(gm, [agent_a, agent_b], [exit_], hazards=[])
        assert requested[agent_a] == (1, 0)
        assert requested[agent_b] == (3, 0)

    def test_agent_outside_graph_stays_in_place(self):
        gm = GridManager(3, 3)
        algo = BellmanFordAlgorithm()
        agent = Agent(1, (9, 9))
        exit_ = Exit((2, 2))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert requested[agent] == (9, 9)

    def test_occupied_next_hop_agent_stays_in_place(self):
        gm = GridManager(3, 1)
        algo = BellmanFordAlgorithm()
        blocker = Agent(2, (1, 0))
        gm.place_entity(blocker)
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 0))
        requested = algo.compute_next_moves(gm, [agent], [exit_], hazards=[])
        assert requested[agent] == (0, 0)