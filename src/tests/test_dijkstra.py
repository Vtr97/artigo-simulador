import math

import pytest

from algorithms.dijkstra import DijkstraAlgorithm
from core.grid_manager import GridManager
from core.simulation_engine import SimulationEngine
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# run_dijkstra_super_node Tests
# ---------------------------------------------------------------------------


class TestRunDijkstraSuperNode:
    def test_empty_exits_returns_empty(self):
        gm = GridManager(3, 3)
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [])
        assert dist_map == {}
        assert assigned_map == {}

    def test_single_exit_dist_to_itself_is_zero(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])
        assert dist_map[(2, 0)] == pytest.approx(0.0)
        assert assigned_map[(2, 0)] == exit_

    def test_cardinal_distance_is_integer_steps(self):
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])
        assert dist_map[(0, 0)] == pytest.approx(4.0)
        assert assigned_map[(0, 0)] == exit_

    def test_diagonal_step_distance(self):
        gm = GridManager(2, 2)
        exit_ = Exit((1, 1))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])
        assert dist_map[(0, 0)] == pytest.approx(math.sqrt(2))
        assert dist_map[(1, 0)] == pytest.approx(1.0)
        assert dist_map[(0, 1)] == pytest.approx(1.0)
        assert assigned_map[(0, 0)] == exit_

    def test_exit_not_in_graph_is_ignored(self):
        gm = GridManager(3, 3)
        exit_ = Exit((10, 10))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])
        # Grid nodes exist, but all have inf distance since exit is outside graph
        assert all(dist_map[n] == math.inf for n in gm.graph.nodes)
        assert len(assigned_map) == 0

    def test_multiple_exits_closest_exit_chosen(self):
        # 1D line: Exit 1 at (0, 0), Exit 2 at (10, 0)
        gm = GridManager(11, 1)
        exit1 = Exit((0, 0))
        exit2 = Exit((10, 0))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit1, exit2])

        # Near exit 1
        assert dist_map[(1, 0)] == pytest.approx(1.0)
        assert assigned_map[(1, 0)] == exit1

        # Near exit 2
        assert dist_map[(9, 0)] == pytest.approx(1.0)
        assert assigned_map[(9, 0)] == exit2

        # Cell 5 is distance 5 to both. Tie-breaking by exit pos assigns smaller pos.
        expected_exit = exit1 if exit1.pos < exit2.pos else exit2
        assert dist_map[(5, 0)] == pytest.approx(5.0)
        assert assigned_map[(5, 0)] == expected_exit

    def test_obstacle_routes_around(self):
        # 3x3 grid with obstacle at (1, 1), exit at (2, 2)
        gm = GridManager(3, 3)
        gm.add_obstacle(Obstacle((1, 1)))
        exit_ = Exit((2, 2))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        # (1, 1) was removed from graph
        assert (1, 1) not in dist_map
        # (0, 0) can still reach (2, 2) via orthogonal hops around obstacle
        assert math.isfinite(dist_map[(0, 0)])
        assert assigned_map[(0, 0)] == exit_

    def test_unreachable_component_has_inf_distance(self):
        gm = GridManager(5, 1)
        # Block cell (2, 0) completely dividing grid
        gm.add_obstacle(Obstacle((2, 0)))
        exit_ = Exit((4, 0))
        dist_map, assigned_map = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        assert dist_map[(3, 0)] == pytest.approx(1.0)
        assert dist_map[(0, 0)] == math.inf
        assert dist_map[(1, 0)] == math.inf
        assert (0, 0) not in assigned_map


# ---------------------------------------------------------------------------
# _get_next_hop Tests
# ---------------------------------------------------------------------------


class TestGetNextHop:
    def test_moves_toward_exit(self):
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        agent = Agent(id=1, pos=(0, 0))
        dist_map, _ = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        hop = DijkstraAlgorithm._get_next_hop(gm, agent, exit_, dist_map)
        assert hop == (1, 0)

    def test_diagonal_hop_when_shorter(self):
        gm = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agent = Agent(id=1, pos=(0, 0))
        dist_map, _ = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        hop = DijkstraAlgorithm._get_next_hop(gm, agent, exit_, dist_map)
        # Direct diagonal (1, 1) has remaining distance sqrt(2), better than (1, 0) which is 1 + sqrt(2)
        assert hop == (1, 1)

    def test_avoids_backtrack_node(self):
        gm = GridManager(3, 3)
        exit_ = Exit((2, 0))
        agent = Agent(id=1, pos=(1, 1))
        # Agent just came from (1, 0)
        agent.path_history = [(1, 0), (1, 1)]
        dist_map, _ = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        hop = DijkstraAlgorithm._get_next_hop(gm, agent, exit_, dist_map)
        assert hop != (1, 0)
        # Should choose another neighbor that reduces distance (e.g. (2, 1) or (2, 0))
        assert dist_map[hop] < dist_map[(1, 1)]

    def test_free_flow_desires_shortest_path_even_if_occupied(self):
        """Dijkstra assumes free flow: desires the next shortest-path cell (1, 0),
        leaving physical blocking and arbitration to MovementArbitrator."""
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        agent1 = Agent(id=1, pos=(0, 0))
        agent2 = Agent(id=2, pos=(1, 0))
        gm.place_entity(agent1)
        gm.place_entity(agent2)
        dist_map, _ = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        hop = DijkstraAlgorithm._get_next_hop(gm, agent1, exit_, dist_map)
        # Algorithm desires the shortest path node (1, 0)
        assert hop == (1, 0)

    def test_allows_moving_into_exit_even_if_occupied_as_entity(self):
        gm = GridManager(2, 1)
        exit_ = Exit((1, 0))
        gm.place_entity(exit_)
        agent = Agent(id=1, pos=(0, 0))
        dist_map, _ = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        hop = DijkstraAlgorithm._get_next_hop(gm, agent, exit_, dist_map)
        assert hop == (1, 0)

    def test_stays_when_at_exit(self):
        gm = GridManager(2, 1)
        exit_ = Exit((1, 0))
        agent = Agent(id=1, pos=(1, 0))
        dist_map, _ = DijkstraAlgorithm.run_dijkstra_super_node(gm, [exit_])

        hop = DijkstraAlgorithm._get_next_hop(gm, agent, exit_, dist_map)
        assert hop == (1, 0)


# ---------------------------------------------------------------------------
# compute_next_moves and Caching Tests
# ---------------------------------------------------------------------------


class TestComputeNextMoves:
    def test_empty_exits_returns_current_pos(self):
        gm = GridManager(3, 3)
        agent = Agent(id=1, pos=(1, 1))
        algo = DijkstraAlgorithm()
        moves = algo.compute_next_moves(gm, [agent], [], [])
        assert moves[agent] == (1, 1)

    def test_evacuated_agent_skipped(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        agent = Agent(id=1, pos=(0, 0))
        agent._evacuated = True
        algo = DijkstraAlgorithm()
        moves = algo.compute_next_moves(gm, [agent], [exit_], [])
        assert agent not in moves

    def test_caching_behavior(self):
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        agent = Agent(id=1, pos=(0, 0))
        algo = DijkstraAlgorithm()

        assert algo._cached_dist_map is None
        moves = algo.compute_next_moves(gm, [agent], [exit_], [])
        assert algo._cached_dist_map is not None
        first_cache = algo._cached_dist_map

        # Second call reuses cache
        moves2 = algo.compute_next_moves(gm, [agent], [exit_], [])
        assert algo._cached_dist_map is first_cache
        assert moves == moves2

    def test_agent_assigned_exit_is_populated(self):
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        agent = Agent(id=1, pos=(0, 0))
        algo = DijkstraAlgorithm()
        algo.compute_next_moves(gm, [agent], [exit_], [])
        assert agent.assigned_exit == exit_


# ---------------------------------------------------------------------------
# Integration with SimulationEngine
# ---------------------------------------------------------------------------


class TestDijkstraSimulationEngineIntegration:
    def test_single_agent_evacuation(self):
        gm = GridManager(5, 1)
        agent = Agent(id=1, pos=(0, 0))
        exit_ = Exit((4, 0))
        algo = DijkstraAlgorithm()

        engine = SimulationEngine(
            grid_manager=gm,
            algorithm=algo,
            agents=[agent],
            exits=[exit_],
            hazards=[],
            obstacles=[],
        )
        results = engine.run(max_ticks=20)
        assert results["finalized"] is True
        assert agent.is_evacuated is True
        assert results["tet"] > 0
        assert results["aps"] > 0

    def test_multiple_agents_bottleneck_evacuation(self):
        # 3 agents in single-lane corridor to exit
        gm = GridManager(6, 1)
        agents = [Agent(id=1, pos=(0, 0)), Agent(id=2, pos=(1, 0)), Agent(id=3, pos=(2, 0))]
        exit_ = Exit((5, 0))
        algo = DijkstraAlgorithm()

        engine = SimulationEngine(
            grid_manager=gm,
            algorithm=algo,
            agents=agents,
            exits=[exit_],
            hazards=[],
            obstacles=[],
        )
        results = engine.run(max_ticks=30)
        assert results["finalized"] is True
        assert all(a.is_evacuated for a in agents)
        assert results["tet"] > 0
        assert results["mce"] == len(agents)

    def test_two_exits_opposite_sides(self):
        # 11 cells: agent at (1, 0) should use exit at (0, 0), agent at (9, 0) exit at (10, 0)
        gm = GridManager(11, 1)
        exit_west = Exit((0, 0))
        exit_east = Exit((10, 0))
        agent_west = Agent(id=1, pos=(1, 0))
        agent_east = Agent(id=2, pos=(9, 0))
        algo = DijkstraAlgorithm()

        engine = SimulationEngine(
            grid_manager=gm,
            algorithm=algo,
            agents=[agent_west, agent_east],
            exits=[exit_west, exit_east],
            hazards=[],
            obstacles=[],
        )
        results = engine.run(max_ticks=20)
        assert results["finalized"] is True
        assert agent_west.assigned_exit == exit_west
        assert agent_east.assigned_exit == exit_east
