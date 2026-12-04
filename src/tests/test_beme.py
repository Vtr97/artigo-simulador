import math
from unittest.mock import patch

import pytest

from algorithms.beme import BEMEAlgorithm
from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# _build_per_exit_dist
# ---------------------------------------------------------------------------


class TestBuildPerExitDist:
    def test_exit_in_graph_produces_entry(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        result = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        assert exit_ in result

    def test_dist_from_exit_to_itself_is_zero(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        result = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        assert result[exit_][(2, 0)] == pytest.approx(0.0)

    def test_exit_not_in_graph_is_skipped(self):
        gm = GridManager(3, 1)
        exit_ = Exit((9, 9))
        result = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        assert exit_ not in result

    def test_multiple_exits_all_in_result(self):
        gm = GridManager(5, 1)
        exits = [Exit((0, 0)), Exit((4, 0))]
        result = BEMEAlgorithm._build_per_exit_dist(gm, exits)
        assert all(e in result for e in exits)

    def test_cardinal_distance_is_integer_steps(self):
        # In a 1-row grid, distance from (0,0) to exit at (4,0) = 4 hops × 1.0
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        result = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        assert result[exit_].get((0, 0), math.inf) == pytest.approx(4.0)

    def test_uses_base_weight_not_risk_weight(self):
        """Hazard raises 'weight' but not 'base_weight'; dist must be unchanged."""
        gm = GridManager(5, 1)
        hazard = Hazard(pos=(2, 0), risk_radius=2, intensity=100.0)
        gm.update_risk_map([hazard])
        exit_ = Exit((4, 0))
        result = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        # base distance (0,0)→(4,0) = 4 × 1.0 = 4.0; risk weight would be much larger
        assert result[exit_].get((0, 0), math.inf) == pytest.approx(4.0)

    def test_empty_exits_returns_empty(self):
        gm = GridManager(3, 3)
        result = BEMEAlgorithm._build_per_exit_dist(gm, [])
        assert result == {}


# ---------------------------------------------------------------------------
# _assign_exits
# ---------------------------------------------------------------------------


class TestAssignExits:
    def _dist(self, gm: GridManager, exits: list[Exit]) -> dict:
        return BEMEAlgorithm._build_per_exit_dist(gm, exits)

    def test_single_agent_single_exit(self):
        gm = GridManager(5, 1)
        agent = Agent(0, (0, 0))
        exit_ = Exit((4, 0))
        result = BEMEAlgorithm._assign_exits([agent], [exit_], self._dist(gm, [exit_]))
        assert result[agent] is exit_

    def test_balanced_two_exits_four_agents(self):
        # 4 symmetric agents, 2 exits at opposite ends; capacity = ceil(4/2) = 2
        gm = GridManager(10, 1)
        agents = [Agent(0, (1, 0)), Agent(1, (2, 0)), Agent(2, (7, 0)), Agent(3, (8, 0))]
        exits = [Exit((0, 0)), Exit((9, 0))]
        result = BEMEAlgorithm._assign_exits(agents, exits, self._dist(gm, exits))
        counts = {e: 0 for e in exits}
        for exit_ in result.values():
            counts[exit_] += 1
        assert counts[exits[0]] == 2
        assert counts[exits[1]] == 2

    def test_imbalanced_three_agents_two_exits(self):
        # ceil(3/2) = 2; one exit gets 2, other gets 1; total = 3
        gm = GridManager(10, 1)
        agents = [Agent(i, (i + 1, 0)) for i in range(3)]
        exits = [Exit((0, 0)), Exit((9, 0))]
        result = BEMEAlgorithm._assign_exits(agents, exits, self._dist(gm, exits))
        counts = {e: 0 for e in exits}
        for exit_ in result.values():
            counts[exit_] += 1
        assert sum(counts.values()) == 3
        assert max(counts.values()) == 2
        assert min(counts.values()) == 1

    def test_all_agents_assigned_when_reachable(self):
        gm = GridManager(5, 5)
        agents = [Agent(i, (i % 5, i // 5)) for i in range(10)]
        exits = [Exit((0, 0)), Exit((4, 4))]
        result = BEMEAlgorithm._assign_exits(agents, exits, self._dist(gm, exits))
        assert len(result) == 10

    def test_single_exit_receives_all_agents(self):
        gm = GridManager(5, 1)
        agents = [Agent(i, (i, 0)) for i in range(4)]
        exit_ = Exit((4, 0))
        result = BEMEAlgorithm._assign_exits(agents, [exit_], self._dist(gm, [exit_]))
        assert all(v is exit_ for v in result.values())

    def test_unreachable_exit_is_skipped(self):
        gm = GridManager(5, 1)
        agent = Agent(0, (0, 0))
        bad_exit = Exit((9, 9))   # outside graph
        good_exit = Exit((4, 0))
        result = BEMEAlgorithm._assign_exits(
            [agent], [bad_exit, good_exit], self._dist(gm, [bad_exit, good_exit])
        )
        assert result[agent] is good_exit

    def test_no_agents_returns_empty(self):
        gm = GridManager(5, 1)
        exit_ = Exit((4, 0))
        result = BEMEAlgorithm._assign_exits([], [exit_], self._dist(gm, [exit_]))
        assert result == {}

    def test_no_exits_returns_empty(self):
        gm = GridManager(5, 1)
        agent = Agent(0, (0, 0))
        result = BEMEAlgorithm._assign_exits([agent], [], {})
        assert result == {}

    def test_closer_agents_assigned_to_nearer_exit(self):
        # Agents 0,1 are close to exits[0]; agents 2,3 are close to exits[1]
        gm = GridManager(11, 1)
        agents = [Agent(0, (1, 0)), Agent(1, (2, 0)), Agent(2, (8, 0)), Agent(3, (9, 0))]
        exits = [Exit((0, 0)), Exit((10, 0))]
        result = BEMEAlgorithm._assign_exits(agents, exits, self._dist(gm, exits))
        assert result[agents[0]] is exits[0]
        assert result[agents[1]] is exits[0]
        assert result[agents[2]] is exits[1]
        assert result[agents[3]] is exits[1]

    def test_capacity_does_not_exceed_ceil_nop_over_noe(self):
        gm = GridManager(10, 1)
        # 5 agents near exit0; only 1 near exit1 — BEME must cap at ceil(6/2)=3
        agents = [Agent(i, (i, 0)) for i in range(6)]
        exits = [Exit((0, 0)), Exit((9, 0))]
        result = BEMEAlgorithm._assign_exits(agents, exits, self._dist(gm, exits))
        counts = {e: 0 for e in exits}
        for exit_ in result.values():
            counts[exit_] += 1
        assert max(counts.values()) <= math.ceil(6 / 2)


# ---------------------------------------------------------------------------
# _get_next_hop
# ---------------------------------------------------------------------------


class TestGetNextHop:
    def test_next_hop_is_adjacent_neighbor(self):
        gm = GridManager(5, 1)
        agent = Agent(0, (0, 0))
        exit_ = Exit((4, 0))
        dist = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, dist[exit_])
        assert hop in gm.get_neighbors((0, 0))

    def test_next_hop_reduces_distance_to_exit(self):
        gm = GridManager(5, 1)
        agent = Agent(0, (0, 0))
        exit_ = Exit((4, 0))
        dist = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, dist[exit_])
        assert dist[exit_].get(hop, math.inf) < dist[exit_].get((0, 0), math.inf)

    def test_anti_backtracking_skips_previous_position(self):
        gm = GridManager(5, 1)
        agent = Agent(0, (2, 0))
        agent.path_history = [(1, 0), (2, 0)]
        exit_ = Exit((4, 0))
        dist = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, dist[exit_])
        assert hop != (1, 0)

    def test_free_flow_desires_shortest_path_even_if_occupied(self):
        # 1-row grid: (1,0) is the only forward step from (0,0); desires it even if occupied
        gm = GridManager(5, 1)
        agent = Agent(0, (0, 0))
        blocker = Agent(1, (1, 0))
        gm.place_entity(blocker)
        exit_ = Exit((4, 0))
        dist = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, dist[exit_])
        assert hop == (1, 0)

    def test_allows_move_to_occupied_exit(self):
        # Exit cell occupied by another entity; agent must still be able to move there
        gm = GridManager(3, 1)
        agent = Agent(0, (0, 0))
        exit_ = Exit((1, 0))
        other = Agent(99, (1, 0))
        gm.place_entity(other)
        dist = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, dist[exit_])
        assert hop == (1, 0)

    def test_falls_back_when_no_neighbor_reduces_distance(self):
        # Grid where only neighbor is backtrack node; agent stays in place
        gm = GridManager(3, 1)
        agent = Agent(0, (1, 0))
        agent.path_history = [(0, 0), (1, 0)]
        exit_ = Exit((0, 0))  # exit is behind, but (0,0) is backtrack
        dist = BEMEAlgorithm._build_per_exit_dist(gm, [exit_])
        # (2,0) increases distance (dist=2 vs current=1), (0,0) is backtrack
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, dist[exit_])
        assert hop == (1, 0)

    def test_node_not_in_graph_returns_current_pos(self):
        gm = GridManager(3, 1)
        agent = Agent(0, (5, 5))  # outside graph
        exit_ = Exit((2, 0))
        hop = BEMEAlgorithm._get_next_hop(gm, agent, exit_, {})
        assert hop == (5, 5)


# ---------------------------------------------------------------------------
# compute_next_moves
# ---------------------------------------------------------------------------


class TestComputeNextMoves:
    def test_all_active_agents_receive_a_move(self):
        gm = GridManager(5, 5)
        algo = BEMEAlgorithm()
        agents = [Agent(i, (i, 0)) for i in range(3)]
        result = algo.compute_next_moves(gm, agents, [Exit((4, 4))], [])
        assert set(result.keys()) == set(agents)

    def test_evacuated_agents_are_excluded(self):
        gm = GridManager(5, 5)
        algo = BEMEAlgorithm()
        a0 = Agent(0, (0, 0))
        a1 = Agent(1, (1, 0))
        a1._evacuated = True
        result = algo.compute_next_moves(gm, [a0, a1], [Exit((4, 4))], [])
        assert a0 in result
        assert a1 not in result

    def test_no_agents_returns_empty_dict(self):
        gm = GridManager(5, 5)
        algo = BEMEAlgorithm()
        result = algo.compute_next_moves(gm, [], [Exit((4, 4))], [])
        assert result == {}

    def test_no_exits_agents_stay_put(self):
        gm = GridManager(5, 5)
        algo = BEMEAlgorithm()
        agent = Agent(0, (2, 2))
        result = algo.compute_next_moves(gm, [agent], [], [])
        assert result[agent] == (2, 2)

    def test_hazards_do_not_alter_result(self):
        """BEME uses base_weight; passing hazards must not raise and must not change
        the routing compared to the risk-free case."""
        gm_clean = GridManager(5, 5)
        gm_risky = GridManager(5, 5)
        hazard = Hazard(pos=(2, 2), risk_radius=1, intensity=100.0)
        gm_risky.update_risk_map([hazard])

        algo = BEMEAlgorithm()
        agent_clean = Agent(0, (0, 0))
        agent_risky = Agent(0, (0, 0))
        exit_ = Exit((4, 4))

        move_clean = algo.compute_next_moves(gm_clean, [agent_clean], [exit_], [])
        move_risky = algo.compute_next_moves(gm_risky, [agent_risky], [exit_], [hazard])

        assert move_clean[agent_clean] == move_risky[agent_risky]

    def test_assigned_exit_is_set_on_agent(self):
        gm = GridManager(5, 5)
        algo = BEMEAlgorithm()
        agent = Agent(0, (0, 0))
        exit_ = Exit((4, 4))
        algo.compute_next_moves(gm, [agent], [exit_], [])
        assert agent.assigned_exit is exit_


# ---------------------------------------------------------------------------
# Single allocation policy & reset
# ---------------------------------------------------------------------------


class TestBEMESingleAllocation:
    def test_exit_assignment_is_static_across_multiple_ticks(self):
        """Verifies that agents never change assigned_exit across multiple ticks."""
        gm = GridManager(10, 1)
        exits = [Exit((0, 0)), Exit((9, 0))]
        agents = [Agent(0, (1, 0)), Agent(1, (2, 0)), Agent(2, (7, 0)), Agent(3, (8, 0))]
        algo = BEMEAlgorithm()

        # Tick 1
        algo.compute_next_moves(gm, agents, exits, [])
        initial_assignments = {a: a.assigned_exit for a in agents}
        assert all(exit_ is not None for exit_ in initial_assignments.values())

        # Simulate movement
        agents[0].update_position((0, 0))  # reached exit 0
        agents[1].update_position((1, 0))
        agents[2].update_position((8, 0))
        agents[3].update_position((9, 0))  # reached exit 1

        # Tick 2
        algo.compute_next_moves(gm, agents, exits, [])
        for a in agents:
            assert a.assigned_exit is initial_assignments[a], (
                f"Agent {a.id} was redirected from {initial_assignments[a]} to {a.assigned_exit}"
            )

    def test_assign_exits_called_only_once(self):
        """Verifies that _assign_exits is called only once for already assigned agents."""
        gm = GridManager(6, 1)
        exits = [Exit((0, 0)), Exit((5, 0))]
        agents = [Agent(0, (1, 0)), Agent(1, (4, 0))]
        algo = BEMEAlgorithm()

        with patch.object(BEMEAlgorithm, "_assign_exits", wraps=algo._assign_exits) as mock_assign:
            # Tick 1: should call _assign_exits
            algo.compute_next_moves(gm, agents, exits, [])
            assert mock_assign.call_count == 1

            # Tick 2: all agents already assigned, should not call _assign_exits again
            algo.compute_next_moves(gm, agents, exits, [])
            assert mock_assign.call_count == 1

            # Tick 3: still no calls
            algo.compute_next_moves(gm, agents, exits, [])
            assert mock_assign.call_count == 1

    def test_late_unassigned_agent_gets_assigned(self):
        """A new agent introduced later gets assigned without modifying prior assignments."""
        gm = GridManager(10, 1)
        exits = [Exit((0, 0)), Exit((9, 0))]
        a0 = Agent(0, (1, 0))
        algo = BEMEAlgorithm()

        algo.compute_next_moves(gm, [a0], exits, [])
        assigned_0 = a0.assigned_exit
        assert assigned_0 is exits[0]

        # New unassigned agent joins
        a1 = Agent(1, (8, 0))
        algo.compute_next_moves(gm, [a0, a1], exits, [])
        assert a0.assigned_exit is assigned_0
        assert a1.assigned_exit is exits[1]

    def test_reset_clears_cached_distance_maps(self):
        gm = GridManager(5, 5)
        algo = BEMEAlgorithm()
        agent = Agent(0, (0, 0))
        exit_ = Exit((4, 4))

        algo.compute_next_moves(gm, [agent], [exit_], [])
        assert algo._cached_per_exit_dist is not None

        algo.reset()
        assert algo._cached_per_exit_dist is None

