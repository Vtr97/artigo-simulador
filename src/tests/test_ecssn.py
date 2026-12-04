import math

import pytest

from algorithms.ecssn import ECSSNAlgorithm
from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# _build_per_exit_maps
# ---------------------------------------------------------------------------


class TestBuildPerExitMaps:
    def test_exit_node_distance_is_zero(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_])
        assert maps[exit_][(2, 0)] == pytest.approx(0.0)

    def test_adjacent_cardinal_node_distance_is_one(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_])
        assert maps[exit_][(1, 0)] == pytest.approx(1.0)

    def test_two_hops_distance(self):
        gm = GridManager(3, 1)
        exit_ = Exit((2, 0))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_])
        assert maps[exit_][(0, 0)] == pytest.approx(2.0)

    def test_unreachable_node_absent_from_map(self):
        gm = GridManager(3, 1)
        # Block both paths to (2,0) by removing intermediate nodes.
        gm.add_obstacle(Obstacle((1, 0)))
        exit_ = Exit((2, 0))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_])
        assert maps[exit_].get((0, 0), math.inf) == math.inf

    def test_multiple_exits_each_has_own_map(self):
        gm = GridManager(5, 1)
        exit_a = Exit((0, 0))
        exit_b = Exit((4, 0))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_a, exit_b])
        assert exit_a in maps
        assert exit_b in maps

    def test_no_exits_returns_empty_dict(self):
        gm = GridManager(3, 3)
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [])
        assert maps == {}

    def test_exit_not_in_graph_is_skipped(self):
        gm = GridManager(3, 3)
        exit_ = Exit((9, 9))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_])
        assert exit_ not in maps

    def test_combined_distance_map_takes_minimum_across_exits(self):
        gm = GridManager(5, 1)
        exit_a = Exit((0, 0))
        exit_b = Exit((4, 0))
        maps = ECSSNAlgorithm._build_per_exit_maps(gm, [exit_a, exit_b])
        # (2,0): 2 hops from exit_a, 2 hops from exit_b → both equal
        assert maps[exit_a].get((2, 0), math.inf) == pytest.approx(2.0)
        assert maps[exit_b].get((2, 0), math.inf) == pytest.approx(2.0)
        # (1,0): 1 hop from exit_a, 3 hops from exit_b → exit_a closer
        assert maps[exit_a].get((1, 0), math.inf) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# _build_safety_level_map
# ---------------------------------------------------------------------------


class TestBuildSafetyLevelMap:
    def test_hazard_node_is_level_zero(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        hazard = Hazard((1, 1), risk_radius=1, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [hazard])
        assert slm[(1, 1)] == 0

    def test_cardinal_neighbor_is_level_one(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        hazard = Hazard((1, 1), risk_radius=1, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [hazard])
        assert slm[(0, 1)] == 1

    def test_diagonal_neighbor_is_level_one(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        hazard = Hazard((1, 1), risk_radius=1, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [hazard])
        assert slm[(0, 0)] == 1

    def test_node_beyond_num_layers_absent_from_map(self):
        gm = GridManager(5, 1)
        algo = ECSSNAlgorithm(num_safety_layers=1)
        hazard = Hazard((2, 0), risk_radius=1, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [hazard])
        # (0,0) is 2 hops away — beyond num_safety_layers=1
        assert (0, 0) not in slm

    def test_node_beyond_radius_treated_as_inf(self):
        gm = GridManager(5, 1)
        algo = ECSSNAlgorithm(num_safety_layers=1)
        hazard = Hazard((2, 0), risk_radius=1, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [hazard])
        assert slm.get((0, 0), math.inf) == math.inf

    def test_no_hazards_returns_empty_map(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        slm = algo._build_safety_level_map(gm, [])
        assert slm == {}

    def test_multi_hazard_assigns_minimum_level(self):
        # (1,0): 1 hop from h1=(0,0), 3 hops from h2=(4,0) → level 1
        gm = GridManager(5, 1)
        algo = ECSSNAlgorithm(num_safety_layers=3)
        h1 = Hazard((0, 0), risk_radius=3, intensity=1.0)
        h2 = Hazard((4, 0), risk_radius=3, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [h1, h2])
        assert slm[(1, 0)] == 1
        assert slm[(3, 0)] == 1
        assert slm[(2, 0)] == 2

    def test_hazard_node_removed_from_graph_seeds_neighbours_at_level_1(self):
        # When the hazard cell has been removed from the graph (impassable),
        # its graph-present neighbours must be seeded at safety level 1.
        gm = GridManager(3, 3)
        gm.make_impassable((1, 1))
        algo = ECSSNAlgorithm()
        hazard = Hazard((1, 1), risk_radius=1, intensity=1.0)
        slm = algo._build_safety_level_map(gm, [hazard])
        assert (1, 1) not in slm          # removed node is never inserted
        assert slm.get((0, 1)) == 1       # direct neighbour is at level 1
        assert slm.get((1, 0)) == 1


# ---------------------------------------------------------------------------
# _build_safety_layer_crowd
# ---------------------------------------------------------------------------


class TestBuildSafetyLayerCrowd:
    def test_no_agents_returns_empty_dict(self):
        gm = GridManager(2, 2)
        crowd = ECSSNAlgorithm._build_safety_layer_crowd(gm, {(1, 1): 0})
        assert crowd == {}

    def test_agent_at_safe_node_assigned_to_inf_level(self):
        gm = GridManager(4, 4)
        agent = Agent(1, (3, 3))
        gm.place_entity(agent)
        slm: dict[tuple[int, int], float] = {(1, 1): 0}  # (3,3) not in map
        crowd = ECSSNAlgorithm._build_safety_layer_crowd(gm, slm)
        assert crowd.get(math.inf, 0) == 1

    def test_agent_at_level_one_node_counted(self):
        gm = GridManager(3, 1)
        agent = Agent(1, (1, 0))
        gm.place_entity(agent)
        slm: dict[tuple[int, int], float] = {(1, 0): 1}
        crowd = ECSSNAlgorithm._build_safety_layer_crowd(gm, slm)
        assert crowd[1] == 1

    def test_multiple_agents_same_level_summed(self):
        gm = GridManager(4, 1)
        slm: dict[tuple[int, int], float] = {(1, 0): 1, (2, 0): 1, (3, 0): 2}
        agents = [Agent(1, (1, 0)), Agent(2, (2, 0)), Agent(3, (3, 0))]
        for a in agents:
            gm.place_entity(a)
        crowd = ECSSNAlgorithm._build_safety_layer_crowd(gm, slm)
        assert crowd[1] == 2
        assert crowd[2] == 1

    def test_agents_at_mixed_levels(self):
        gm = GridManager(6, 6)
        slm: dict[tuple[int, int], float] = {(0, 0): 0, (1, 0): 1}
        agents = [Agent(1, (0, 0)), Agent(2, (1, 0)), Agent(3, (5, 5))]
        for a in agents:
            gm.place_entity(a)
        crowd = ECSSNAlgorithm._build_safety_layer_crowd(gm, slm)
        assert crowd[0] == 1
        assert crowd[1] == 1
        assert crowd.get(math.inf, 0) == 1


# ---------------------------------------------------------------------------
# _best_neighbor
# ---------------------------------------------------------------------------


class TestBestNeighbor:
    def test_no_neighbors_returns_none(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[], min_dist=5.0,
            distance_map={}, safety_level_map={},
            crowd_per_level={}, current_level=math.inf,
            require_safety=False, require_crowd=False,
        )
        assert result is None

    def test_neighbor_equal_distance_not_selected(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=3.0,
            distance_map={(1, 0): 3.0},
            safety_level_map={}, crowd_per_level={}, current_level=math.inf,
            require_safety=False, require_crowd=False,
        )
        assert result is None

    def test_selects_neighbor_with_minimum_distance(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0), (0, 1)], min_dist=5.0,
            distance_map={(1, 0): 3.0, (0, 1): 2.0},
            safety_level_map={}, crowd_per_level={}, current_level=math.inf,
            require_safety=False, require_crowd=False,
        )
        assert result == (0, 1)

    def test_require_safety_blocks_level_0(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 0},
            crowd_per_level={}, current_level=math.inf,
            require_safety=True, require_crowd=False,
        )
        assert result is None

    def test_require_safety_blocks_level_1(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 1},
            crowd_per_level={}, current_level=math.inf,
            require_safety=True, require_crowd=False,
        )
        assert result is None

    def test_require_safety_allows_level_2(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 2},
            crowd_per_level={}, current_level=math.inf,
            require_safety=True, require_crowd=False,
        )
        assert result == (1, 0)

    def test_require_safety_false_allows_level_1(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 1},
            crowd_per_level={}, current_level=math.inf,
            require_safety=False, require_crowd=False,
        )
        assert result == (1, 0)

    def test_require_crowd_blocks_overcrowded_layer(self):
        # current level (inf) has 1 agent; neighbor level 2 has 3 agents → blocked
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 2},
            crowd_per_level={math.inf: 1, 2: 3},
            current_level=math.inf,
            require_safety=False, require_crowd=True,
        )
        assert result is None

    def test_require_crowd_allows_equal_crowd(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 2},
            crowd_per_level={math.inf: 2, 2: 2},
            current_level=math.inf,
            require_safety=False, require_crowd=True,
        )
        assert result == (1, 0)

    def test_require_crowd_false_ignores_overcrowding(self):
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0)], min_dist=5.0,
            distance_map={(1, 0): 1.0},
            safety_level_map={(1, 0): 2},
            crowd_per_level={math.inf: 1, 2: 10},
            current_level=math.inf,
            require_safety=False, require_crowd=False,
        )
        assert result == (1, 0)

    def test_iteratively_tracks_best_across_multiple_neighbors(self):
        # Three neighbors: first at 3.0, second at 1.0 (best), third at 2.0
        result = ECSSNAlgorithm._best_neighbor(
            neighbors=[(1, 0), (0, 1), (1, 1)], min_dist=5.0,
            distance_map={(1, 0): 3.0, (0, 1): 1.0, (1, 1): 2.0},
            safety_level_map={}, crowd_per_level={}, current_level=math.inf,
            require_safety=False, require_crowd=False,
        )
        assert result == (0, 1)


# ---------------------------------------------------------------------------
# _find_next_move
# ---------------------------------------------------------------------------


class TestFindNextMove:
    def test_moves_toward_exit_no_hazards(self):
        current = (0, 0)
        neighbors = [(1, 0), (0, 1)]
        distance_map = {(0, 0): 2.0, (1, 0): 1.0, (0, 1): 1.5}
        result = ECSSNAlgorithm._find_next_move(current, neighbors, distance_map, {}, {})
        assert result == (1, 0)

    def test_avoids_level_1_when_safe_alternative_exists(self):
        current = (0, 0)
        n_danger = (1, 0)   # level 1 — nearer
        n_safe = (0, 1)     # level inf — a bit farther
        distance_map = {(0, 0): 4.0, (1, 0): 1.0, (0, 1): 2.0}
        safety_map = {(1, 0): 1}
        result = ECSSNAlgorithm._find_next_move(
            current, [n_danger, n_safe], distance_map, safety_map, {}
        )
        assert result == n_safe

    def test_falls_back_through_pass2_to_pass3_for_level_1(self):
        # Only neighbor is level 1; passes 1 and 2 fail; pass 3 allows it.
        current = (0, 0)
        n_danger = (1, 0)
        distance_map = {(0, 0): 3.0, (1, 0): 1.0}
        safety_map = {(1, 0): 1}
        result = ECSSNAlgorithm._find_next_move(
            current, [n_danger], distance_map, safety_map, {}
        )
        assert result == n_danger

    def test_stays_in_place_when_no_neighbor_is_closer(self):
        current = (2, 0)
        neighbors = [(1, 0), (3, 0)]
        # Current is already at the minimum distance (exit).
        distance_map = {(2, 0): 0.0, (1, 0): 1.0, (3, 0): 1.0}
        result = ECSSNAlgorithm._find_next_move(current, neighbors, distance_map, {}, {})
        assert result == current

    def test_stays_in_place_with_no_neighbors(self):
        result = ECSSNAlgorithm._find_next_move((0, 0), [], {(0, 0): 5.0}, {}, {})
        assert result == (0, 0)

    def test_crowd_balancing_pass1_prefers_less_crowded_layer(self):
        # n_crowded: level 2, dist 2.0 — crowd 5 (> current crowd 1) → blocked in pass 1
        # n_balanced: level 3, dist 3.0 — crowd 1 (= current crowd 1) → allowed in pass 1
        current = (0, 0)
        n_crowded = (1, 0)
        n_balanced = (0, 1)
        distance_map = {(0, 0): 5.0, (1, 0): 2.0, (0, 1): 3.0}
        safety_map: dict[tuple[int, int], float] = {(1, 0): 2, (0, 1): 3}
        crowd = {math.inf: 1, 2: 5, 3: 1}
        result = ECSSNAlgorithm._find_next_move(
            current, [n_crowded, n_balanced], distance_map, safety_map, crowd
        )
        assert result == n_balanced

    def test_crowd_pass2_used_when_all_layers_overcrowded(self):
        # Both neighbors are level 2 (safe) but overcrowded;
        # pass 1 fails, pass 2 succeeds and picks the nearer one.
        current = (0, 0)
        n_near = (1, 0)    # dist 1.0
        n_far = (0, 1)     # dist 2.0
        distance_map = {(0, 0): 5.0, (1, 0): 1.0, (0, 1): 2.0}
        safety_map: dict[tuple[int, int], float] = {(1, 0): 2, (0, 1): 2}
        crowd = {math.inf: 1, 2: 10}
        result = ECSSNAlgorithm._find_next_move(
            current, [n_near, n_far], distance_map, safety_map, crowd
        )
        assert result == n_near


# ---------------------------------------------------------------------------
# compute_next_moves
# ---------------------------------------------------------------------------


class TestComputeNextMoves:
    def test_no_exits_all_agents_stay(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        agent = Agent(1, (0, 0))
        result = algo.compute_next_moves(gm, [agent], [], [])
        assert result[agent] == (0, 0)

    def test_evacuated_agent_not_in_result(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        agent = Agent(1, (0, 0))
        agent._evacuated = True
        result = algo.compute_next_moves(gm, [agent], [Exit((2, 2))], [])
        assert agent not in result

    def test_simple_move_toward_exit(self):
        gm = GridManager(3, 1)
        algo = ECSSNAlgorithm()
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 0))
        result = algo.compute_next_moves(gm, [agent], [exit_], [])
        assert result[agent] == (1, 0)

    def test_agent_outside_graph_stays_in_place(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        agent = Agent(1, (9, 9))
        result = algo.compute_next_moves(gm, [agent], [Exit((2, 2))], [])
        assert result[agent] == (9, 9)

    def test_assigned_exit_is_set(self):
        gm = GridManager(3, 1)
        algo = ECSSNAlgorithm()
        agent = Agent(1, (0, 0))
        exit_ = Exit((2, 0))
        algo.compute_next_moves(gm, [agent], [exit_], [])
        assert agent.assigned_exit is exit_

    def test_assigned_exit_is_nearest_of_two(self):
        gm = GridManager(7, 1)
        algo = ECSSNAlgorithm()
        agent = Agent(1, (0, 0))
        exit_near = Exit((1, 0))
        exit_far = Exit((6, 0))
        algo.compute_next_moves(gm, [agent], [exit_near, exit_far], [])
        assert agent.assigned_exit is exit_near

    def test_no_exits_empty_list_handled(self):
        gm = GridManager(3, 3)
        algo = ECSSNAlgorithm()
        result = algo.compute_next_moves(gm, [], [], [])
        assert result == {}

    def test_multiple_agents_each_get_a_move(self):
        gm = GridManager(5, 1)
        algo = ECSSNAlgorithm()
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (2, 0))
        exit_ = Exit((4, 0))
        result = algo.compute_next_moves(gm, [a1, a2], [exit_], [])
        assert result[a1] == (1, 0)
        assert result[a2] == (3, 0)
