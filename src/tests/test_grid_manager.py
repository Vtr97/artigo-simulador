import math
import pytest

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------

class TestGridManagerInit:
    def test_node_count(self):
        gm = GridManager(3, 3)
        assert len(gm.graph.nodes) == 9

    def test_occupancy_map_initially_empty(self):
        gm = GridManager(3, 3)
        assert len(gm.occupancyMap) == 0


# ---------------------------------------------------------------------------
# Edge weights
# ---------------------------------------------------------------------------

class TestEdgeWeights:
    def test_cardinal_edge_weight(self):
        gm = GridManager(3, 3)
        assert gm.graph[(0, 0)][(1, 0)]['weight'] == pytest.approx(1.0)

    def test_diagonal_edge_weight(self):
        gm = GridManager(3, 3)
        assert gm.graph[(0, 0)][(1, 1)]['weight'] == pytest.approx(math.sqrt(2))

    def test_base_weight_stored_cardinal(self):
        gm = GridManager(3, 3)
        assert gm.graph[(0, 0)][(1, 0)]['base_weight'] == pytest.approx(1.0)

    def test_base_weight_stored_diagonal(self):
        gm = GridManager(3, 3)
        assert gm.graph[(0, 0)][(1, 1)]['base_weight'] == pytest.approx(math.sqrt(2))


# ---------------------------------------------------------------------------
# add_obstacle
# ---------------------------------------------------------------------------

class TestAddObstacle:
    def test_node_removed_from_graph(self):
        gm = GridManager(3, 3)
        gm.add_obstacle(Obstacle((1, 1)))
        assert (1, 1) not in gm.graph.nodes

    def test_obstacle_in_occupancy_map(self):
        gm = GridManager(3, 3)
        obs = Obstacle((1, 1))
        gm.add_obstacle(obs)
        assert gm.occupancyMap[(1, 1)] is obs

    def test_obstacle_disconnects_neighbors(self):
        gm = GridManager(3, 3)
        gm.add_obstacle(Obstacle((1, 0)))
        assert (1, 0) not in gm.get_neighbors((0, 0))


# ---------------------------------------------------------------------------
# get_neighbors
# ---------------------------------------------------------------------------

class TestGetNeighbors:
    def test_corner_node_has_three_neighbors(self):
        gm = GridManager(3, 3)
        assert len(gm.get_neighbors((0, 0))) == 3

    def test_center_node_has_eight_neighbors(self):
        gm = GridManager(3, 3)
        assert len(gm.get_neighbors((1, 1))) == 8

    def test_edge_node_has_five_neighbors(self):
        gm = GridManager(3, 3)
        assert len(gm.get_neighbors((1, 0))) == 5

    def test_removed_node_returns_empty(self):
        gm = GridManager(3, 3)
        gm.add_obstacle(Obstacle((1, 1)))
        assert gm.get_neighbors((1, 1)) == []


# ---------------------------------------------------------------------------
# place_entity / remove_entity / is_cell_occupied
# ---------------------------------------------------------------------------

class TestOccupancy:
    def test_initially_not_occupied(self):
        gm = GridManager(3, 3)
        assert gm.is_cell_occupied((0, 0)) is False

    def test_occupied_after_place_entity(self):
        gm = GridManager(3, 3)
        gm.place_entity(Exit((0, 0)))
        assert gm.is_cell_occupied((0, 0)) is True

    def test_not_occupied_after_remove_entity(self):
        gm = GridManager(3, 3)
        gm.place_entity(Exit((0, 0)))
        gm.remove_entity((0, 0))
        assert gm.is_cell_occupied((0, 0)) is False

    def test_place_entity_on_occupied_raises(self):
        gm = GridManager(3, 3)
        gm.place_entity(Exit((0, 0)))
        with pytest.raises(ValueError):
            gm.place_entity(Agent(1, (0, 0)))

    def test_remove_entity_nonexistent_does_not_raise(self):
        gm = GridManager(3, 3)
        gm.remove_entity((0, 0))  # should not raise


# ---------------------------------------------------------------------------
# update_risk_map
# ---------------------------------------------------------------------------

class TestUpdateRiskMap:
    def test_cardinal_neighbor_risk(self):
        # hazard at (2,2), intensity=10, radius=2
        # node (2,1): euclidean dist=1.0, risk=10.0
        # all edges entering (2,1): base_weight + 10.0
        # edge (2,0)->(2,1) is cardinal: 1.0 + 10.0 = 11.0
        gm = GridManager(5, 5)
        gm.update_risk_map([Hazard((2, 2), risk_radius=2, intensity=10)])
        assert gm.graph[(2, 0)][(2, 1)]['weight'] == pytest.approx(11.0)

    def test_diagonal_neighbor_risk(self):
        # node (1,1): euclidean dist=sqrt(2) from (2,2), risk=10/sqrt(2)
        # edge (0,0)->(1,1) is diagonal: sqrt(2) + 10/sqrt(2)
        gm = GridManager(5, 5)
        gm.update_risk_map([Hazard((2, 2), risk_radius=2, intensity=10)])
        expected = math.sqrt(2) + 10 / math.sqrt(2)
        assert gm.graph[(0, 0)][(1, 1)]['weight'] == pytest.approx(expected)

    def test_two_hop_cardinal_risk(self):
        # node (0,2): euclidean dist=2.0 from (2,2), risk=5.0
        # edge (0,1)->(0,2) is cardinal: 1.0 + 5.0 = 6.0
        gm = GridManager(5, 5)
        gm.update_risk_map([Hazard((2, 2), risk_radius=2, intensity=10)])
        assert gm.graph[(0, 1)][(0, 2)]['weight'] == pytest.approx(6.0)

    def test_risk_resets_on_second_call(self):
        gm = GridManager(5, 5)
        gm.update_risk_map([Hazard((2, 2), risk_radius=2, intensity=10)])
        gm.update_risk_map([])
        assert gm.graph[(2, 0)][(2, 1)]['weight'] == pytest.approx(1.0)

    def test_unaffected_edge_unchanged(self):
        gm = GridManager(10, 10)
        gm.update_risk_map([Hazard((2, 2), risk_radius=1, intensity=10)])
        assert gm.graph[(9, 8)][(9, 9)]['weight'] == pytest.approx(1.0)

    def test_hazard_on_removed_node_is_skipped(self):
        # hazard sitting on an obstacle node should not crash
        gm = GridManager(5, 5)
        gm.add_obstacle(Obstacle((2, 2)))
        gm.update_risk_map([Hazard((2, 2), risk_radius=2, intensity=10)])
        # no exception; base weights should be untouched
        assert gm.graph[(2, 0)][(2, 1)]['weight'] == pytest.approx(1.0)
