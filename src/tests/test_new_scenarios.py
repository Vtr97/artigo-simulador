import pytest
import networkx as nx

from config.schema import (
    load_scenario,
    build_simulation,
    _build_obstacles_shopping_mall,
    _build_obstacles_school,
    get_school_rooms,
)
from core.grid_manager import GridManager


class TestShoppingMallLayout:
    def test_obstacle_generation_dimensions(self):
        obs = _build_obstacles_shopping_mall(100, 100)
        assert len(obs) > 1000
        assert all(0 <= o.pos[0] < 100 and 0 <= o.pos[1] < 100 for o in obs)

    def test_invalid_dimensions_raises(self):
        with pytest.raises(ValueError, match="100x100"):
            _build_obstacles_shopping_mall(50, 50)

    def test_graph_connectivity(self):
        obs = _build_obstacles_shopping_mall(100, 100)
        gm = GridManager(100, 100)
        for o in obs:
            gm.add_obstacle(o)
        ug = gm.graph.to_undirected()
        comps = list(nx.connected_components(ug))
        assert len(comps) == 1, "Shopping mall layout must be fully connected"

    def test_load_and_build(self):
        cfg = load_scenario("src/config/scenarios/shopping.yaml")
        grid, agents, exits, hazards, obstacles = build_simulation(cfg)
        assert len(exits) == 18
        assert len(hazards) == 36
        assert len(agents) == 500
        assert len(obstacles) > 1000


class TestSchoolLayout:
    def test_obstacle_generation_dimensions_42x50(self):
        obs = _build_obstacles_school(42, 50)
        assert len(obs) > 400
        assert all(0 <= o.pos[0] < 42 and 0 <= o.pos[1] < 50 for o in obs)

    def test_obstacle_generation_dimensions_100x100(self):
        obs = _build_obstacles_school(100, 100)
        assert len(obs) > 1000
        assert all(0 <= o.pos[0] < 100 and 0 <= o.pos[1] < 100 for o in obs)

    def test_invalid_dimensions_raises(self):
        with pytest.raises(ValueError, match="42x50 or 100x100"):
            _build_obstacles_school(80, 80)

    def test_get_school_rooms_42x50(self):
        rooms = get_school_rooms(42, 50)
        assert len(rooms) == 16
        for r in rooms:
            xs = [p[0] for p in r]
            ys = [p[1] for p in r]
            rw = max(xs) - min(xs) + 1
            rh = max(ys) - min(ys) + 1
            assert rw == 7 and rh == 9, f"Expected 7x9m room, got {rw}x{rh}"
            assert len(r) == 63

    def test_get_school_rooms_100x100(self):
        rooms = get_school_rooms(100, 100)
        assert len(rooms) == 14

    def test_graph_connectivity_42x50(self):
        obs = _build_obstacles_school(42, 50)
        gm = GridManager(42, 50)
        for o in obs:
            gm.add_obstacle(o)
        ug = gm.graph.to_undirected()
        comps = list(nx.connected_components(ug))
        assert len(comps) == 1, "School 42x50 layout must be fully connected"

    def test_school_balanced_placement_42x50(self):
        cfg = load_scenario("src/config/scenarios/school.yaml")
        grid, agents, exits, hazards, obstacles = build_simulation(cfg)
        assert len(exits) == 4
        assert len(hazards) == 16
        assert len(agents) == 160
        assert len(obstacles) > 400
        
        # Check that agents are uniquely placed
        positions = [a.current_pos for a in agents]
        assert len(set(positions)) == 160
        hazard_positions = {h.pos for h in hazards}
        assert not (set(positions) & hazard_positions)

        # Check that all agents are inside the 16 rooms
        rooms = get_school_rooms(42, 50)
        all_room_cells = {p for r in rooms for p in r}
        for pos in positions:
            assert pos in all_room_cells, f"Agent at {pos} is not inside any room!"

        # Check balanced placement: 160 agents across 16 rooms = exactly 10 per room!
        for i, room in enumerate(rooms):
            room_set = set(room)
            count = sum(1 for p in positions if p in room_set)
            assert count == 10, f"Room {i} has {count} agents, expected 10"
