import pytest

from entities import Agent, Exit, Hazard, Obstacle
from entities.Entity import Entity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class SimpleGridGraph:
    """Grafo de grade simples para testes do Hazard."""

    def __init__(self, nodes: set[tuple[int, int]]):
        self._nodes = nodes

    def neighbors(self, node: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = node
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [n for n in candidates if n in self._nodes]


# ---------------------------------------------------------------------------
# Entity (classe abstrata)
# ---------------------------------------------------------------------------

class TestEntity:
    def test_stores_position(self):
        class ConcreteEntity(Entity):
            pass

        e = ConcreteEntity((3, 5))
        assert e.pos == (3, 5)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class TestAgent:
    def test_init_sets_attributes(self):
        agent = Agent(id=1, pos=(2, 3))
        assert agent.id == 1
        assert agent.pos == (2, 3)
        assert agent.current_pos == (2, 3)
        assert agent.next_move is None
        assert agent.path_history == [(2, 3)]
        assert agent.assigned_exit is None

    def test_is_evacuated_initially_false(self):
        agent = Agent(id=0, pos=(0, 0))
        assert agent.is_evacuated is False

    def test_update_position_updates_pos(self):
        agent = Agent(id=1, pos=(0, 0))
        agent.update_position((1, 1))
        assert agent.pos == (1, 1)
        assert agent.current_pos == (1, 1)

    def test_update_position_appends_to_history(self):
        agent = Agent(id=1, pos=(0, 0))
        agent.update_position((1, 0))
        agent.update_position((2, 0))
        assert agent.path_history == [(0, 0), (1, 0), (2, 0)]

    def test_update_position_clears_next_move(self):
        agent = Agent(id=1, pos=(0, 0))
        agent.next_move = (1, 0)
        agent.update_position((1, 0))
        assert agent.next_move is None

    def test_is_evacuated_is_readonly_via_property(self):
        agent = Agent(id=1, pos=(0, 0))
        with pytest.raises(AttributeError):
            agent.is_evacuated = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Exit
# ---------------------------------------------------------------------------

class TestExit:
    def test_init_default_width(self):
        exit_ = Exit(pos=(5, 5))
        assert exit_.pos == (5, 5)
        assert exit_.width == 1
        assert exit_.total_evacuated == 0

    def test_init_custom_width(self):
        exit_ = Exit(pos=(3, 3), width=2)
        assert exit_.width == 2

    def test_evacuate_marks_agent(self):
        exit_ = Exit(pos=(0, 0))
        agent = Agent(id=1, pos=(0, 0))
        exit_.evacuate(agent)
        assert agent.is_evacuated is True

    def test_evacuate_increments_counter(self):
        exit_ = Exit(pos=(0, 0))
        agent1 = Agent(id=1, pos=(0, 0))
        agent2 = Agent(id=2, pos=(0, 0))
        exit_.evacuate(agent1)
        exit_.evacuate(agent2)
        assert exit_.total_evacuated == 2

    def test_evacuate_does_not_affect_other_agents(self):
        exit_ = Exit(pos=(0, 0))
        agent1 = Agent(id=1, pos=(0, 0))
        agent2 = Agent(id=2, pos=(1, 0))
        exit_.evacuate(agent1)
        assert agent2.is_evacuated is False


# ---------------------------------------------------------------------------
# Hazard
# ---------------------------------------------------------------------------

class TestHazard:
    def test_init_sets_attributes(self):
        hazard = Hazard(pos=(1, 1), risk_radius=3, intensity=6.0)
        assert hazard.pos == (1, 1)
        assert hazard.risk_radius == 3
        assert hazard.intensity == 6.0

    def test_get_affected_nodes_excludes_hazard_pos(self):
        """O nó do próprio hazard não deve aparecer nos afetados."""
        nodes = {(0, 0), (1, 0), (2, 0)}
        graph = SimpleGridGraph(nodes)
        hazard = Hazard(pos=(0, 0), risk_radius=2, intensity=4.0)
        affected = hazard.get_affected_nodes(graph)
        assert (0, 0) not in affected

    def test_get_affected_nodes_risk_weight(self):
        """Peso de risco = intensidade / distância."""
        nodes = {(0, 0), (1, 0), (2, 0), (3, 0)}
        graph = SimpleGridGraph(nodes)
        hazard = Hazard(pos=(0, 0), risk_radius=2, intensity=4.0)
        affected = hazard.get_affected_nodes(graph)
        assert affected[(1, 0)] == pytest.approx(4.0)   # 4.0 / 1
        assert affected[(2, 0)] == pytest.approx(2.0)   # 4.0 / 2

    def test_get_affected_nodes_respects_radius(self):
        """Nós além do risk_radius não devem ser incluídos."""
        nodes = {(0, 0), (1, 0), (2, 0), (3, 0)}
        graph = SimpleGridGraph(nodes)
        hazard = Hazard(pos=(0, 0), risk_radius=2, intensity=4.0)
        affected = hazard.get_affected_nodes(graph)
        assert (3, 0) not in affected

    def test_get_affected_nodes_empty_graph(self):
        """Hazard sem vizinhos retorna dict vazio."""
        graph = SimpleGridGraph({(0, 0)})
        hazard = Hazard(pos=(0, 0), risk_radius=3, intensity=5.0)
        affected = hazard.get_affected_nodes(graph)
        assert affected == {}

    def test_get_affected_nodes_radius_zero(self):
        """risk_radius=0 não alcança nenhum vizinho."""
        nodes = {(0, 0), (1, 0)}
        graph = SimpleGridGraph(nodes)
        hazard = Hazard(pos=(0, 0), risk_radius=0, intensity=5.0)
        affected = hazard.get_affected_nodes(graph)
        assert affected == {}


# ---------------------------------------------------------------------------
# Obstacle
# ---------------------------------------------------------------------------

class TestObstacle:
    def test_init_sets_pos(self):
        obstacle = Obstacle(pos=(4, 7))
        assert obstacle.pos == (4, 7)

    def test_is_entity_subclass(self):
        from entities.Entity import Entity
        obstacle = Obstacle(pos=(0, 0))
        assert isinstance(obstacle, Entity)
