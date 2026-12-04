import math

import pytest

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard
from utils import MetricsCollector


# ---------------------------------------------------------------------------
# calculate_tet / notify_evacuation
# ---------------------------------------------------------------------------

class TestCalculateTET:
    def test_returns_last_evacuation_tick(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agents = [Agent(1, (0, 0)), Agent(2, (0, 1))]

        collector = MetricsCollector(agents=agents, exits=[exit_], grid=grid)
        collector.notify_evacuation(5, agents[0])
        collector.notify_evacuation(8, agents[1])

        assert collector.calculate_tet() == 8

    def test_returns_none_when_no_evacuations(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agents = [Agent(1, (0, 0))]
        collector = MetricsCollector(agents=agents, exits=[exit_], grid=grid)

        assert collector.calculate_tet() is None

    def test_returns_zero_when_evacuation_at_tick_zero(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        collector.notify_evacuation(0, agent)

        assert collector.calculate_tet() == 0

    def test_notify_evacuation_overwrites_previous_tick_for_same_agent(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        collector.notify_evacuation(5, agent)
        collector.notify_evacuation(3, agent)  # overwrite with earlier tick

        assert collector.calculate_tet() == 3

    def test_simultaneous_evacuations(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (1, 0))
        collector = MetricsCollector(agents=[a1, a2], exits=[exit_], grid=grid)

        collector.notify_evacuation(7, a1)
        collector.notify_evacuation(7, a2)

        assert collector.calculate_tet() == 7


# ---------------------------------------------------------------------------
# record_state / calculate_mce
# ---------------------------------------------------------------------------

class TestRecordStateAndMCE:
    def test_uses_assigned_exit_per_tick(self):
        grid = GridManager(5, 5)
        e1 = Exit((0, 4))
        e2 = Exit((4, 4))
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (1, 0))
        a3 = Agent(3, (2, 0))
        a4 = Agent(4, (3, 0))
        agents = [a1, a2, a3, a4]

        collector = MetricsCollector(agents=agents, exits=[e1, e2], grid=grid)

        a1.assigned_exit = e1
        a2.assigned_exit = e1
        a3.assigned_exit = e2
        a4.assigned_exit = e2
        collector.record_state(tick=0, agents=agents, exits=[e1, e2], grid=grid)

        a2.assigned_exit = e2
        collector.record_state(tick=1, agents=agents, exits=[e1, e2], grid=grid)

        assert collector.calculate_mce() == 3

    def test_returns_zero_when_no_snapshots(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agents = [Agent(1, (0, 0))]
        collector = MetricsCollector(agents=agents, exits=[exit_], grid=grid)

        assert collector.calculate_mce() == 0

    def test_record_state_with_empty_exits_records_zero(self):
        grid = GridManager(3, 3)
        agents = [Agent(1, (0, 0))]
        collector = MetricsCollector(agents=agents, exits=[], grid=grid)

        collector.record_state(tick=0, agents=agents, exits=[], grid=grid)

        assert collector.calculate_mce() == 0

    def test_does_not_count_evacuated_agents(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        agent.assigned_exit = exit_
        exit_.evacuate(agent)
        collector.record_state(tick=0, agents=[agent], exits=[exit_], grid=grid)

        assert collector.calculate_mce() == 0

    def test_tracks_maximum_across_ticks(self):
        grid = GridManager(5, 5)
        exit_ = Exit((4, 4))
        agents = [Agent(i, (i, 0)) for i in range(4)]
        collector = MetricsCollector(agents=agents, exits=[exit_], grid=grid)

        for agent in agents:
            agent.assigned_exit = exit_
        collector.record_state(tick=0, agents=agents, exits=[exit_], grid=grid)

        exit_.evacuate(agents[0])
        exit_.evacuate(agents[1])
        collector.record_state(tick=1, agents=agents, exits=[exit_], grid=grid)

        assert collector.calculate_mce() == 4


# ---------------------------------------------------------------------------
# calculate_aps
# ---------------------------------------------------------------------------

class TestCalculateAPS:
    def test_is_one_for_optimal_path(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 0))
        agent = Agent(1, (0, 0))

        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        agent.update_position((1, 0))
        agent.update_position((2, 0))
        exit_.evacuate(agent)

        assert collector.calculate_aps() == pytest.approx(1.0)

    def test_greater_than_one_for_detour(self):
        grid = GridManager(4, 4)
        exit_ = Exit((2, 0))
        agent = Agent(1, (0, 0))

        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        agent.update_position((0, 1))
        agent.update_position((1, 1))
        agent.update_position((2, 0))
        exit_.evacuate(agent)

        # real dist: 1.0 + 1.0 + sqrt(2); theoretical: 2.0 -> APS = 1 + sqrt(2)/2
        assert collector.calculate_aps() == pytest.approx(1 + math.sqrt(2) / 2)

    def test_returns_zero_when_no_agents_evacuated(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 0))
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        assert collector.calculate_aps() == 0.0

    def test_skips_agent_with_unreachable_exit(self):
        grid = GridManager(2, 2)
        neighbors = list(grid.graph.neighbors((1, 1)))
        for nb in neighbors:
            grid.graph.remove_edge((1, 1), nb)

        exit_ = Exit((1, 1))
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        exit_.evacuate(agent)

        assert collector.calculate_aps() == 0.0

    def test_averages_multiple_agents(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 0))
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 0))
        collector = MetricsCollector(agents=[a1, a2], exits=[exit_], grid=grid)

        # a1: optimal — 2 steps, theoretical = 2 -> stretch = 1.0
        a1.update_position((1, 0))
        a1.update_position((2, 0))
        exit_.evacuate(a1)

        # a2: detour — 4 steps, theoretical = 2 -> stretch = 2.0
        a2.update_position((0, 1))
        a2.update_position((1, 1))
        a2.update_position((2, 1))
        a2.update_position((2, 0))
        exit_.evacuate(a2)

        assert collector.calculate_aps() == pytest.approx(1.5)

    def test_only_evacuated_agents_count(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 0))
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 0))
        collector = MetricsCollector(agents=[a1, a2], exits=[exit_], grid=grid)

        a1.update_position((1, 0))
        a1.update_position((2, 0))
        exit_.evacuate(a1)
        # a2 not evacuated -> excluded

        assert collector.calculate_aps() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# record_algorithm_time / calculate_execution_time
# ---------------------------------------------------------------------------

class TestCalculateExecutionTime:
    def test_accumulates_total_and_mean(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        agents = [Agent(1, (0, 0))]
        collector = MetricsCollector(agents=agents, exits=[exit_], grid=grid)

        collector.record_algorithm_time(0.01)
        collector.record_algorithm_time(0.02)
        collector.record_algorithm_time(0.03)

        data = collector.calculate_execution_time()
        assert data["ticks"] == 3
        assert data["total"] == pytest.approx(0.06)
        assert data["mean_per_tick"] == pytest.approx(0.02)

    def test_returns_zeros_when_no_times_recorded(self):
        grid = GridManager(3, 3)
        collector = MetricsCollector(agents=[], exits=[], grid=grid)

        data = collector.calculate_execution_time()

        assert data["ticks"] == 0
        assert data["total"] == pytest.approx(0.0)
        assert data["mean_per_tick"] == pytest.approx(0.0)

    def test_single_recording(self):
        grid = GridManager(3, 3)
        collector = MetricsCollector(agents=[], exits=[], grid=grid)

        collector.record_algorithm_time(0.05)

        data = collector.calculate_execution_time()
        assert data["ticks"] == 1
        assert data["total"] == pytest.approx(0.05)
        assert data["mean_per_tick"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# calculate_average_risk
# ---------------------------------------------------------------------------

class TestCalculateAverageRisk:
    def test_uses_hazards_over_path_history(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        hazard = Hazard((1, 1), risk_radius=1, intensity=10.0)
        agent = Agent(1, (0, 1))

        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        # risk = intensity / distance³ = 10.0 / 1.0³ = 10.0
        agent.path_history = [(0, 1)]

        assert collector.calculate_average_risk([hazard]) == pytest.approx(10.0)

    def test_returns_zero_with_no_hazards(self):
        grid = GridManager(3, 3)
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[], grid=grid)

        agent.path_history = [(0, 0), (1, 0)]

        assert collector.calculate_average_risk([]) == pytest.approx(0.0)

    def test_returns_zero_with_no_agents(self):
        grid = GridManager(3, 3)
        hazard = Hazard((1, 1), risk_radius=1, intensity=5.0)
        collector = MetricsCollector(agents=[], exits=[], grid=grid)

        assert collector.calculate_average_risk([hazard]) == pytest.approx(0.0)

    def test_returns_zero_with_empty_path_histories(self):
        grid = GridManager(3, 3)
        hazard = Hazard((1, 1), risk_radius=2, intensity=10.0)
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[], grid=grid)

        agent.path_history = []

        assert collector.calculate_average_risk([hazard]) == pytest.approx(0.0)

    def test_node_outside_hazard_radius_has_zero_risk(self):
        grid = GridManager(5, 5)
        hazard = Hazard((4, 4), risk_radius=1, intensity=10.0)
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[], grid=grid)

        agent.path_history = [(0, 0)]

        assert collector.calculate_average_risk([hazard]) == pytest.approx(0.0)

    def test_multiple_hazards_accumulate(self):
        grid = GridManager(3, 3)
        # Two hazards both at distance 1 from (0, 1) -> total risk = 5.0 + 5.0 = 10.0
        h1 = Hazard((0, 0), risk_radius=1, intensity=5.0)
        h2 = Hazard((0, 2), risk_radius=1, intensity=5.0)
        agent = Agent(1, (0, 1))
        collector = MetricsCollector(agents=[agent], exits=[], grid=grid)

        agent.path_history = [(0, 1)]

        assert collector.calculate_average_risk([h1, h2]) == pytest.approx(10.0)

    def test_averages_across_agents(self):
        grid = GridManager(3, 3)
        # a1 at (0,0): dist to hazard (1,0) = 1.0 -> risk 4.0
        # a2 at (2,2): outside radius -> risk 0.0
        hazard = Hazard((1, 0), risk_radius=1, intensity=4.0)
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (2, 2))
        collector = MetricsCollector(agents=[a1, a2], exits=[], grid=grid)

        a1.path_history = [(0, 0)]
        a2.path_history = [(2, 2)]

        assert collector.calculate_average_risk([hazard]) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# finalize / get_summary
# ---------------------------------------------------------------------------

class TestFinalizeAndSummary:
    def test_get_summary_contains_expected_keys(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 2))
        hazard = Hazard((1, 1), risk_radius=1, intensity=10.0)
        agents = [Agent(1, (0, 0))]
        collector = MetricsCollector(agents=agents, exits=[exit_], grid=grid)

        summary = collector.get_summary(hazards=[hazard])

        assert "tet" in summary
        assert "mce" in summary
        assert "aps" in summary
        assert "execution_time" in summary
        assert "average_path_risk" in summary
        assert "finalized" in summary

    def test_finalize_sets_finalized_flag(self):
        grid = GridManager(3, 3)
        collector = MetricsCollector(agents=[], exits=[], grid=grid)

        assert collector.get_summary()["finalized"] is False

        collector.finalize()

        assert collector.get_summary()["finalized"] is True

    def test_without_hazards_excludes_average_path_risk(self):
        grid = GridManager(3, 3)
        collector = MetricsCollector(agents=[], exits=[], grid=grid)

        assert "average_path_risk" not in collector.get_summary()

    def test_with_hazards_none_excludes_average_path_risk(self):
        grid = GridManager(3, 3)
        collector = MetricsCollector(agents=[], exits=[], grid=grid)

        assert "average_path_risk" not in collector.get_summary(hazards=None)

    def test_summary_values_match_individual_calculations(self):
        grid = GridManager(3, 3)
        exit_ = Exit((2, 0))
        hazard = Hazard((0, 1), risk_radius=1, intensity=3.0)
        agent = Agent(1, (0, 0))
        collector = MetricsCollector(agents=[agent], exits=[exit_], grid=grid)

        collector.notify_evacuation(4, agent)
        collector.record_algorithm_time(0.01)
        agent.update_position((1, 0))
        agent.update_position((2, 0))
        exit_.evacuate(agent)

        summary = collector.get_summary(hazards=[hazard])

        assert summary["tet"] == collector.calculate_tet()
        assert summary["mce"] == collector.calculate_mce()
        assert summary["aps"] == collector.calculate_aps()
        assert summary["average_path_risk"] == collector.calculate_average_risk([hazard])
