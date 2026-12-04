from core import MovementArbitrator
from entities import Agent


# ---------------------------------------------------------------------------
# resolve_conflicts
# ---------------------------------------------------------------------------

class TestMovementArbitrator:
    # -----------------------------------------------------------------------
    # No conflict
    # -----------------------------------------------------------------------

    def test_single_agent_no_conflict(self):
        arbitrator = MovementArbitrator()
        a1 = Agent(1, (0, 0))

        requested_moves = {a1: (1, 0)}
        approved = arbitrator.resolve_conflicts(requested_moves)

        assert approved == {a1: (1, 0)}

    def test_no_conflicts_multiple_dests(self):
        arbitrator = MovementArbitrator()
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))
        a3 = Agent(3, (0, 2))

        requested_moves = {
            a1: (1, 0),
            a2: (1, 1),
            a3: (1, 2),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        assert approved == requested_moves

    # -----------------------------------------------------------------------
    # Conflict resolution
    # -----------------------------------------------------------------------

    # -----------------------------------------------------------------------
    # Conflict resolution
    # -----------------------------------------------------------------------

    def test_two_agents_same_dest_stochastic(self):
        arbitrator = MovementArbitrator(seed=42)
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))

        requested_moves = {
            a1: (1, 1),
            a2: (1, 1),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        # Exactly one agent gets (1, 1), the other remains in current_pos
        winners = [a for a in (a1, a2) if approved[a] == (1, 1)]
        assert len(winners) == 1
        loser = a2 if winners[0] == a1 else a1
        assert approved[loser] == loser.current_pos

    def test_seed_determinism(self):
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))
        req = {a1: (1, 1), a2: (1, 1)}

        arb1 = MovementArbitrator(seed=123)
        res1 = arb1.resolve_conflicts(req)

        arb2 = MovementArbitrator(seed=123)
        res2 = arb2.resolve_conflicts(req)

        assert res1 == res2

    def test_stochastic_uniform_distribution(self):
        # Over many trials, both agents should win roughly 50% of the time
        wins_a1 = 0
        trials = 500
        for seed in range(trials):
            arbitrator = MovementArbitrator(seed=seed)
            a1 = Agent(1, (0, 0))
            a2 = Agent(2, (0, 1))
            approved = arbitrator.resolve_conflicts({a1: (1, 1), a2: (1, 1)})
            if approved[a1] == (1, 1):
                wins_a1 += 1

        assert 175 < wins_a1 < 325

    def test_three_agents_same_dest(self):
        arbitrator = MovementArbitrator(seed=42)
        a3 = Agent(3, (0, 2))
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))

        requested_moves = {
            a3: (1, 1),
            a1: (1, 1),
            a2: (1, 1),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        winners = [a for a in (a1, a2, a3) if approved[a] == (1, 1)]
        assert len(winners) == 1
        for loser in (a1, a2, a3):
            if loser != winners[0]:
                assert approved[loser] == loser.current_pos

    def test_mixed_conflict_and_free(self):
        arbitrator = MovementArbitrator(seed=42)
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))
        a3 = Agent(3, (0, 2))

        requested_moves = {
            a1: (1, 1),
            a2: (1, 1),
            a3: (1, 2),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        # a3 gets its uncontested destination
        assert approved[a3] == (1, 2)
        # Exactly one of a1, a2 gets (1, 1)
        winners = [a for a in (a1, a2) if approved[a] == (1, 1)]
        assert len(winners) == 1

    def test_occupied_destination_blocks_movement(self):
        arbitrator = MovementArbitrator()
        a1 = Agent(1, (0, 0))
        # Destination (1, 0) is occupied by an obstacle/non-moving entity
        approved = arbitrator.resolve_conflicts(
            {a1: (1, 0)},
            occupied_cells={(1, 0)},
            exit_cells=set(),
        )
        assert approved[a1] == (0, 0)

    def test_swap_collision_blocked(self):
        arbitrator = MovementArbitrator()
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (1, 0))
        # a1 wants (1, 0) and a2 wants (0, 0) -> swap collision
        approved = arbitrator.resolve_conflicts(
            {a1: (1, 0), a2: (0, 0)},
            occupied_cells={(0, 0), (1, 0)},
            exit_cells=set(),
        )
        assert approved[a1] == (0, 0)
        assert approved[a2] == (1, 0)

    # -----------------------------------------------------------------------
    # Edge cases
    # -----------------------------------------------------------------------

    def test_empty_input(self):
        arbitrator = MovementArbitrator()

        approved = arbitrator.resolve_conflicts({})

        assert approved == {}
