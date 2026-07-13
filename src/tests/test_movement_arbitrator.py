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

    def test_two_agents_same_dest_lower_id_wins(self):
        arbitrator = MovementArbitrator()
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))

        requested_moves = {
            a1: (1, 1),
            a2: (1, 1),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        assert approved[a1] == (1, 1)
        assert approved[a2] == a2.current_pos

    def test_three_agents_same_dest(self):
        arbitrator = MovementArbitrator()
        a3 = Agent(3, (0, 2))
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))

        requested_moves = {
            a3: (1, 1),
            a1: (1, 1),
            a2: (1, 1),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        assert approved[a1] == (1, 1)
        assert approved[a2] == a2.current_pos
        assert approved[a3] == a3.current_pos

    def test_mixed_conflict_and_free(self):
        arbitrator = MovementArbitrator()
        a1 = Agent(1, (0, 0))
        a2 = Agent(2, (0, 1))
        a3 = Agent(3, (0, 2))

        requested_moves = {
            a1: (1, 1),
            a2: (1, 1),
            a3: (1, 2),
        }
        approved = arbitrator.resolve_conflicts(requested_moves)

        assert approved[a1] == (1, 1)
        assert approved[a2] == a2.current_pos
        assert approved[a3] == (1, 2)

    # -----------------------------------------------------------------------
    # Edge cases
    # -----------------------------------------------------------------------

    def test_empty_input(self):
        arbitrator = MovementArbitrator()

        approved = arbitrator.resolve_conflicts({})

        assert approved == {}
