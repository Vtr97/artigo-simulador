from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from entities import Agent


class MovementArbitrator:
    """Resolves movement conflicts when multiple agents request the same cell."""

    def resolve_conflicts(
        self,
        requested_moves: dict[Agent, tuple[int, int]],
    ) -> dict[Agent, tuple[int, int]]:
        """Returns approved moves using deterministic tie-breaking by lower agent id.

        Agents that lose a conflict remain in their current position.
        """
        approved_moves: dict[Agent, tuple[int, int]] = {}
        requests_by_destination: dict[tuple[int, int], list[Agent]] = defaultdict(list)

        for agent, destination in requested_moves.items():
            requests_by_destination[destination].append(agent)

        for destination, agents in requests_by_destination.items():
            if len(agents) == 1:
                approved_moves[agents[0]] = destination
                continue

            winner = min(agents, key=lambda agent: agent.id)
            approved_moves[winner] = destination

            for loser in agents:
                if loser is winner:
                    continue
                approved_moves[loser] = loser.current_pos

        return approved_moves
