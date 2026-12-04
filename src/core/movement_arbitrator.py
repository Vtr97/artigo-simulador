from __future__ import annotations

import random
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from entities import Agent


class MovementArbitrator:
    """Resolves movement conflicts when multiple agents request the same cell,
    using stochastic tie-breaking with equal probability.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def set_seed(self, seed: int | None) -> None:
        self._rng = random.Random(seed)

    def resolve_conflicts(
        self,
        requested_moves: dict[Agent, tuple[int, int]],
        occupied_cells: set[tuple[int, int]] | None = None,
        exit_cells: set[tuple[int, int]] | None = None,
    ) -> dict[Agent, tuple[int, int]]:
        """Returns approved moves using stochastic tie-breaking with equal probability.

        Agents that lose a conflict or whose target cell is not free remain in
        their current position.
        """
        if not requested_moves:
            return {}

        exit_set = exit_cells or set()
        requests_by_destination: dict[tuple[int, int], list[Agent]] = defaultdict(list)

        for agent, destination in requested_moves.items():
            requests_by_destination[destination].append(agent)

        candidate_moves: dict[Agent, tuple[int, int]] = {}

        for destination, agents in requests_by_destination.items():
            if len(agents) == 1:
                candidate_moves[agents[0]] = destination
                continue

            # Stochastic tie-breaking: pick one winner uniformly at random
            winner = self._rng.choice(agents)
            candidate_moves[winner] = destination

            for loser in agents:
                if loser is not winner:
                    candidate_moves[loser] = loser.current_pos

        if occupied_cells is None:
            return candidate_moves

        # Occupancy validation: verify that target cells are free
        # Map each occupied cell to the agent currently occupying it (if in requested_moves)
        occupant_at_pos: dict[tuple[int, int], Agent] = {
            agent.current_pos: agent for agent in requested_moves
        }

        # Iteratively block agents whose destination is occupied by an agent that stays,
        # or where a swap collision occurs.
        changed = True
        while changed:
            changed = False
            for agent, target in list(candidate_moves.items()):
                if target == agent.current_pos:
                    continue

                # Exit cells are free if not occupied by an agent that is staying in place
                occupant = occupant_at_pos.get(target)

                # If target is occupied by someone not in requested_moves or staying in place:
                if occupant is not None:
                    # Check swap collision (A -> B.pos and B -> A.pos)
                    if candidate_moves.get(occupant) == agent.current_pos:
                        candidate_moves[agent] = agent.current_pos
                        candidate_moves[occupant] = occupant.current_pos
                        changed = True
                        continue

                    # If occupant is not moving out of target
                    if candidate_moves.get(occupant) == target:
                        candidate_moves[agent] = agent.current_pos
                        changed = True
                        continue
                elif target in occupied_cells and target not in exit_set:
                    # Occupied by an entity not participating in requested moves (e.g. non-moving entity)
                    candidate_moves[agent] = agent.current_pos
                    changed = True

        return candidate_moves

