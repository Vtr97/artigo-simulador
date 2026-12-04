from __future__ import annotations

import math
from heapq import heappop, heappush

import networkx as nx

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard

from .base import IEvacuationAlgorithm


class BEMEAlgorithm(IEvacuationAlgorithm):
    """Balanced Evacuation Algorithm for Multiple Exits (BEME).

    Implements BEME (Kurdi et al., 2021) with static initial balanced assignment:
      1. Phase 1 — LSDL: Dijkstra per exit (reversed graph, base_weight) to build
         per-exit distance maps and sorted Local Shortest Distance Lists.
      2. Phase 2 — GSDL: balanced assignment via heap that picks the
         minimum-distance (pedestrian, exit) pair from all LSDL fronts, assigning
         agents to exits until each exit's capacity (ceil(NoP/NoE)) is reached.
         Calculated once at the beginning of evacuation to avoid dynamic redirection.
      3. Navigation: Each pedestrian follows greedy neighbor selection on the
         per-exit distance map toward its assigned exit in free flow.
    """

    def __init__(self) -> None:
        # per_exit_dist is based on base_weight (static geometry) — computed once.
        self._cached_per_exit_dist: dict[Exit, dict[tuple[int, int], float]] | None = None

    def reset(self) -> None:
        """Clears cached distance maps."""
        self._cached_per_exit_dist = None

    # ------------------------------------------------------------------
    # Step 1 — Per-exit distance maps
    # ------------------------------------------------------------------

    @staticmethod
    def _build_per_exit_dist(
        grid: GridManager,
        exits: list[Exit],
    ) -> dict[Exit, dict[tuple[int, int], float]]:
        """Dijkstra from each exit on the reversed graph using base_weight.

        Returns per-exit dict {node: distance_to_that_exit} for reachable nodes.
        Uses base_weight (geometry only) so that balancing is distance-based,
        independent of the risk penalty map.
        """
        reversed_graph = grid.graph.reverse(copy=True)
        per_exit_dist: dict[Exit, dict[tuple[int, int], float]] = {}

        for exit_ in exits:
            if exit_.pos not in reversed_graph:
                continue
            lengths = nx.single_source_dijkstra_path_length(
                reversed_graph, exit_.pos, weight="base_weight"
            )
            per_exit_dist[exit_] = dict(lengths)

        return per_exit_dist

    # ------------------------------------------------------------------
    # Step 2 — BEME balanced assignment (LSDL + GSDL)
    # ------------------------------------------------------------------

    @staticmethod
    def _assign_exits(
        agents: list[Agent],
        exits: list[Exit],
        per_exit_dist: dict[Exit, dict[tuple[int, int], float]],
    ) -> dict[Agent, Exit]:
        """Implements BEME Phases 1 and 2 from Kurdi et al. (2021).

        Phase 1: For each reachable exit, build LSDL = list of (dist, agent.id, agent)
                 sorted in ascending distance order.
        Phase 2: Repeatedly scan all LSDL fronts (GSDL) to find the global minimum
                 (dist, agent.id) pair. Assign the agent to that exit if its capacity
                 list (CL) is not yet full; advance the LSDL pointer. Stop when all
                 exits are full or all reachable agents are assigned.
                 Unassigned agents fall back to the nearest reachable exit.
        """
        if not exits or not agents:
            return {}

        exit_list = [e for e in exits if e in per_exit_dist]
        if not exit_list:
            return {}

        nop = len(agents)
        noe = len(exit_list)
        capacity = math.ceil(nop / noe)

        # Phase 1 — build one sorted LSDL per exit
        lsdl: list[list[tuple[float, int, Agent]]] = [
            sorted(
                (
                    (per_exit_dist[e].get(a.current_pos, math.inf), a.id, a)
                    for a in agents
                ),
                key=lambda x: (x[0], x[1]),
            )
            for e in exit_list
        ]
        pointers: list[int] = [0] * noe
        cl_count: list[int] = [0] * noe
        assigned: dict[Agent, Exit] = {}

        def advance(i: int) -> None:
            """Move pointer past agents already assigned or unreachable (dist=inf)."""
            lst = lsdl[i]
            while pointers[i] < len(lst):
                d, _, a = lst[pointers[i]]
                if a in assigned or d == math.inf:
                    pointers[i] += 1
                else:
                    break

        def push_front(i: int) -> None:
            """Push the current LSDL front for exit i onto the GSDL heap."""
            advance(i)
            if pointers[i] < len(lsdl[i]):
                d, aid, _ = lsdl[i][pointers[i]]
                heappush(gsdl, (d, aid, i))

        # Phase 2 — GSDL: min-heap of (dist, agent_id, exit_idx).
        # Initialise with the front item of each LSDL.
        gsdl: list[tuple[float, int, int]] = []
        for i in range(noe):
            push_front(i)

        while gsdl:
            dist, aid, best_i = heappop(gsdl)

            # Skip stale entries: CL full or front agent changed (already assigned).
            if cl_count[best_i] >= capacity:
                continue
            advance(best_i)
            if pointers[best_i] >= len(lsdl[best_i]):
                continue
            _, current_aid, best_agent = lsdl[best_i][pointers[best_i]]
            if current_aid != aid:
                # Stale entry — push real current front and retry.
                push_front(best_i)
                continue

            # Assign agent to exit, advance LSDL pointer.
            assigned[best_agent] = exit_list[best_i]
            cl_count[best_i] += 1
            pointers[best_i] += 1
            # Re-insert next front only while CL still has room.
            if cl_count[best_i] < capacity:
                push_front(best_i)

        # Fallback: agents not yet assigned → nearest reachable exit by distance
        for agent in agents:
            if agent in assigned:
                continue
            best_exit: Exit | None = None
            best_d = math.inf
            for exit_, dist_map in per_exit_dist.items():
                d = dist_map.get(agent.current_pos, math.inf)
                if d < best_d:
                    best_d = d
                    best_exit = exit_
            if best_exit is not None:
                assigned[agent] = best_exit

        return assigned

    # ------------------------------------------------------------------
    # Step 3 — Navigation toward assigned exit
    # ------------------------------------------------------------------

    @staticmethod
    def _get_next_hop(
        grid: GridManager,
        agent: Agent,
        assigned_exit: Exit,
        dist_map: dict[tuple[int, int], float],
    ) -> tuple[int, int]:
        """Move one step toward assigned_exit by choosing the neighbor with the
        smallest distance in dist_map.

        Constraints:
          - Skip the previous position in path_history (anti-backtracking).
          - Assumes free flow: chooses the adjacent cell strictly minimizing remaining
            distance to assigned_exit without proactively dodging other agents.
          - Fall back to current_pos if no valid neighbor reduces the distance.
        """
        current_pos = agent.current_pos
        if current_pos not in grid.graph:
            return current_pos

        backtrack_node: tuple[int, int] | None = (
            agent.path_history[-2] if len(agent.path_history) >= 2 else None
        )

        current_dist = dist_map.get(current_pos, math.inf)
        best_neighbor: tuple[int, int] | None = None
        best_dist = current_dist  # only move if we strictly reduce distance

        for neighbor in grid.get_neighbors(current_pos):
            if neighbor == backtrack_node:
                continue
            neighbor_dist = dist_map.get(neighbor, math.inf)
            if neighbor_dist < best_dist:
                best_dist = neighbor_dist
                best_neighbor = neighbor

        return best_neighbor if best_neighbor is not None else current_pos

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute_next_moves(
        self,
        grid: GridManager,
        agents: list[Agent],
        exits: list[Exit],
        hazards: list[Hazard],
    ) -> dict[Agent, tuple[int, int]]:
        del hazards  # BEME uses base_weight geometry; hazard weights not in scope

        requested_moves: dict[Agent, tuple[int, int]] = {}
        active_agents = [a for a in agents if not a.is_evacuated]

        if not exits:
            for agent in active_agents:
                requested_moves[agent] = agent.current_pos
            return requested_moves

        # Step 1: per-exit distance maps (base_weight, reversed graph)
        # Cached: base_weight is static geometry, never changes between ticks.
        if self._cached_per_exit_dist is None:
            self._cached_per_exit_dist = self._build_per_exit_dist(grid, exits)
        per_exit_dist = self._cached_per_exit_dist

        # Step 2: balanced exit assignment via LSDL/GSDL (static initial allocation)
        # Allocate exits only once per agent at start to prevent dynamic redirection / ping-pong.
        unassigned_agents = [a for a in active_agents if a.assigned_exit is None]
        if unassigned_agents:
            new_assignments = self._assign_exits(unassigned_agents, exits, per_exit_dist)
            for agent, exit_ in new_assignments.items():
                agent.assigned_exit = exit_

        # Step 3: navigate each agent one step toward its assigned exit
        for agent in active_agents:
            assigned_exit = agent.assigned_exit
            if assigned_exit is None:
                requested_moves[agent] = agent.current_pos
                continue

            dist_map = per_exit_dist.get(assigned_exit, {})
            requested_moves[agent] = self._get_next_hop(
                grid, agent, assigned_exit, dist_map
            )

        return requested_moves
