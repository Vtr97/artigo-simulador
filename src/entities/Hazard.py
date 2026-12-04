from __future__ import annotations
from collections import deque
from .Entity import Entity


class Hazard(Entity):
    def __init__(self, pos: tuple[int, int], risk_radius: int = 0, intensity: float = 0.0) -> None:
        super().__init__(pos)
        self.risk_radius = risk_radius
        self.intensity = intensity

    def get_affected_nodes(self, graph) -> dict[tuple[int, int], float]:
        """BFS from hazard position up to risk_radius.
        Returns a dict mapping each affected node to its risk weight (intensity / distance).
        """
        affected: dict[tuple[int, int], float] = {}
        queue: deque[tuple[tuple[int, int], int]] = deque([(self.pos, 0)])
        visited: set[tuple[int, int]] = {self.pos}

        while queue:
            node, distance = queue.popleft()
            if distance > 0:
                affected[node] = self.intensity / distance
            if distance < self.risk_radius:
                for neighbor in graph.neighbors(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, distance + 1))

        return affected
