import math
from collections import deque

import networkx as nx

from entities import Hazard, Obstacle
from entities.Entity import Entity


class GridManager:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.graph: nx.DiGraph = self._build_graph()
        self.occupancyMap: dict[tuple[int, int], Entity] = {}

    def _build_graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for x in range(self.width):
            for y in range(self.height):
                g.add_node((x, y))
        for x in range(self.width):
            for y in range(self.height):
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx_, ny_ = x + dx, y + dy
                        if 0 <= nx_ < self.width and 0 <= ny_ < self.height:
                            w = math.sqrt(2) if dx != 0 and dy != 0 else 1.0
                            g.add_edge((x, y), (nx_, ny_), weight=w, base_weight=w)
        return g

    def add_obstacle(self, obstacle: Obstacle) -> None:
        """Stores the obstacle in the occupancyMap and removes its node from the
        routing graph, making it impassable to all algorithms naturally."""
        self.occupancyMap[obstacle.pos] = obstacle
        if obstacle.pos in self.graph:
            self.graph.remove_node(obstacle.pos)

    def make_impassable(self, pos: tuple[int, int]) -> None:
        """Removes a cell from the routing graph without adding it to the
        occupancy map (used for hazard cells after risk weights are set)."""
        if pos in self.graph:
            self.graph.remove_node(pos)

    def place_entity(self, entity: Entity) -> None:
        """Places a non-obstacle entity (Agent, Exit, Hazard) in the occupancyMap."""
        if entity.pos in self.occupancyMap:
            raise ValueError(f"Position {entity.pos} is already occupied.")
        self.occupancyMap[entity.pos] = entity

    def remove_entity(self, pos: tuple[int, int]) -> None:
        """Removes an entity from the occupancyMap (e.g. after an agent moves)."""
        self.occupancyMap.pop(pos, None)

    def get_neighbors(self, node: tuple[int, int]) -> list[tuple[int, int]]:
        """Returns reachable neighbors of a node (excludes removed obstacle nodes)."""
        if node not in self.graph:
            return []
        return list(self.graph.successors(node))

    def is_cell_occupied(self, node: tuple[int, int]) -> bool:
        return node in self.occupancyMap

    def update_risk_map(self, hazards: list[Hazard]) -> None:
        """Resets all edge weights to their base values, then adds risk penalties
        for each hazard via BFS. Risk on edge (A -> B):
            w(A, B) = base_weight(A, B) + intensity / euclidean_dist(B, hazard)
        """
        for u, v, data in self.graph.edges(data=True):
            data['weight'] = data['base_weight']

        for hazard in hazards:
            if hazard.pos not in self.graph:
                continue
            queue: deque[tuple[tuple[int, int], int]] = deque([(hazard.pos, 0)])
            visited: set[tuple[int, int]] = {hazard.pos}
            while queue:
                node, hops = queue.popleft()
                if hops > 0:
                    d = math.dist(node, hazard.pos)
                    risk = hazard.intensity / d
                    for pred in self.graph.predecessors(node):
                        self.graph[pred][node]['weight'] += risk
                if hops < hazard.risk_radius:
                    for neighbor in self.graph.successors(node):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append((neighbor, hops + 1))
