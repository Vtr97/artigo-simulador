from abc import ABC


class Entity(ABC):
    """
    Base class for all entities in the simulation (Agent, Exit, Hazard, Obstacle).
    Attributes:
        pos (tuple[int, int]): The position of the entity in the grid.
    """
    def __init__(self, pos: tuple[int, int]) -> None:
        self.pos = pos
