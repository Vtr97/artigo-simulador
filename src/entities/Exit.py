from __future__ import annotations
from typing import TYPE_CHECKING
from .Entity import Entity

if TYPE_CHECKING:
    from .Agent import Agent


class Exit(Entity):
    """
    Represents an exit in the simulation.

    Attributes:
        pos (tuple[int, int]): The position of the exit.
        width (int): The width of the exit.
        total_evacuated (int): The total number of agents evacuated through this exit.
    """
    def __init__(self, pos: tuple[int, int], width: int = 1) -> None:
        super().__init__(pos)
        self.width: int = width
        self.total_evacuated: int = 0

    def evacuate(self, agent: Agent) -> None:
        agent._evacuated = True
        self.total_evacuated += 1
