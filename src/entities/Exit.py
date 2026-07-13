from __future__ import annotations
from typing import TYPE_CHECKING
from .Entity import Entity

if TYPE_CHECKING:
    from .Agent import Agent


class Exit(Entity):
    def __init__(self, pos: tuple[int, int], width: int = 1) -> None:
        super().__init__(pos)
        self.width: int = width
        self.total_evacuated: int = 0

    def evacuate(self, agent: Agent) -> None:
        agent._evacuated = True
        self.total_evacuated += 1
