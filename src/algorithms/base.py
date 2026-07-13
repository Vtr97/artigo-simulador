from __future__ import annotations

from abc import ABC, abstractmethod

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard


class IEvacuationAlgorithm(ABC):
    @abstractmethod
    def compute_next_moves(
        self,
        grid: GridManager,
        agents: list[Agent],
        exits: list[Exit],
        hazards: list[Hazard],
    ) -> dict[Agent, tuple[int, int]]:
        """Computes the requested next move for each non-evacuated agent."""
        raise NotImplementedError