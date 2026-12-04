from __future__ import annotations
from typing import TYPE_CHECKING
from .Entity import Entity

if TYPE_CHECKING:
    from .Exit import Exit


class Agent(Entity):
    """
    Represents an evacuation agent in the simulation.

    Attributes:
        id (int): The unique identifier of the agent.
        current_pos (tuple[int, int]): The current position of the agent.
        next_move (tuple[int, int] | None): The next move of the agent.
        path_history (list[tuple[int, int]]): The history of positions the agent has visited.
        assigned_exit (Exit | None): The exit assigned to the agent.
        _evacuated (bool): Whether the agent has been evacuated.
    """
    def __init__(self, id: int, pos: tuple[int, int]) -> None:
        super().__init__(pos)
        self.id = id
        self.current_pos = pos
        self.next_move: tuple[int, int] | None = None
        self.path_history: list[tuple[int, int]] = [pos]
        self.assigned_exit: Exit | None = None
        self._evacuated: bool = False
        self.time_until_next_move: float = 0.0

    @property
    def is_evacuated(self) -> bool:
        return self._evacuated

    @property
    def is_ready_to_move(self) -> bool:
        return self.time_until_next_move <= 0.0

    def update_position(self, new_node: tuple[int, int]) -> None:
        self.current_pos = new_node
        self.pos = new_node
        self.path_history.append(new_node)
        self.next_move = None
