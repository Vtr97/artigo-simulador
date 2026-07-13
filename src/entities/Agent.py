from __future__ import annotations
from typing import TYPE_CHECKING
from .Entity import Entity

if TYPE_CHECKING:
    from .Exit import Exit


class Agent(Entity):
    def __init__(self, id: int, pos: tuple[int, int]) -> None:
        super().__init__(pos)
        self.id = id
        self.current_pos = pos
        self.next_move: tuple[int, int] | None = None
        self.path_history: list[tuple[int, int]] = [pos]
        self.assigned_exit: Exit | None = None
        self._evacuated: bool = False

    @property
    def is_evacuated(self) -> bool:
        return self._evacuated

    def update_position(self, new_node: tuple[int, int]) -> None:
        self.current_pos = new_node
        self.pos = new_node
        self.path_history.append(new_node)
        self.next_move = None
