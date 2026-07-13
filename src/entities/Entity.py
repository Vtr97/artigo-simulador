from abc import ABC


class Entity(ABC):
    def __init__(self, pos: tuple[int, int]) -> None:
        self.pos = pos
