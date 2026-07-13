from .Entity import Entity


class Obstacle(Entity):
    def __init__(self, pos: tuple[int, int]) -> None:
        super().__init__(pos)
