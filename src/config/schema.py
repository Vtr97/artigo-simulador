from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from core.grid_manager import GridManager
from entities import Agent, Exit, Hazard, Obstacle


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class HazardConfig:
    pos: tuple[int, int]
    intensity: float = 0.0
    risk_radius: int = 0


@dataclass
class ExitConfig:
    pos: tuple[int, int]
    width: int = 1


@dataclass
class AgentConfig:
    count: int
    distribution: str = "uniform"
    seed: int = 42
    positions: list[tuple[int, int]] | None = None


@dataclass
class ScenarioConfig:
    scenario_id: str
    group: str
    description: str
    grid_width: int
    grid_height: int
    agents: AgentConfig
    exits: list[ExitConfig]
    hazards: list[HazardConfig] = field(default_factory=list)
    obstacle_layout: str = "none"
    obstacle_positions: list[tuple[int, int]] = field(default_factory=list)
    max_ticks: int = 10_000


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Parses a YAML scenario file into a ScenarioConfig."""
    with open(path) as fh:
        data = yaml.safe_load(fh)

    agents_raw = data.get("agents", {})
    dist = str(agents_raw.get("distribution", "uniform"))
    raw_positions = agents_raw.get("positions")
    positions: list[tuple[int, int]] | None = (
        [tuple(p) for p in raw_positions] if raw_positions is not None else None
    )
    count = (
        len(positions)
        if dist == "fixed" and positions is not None
        else int(agents_raw["count"])
    )
    agents = AgentConfig(
        count=count,
        distribution=dist,
        seed=int(agents_raw.get("seed", 42)),
        positions=positions,
    )

    exits = [
        ExitConfig(pos=tuple(e["pos"]), width=int(e.get("width", 1)))
        for e in data.get("exits", [])
    ]

    hazards = [
        HazardConfig(
            pos=tuple(h["pos"]),
            intensity=float(h.get("intensity", 0.0)),
            risk_radius=int(h.get("risk_radius", 0)),
        )
        for h in data.get("hazards", [])
    ]

    raw_obs_positions = data.get("obstacles", [])
    inline_obstacle_positions: list[tuple[int, int]] = [
        tuple(p) for p in raw_obs_positions  # type: ignore[misc]
    ]

    grid_raw = data["grid"]
    return ScenarioConfig(
        scenario_id=str(data["scenario_id"]),
        group=str(data["group"]),
        description=str(data["description"]),
        grid_width=int(grid_raw["width"]),
        grid_height=int(grid_raw["height"]),
        agents=agents,
        exits=exits,
        hazards=hazards,
        obstacle_layout=str(data.get("obstacle_layout", "none")),
        obstacle_positions=inline_obstacle_positions,
        max_ticks=int(data.get("max_ticks", 10_000)),
    )


# ---------------------------------------------------------------------------
# Obstacle layout builders
# ---------------------------------------------------------------------------


def _build_obstacles_corridor_central(width: int, height: int) -> list[Obstacle]:
    """Vertical wall at x=width//2 with a 10-cell opening at the center."""
    cx = width // 2
    opening_start = height // 2 - 5
    opening_end = height // 2 + 5
    return [
        Obstacle(pos=(cx, y))
        for y in range(height)
        if y < opening_start or y >= opening_end
    ]


def _build_obstacles_double_corridor(width: int, height: int) -> list[Obstacle]:
    """Two horizontal walls (y≈h/3, y≈2h/3) with staggered 10-cell openings."""
    wall1_y = height // 3
    wall2_y = (2 * height) // 3
    opening = max(10, width // 10)
    obs: list[Obstacle] = []
    right_start = width - 10 - opening
    for x in range(width):
        if x < 10 or x >= 10 + opening:
            obs.append(Obstacle(pos=(x, wall1_y)))
        if x < right_start or x >= right_start + opening:
            obs.append(Obstacle(pos=(x, wall2_y)))
    return obs


def _build_obstacles_floor_plan(width: int, height: int) -> list[Obstacle]:
    """Two vertical walls (x=w//3 and x=2w//3) with a central corridor gap
    and two door openings (top and bottom) on each wall."""
    cy = height // 2
    corridor_y_min = cy - 4
    corridor_y_max = cy + 4
    x1 = width // 3
    x2 = (2 * width) // 3
    door_half = 3
    top_door_y = corridor_y_min // 2
    bot_door_y = corridor_y_max + (height - corridor_y_max) // 2

    obs: list[Obstacle] = []
    for x in (x1, x2):
        for y in range(height):
            if corridor_y_min <= y <= corridor_y_max:
                continue
            if abs(y - top_door_y) <= door_half:
                continue
            if abs(y - bot_door_y) <= door_half:
                continue
            obs.append(Obstacle(pos=(x, y)))
    return obs


def _build_obstacles_shopping_mall(width: int, height: int) -> list[Obstacle]:
    """Realistic ground-floor shopping mall:
    - 6 exits on outer walls: (20, 0), (80, 0), (20, 99), (80, 99), (0, 50), (99, 50).
    - Outer envelope walls with openings at exits.
    - Wide 8-meter concourses: North, South, West, East, and Central East-West & North-South avenues.
    - Central atrium / plaza at the intersection.
    - 40 modular retail stores with wide (2-3 cell) storefront openings.
    """
    if width != 100 or height != 100:
        raise ValueError(f"shopping_mall layout requires a 100x100 grid, got {width}x{height}")

    obstacles: set[tuple[int, int]] = set()

    # 6 Exit positions and door clearance along exterior
    exit_positions = [(20, 0), (80, 0), (20, 99), (80, 99), (0, 50), (99, 50)]
    exit_door_cells: set[tuple[int, int]] = set()
    for ex, ey in exit_positions:
        exit_door_cells.add((ex, ey))
        if ey == 0 or ey == 99:
            exit_door_cells.add((ex + 1, ey))
            exit_door_cells.add((ex - 1, ey))
        if ex == 0 or ex == 99:
            exit_door_cells.add((ex, ey + 1))
            exit_door_cells.add((ex, ey - 1))

    # Exterior perimeter walls
    for x in range(width):
        if (x, 0) not in exit_door_cells:
            obstacles.add((x, 0))
        if (x, height - 1) not in exit_door_cells:
            obstacles.add((x, height - 1))
    for y in range(height):
        if (0, y) not in exit_door_cells:
            obstacles.add((0, y))
        if (width - 1, y) not in exit_door_cells:
            obstacles.add((width - 1, y))

    def add_room(x1: int, x2: int, y1: int, y2: int, door_cells: list[tuple[int, int]]) -> None:
        door_set = set(door_cells)
        for x in range(x1, x2 + 1):
            for y in range(y1, y2 + 1):
                if x == x1 or x == x2 or y == y1 or y == y2:
                    if (x, y) not in door_set:
                        obstacles.add((x, y))

    # 4 central blocks (each 22x22, divided into 4 stores of 11x11)
    central_blocks = [
        (24, 45, 24, 45),  # NW
        (54, 75, 24, 45),  # NE
        (24, 45, 54, 75),  # SW
        (54, 75, 54, 75),  # SE
    ]
    for bx1, bx2, by1, by2 in central_blocks:
        mid_x = (bx1 + bx2) // 2
        mid_y = (by1 + by2) // 2
        add_room(bx1, mid_x, by1, mid_y, [(bx1 + 4, by1), (bx1 + 5, by1), (bx1 + 6, by1)])
        add_room(mid_x, bx2, by1, mid_y, [(mid_x + 4, by1), (mid_x + 5, by1), (mid_x + 6, by1)])
        add_room(bx1, mid_x, mid_y, by2, [(bx1 + 4, by2), (bx1 + 5, by2), (bx1 + 6, by2)])
        add_room(mid_x, bx2, mid_y, by2, [(mid_x + 4, by2), (mid_x + 5, by2), (mid_x + 6, by2)])

    # Perimeter stores
    add_room(1, 15, 1, 8, [(15, 4), (15, 5)])
    add_room(1, 15, 8, 15, [(15, 11), (15, 12)])
    add_room(1, 15, 84, 91, [(15, 87), (15, 88)])
    add_room(1, 15, 91, 98, [(15, 94), (15, 95)])
    add_room(84, 98, 1, 8, [(84, 4), (84, 5)])
    add_room(84, 98, 8, 15, [(84, 11), (84, 12)])
    add_room(84, 98, 84, 91, [(84, 87), (84, 88)])
    add_room(84, 98, 91, 98, [(84, 94), (84, 95)])

    add_room(1, 15, 24, 34, [(15, 28), (15, 29), (15, 30)])
    add_room(1, 15, 34, 45, [(15, 39), (15, 40), (15, 41)])
    add_room(1, 15, 54, 64, [(15, 58), (15, 59), (15, 60)])
    add_room(1, 15, 64, 75, [(15, 69), (15, 70), (15, 71)])

    add_room(84, 98, 24, 34, [(84, 28), (84, 29), (84, 30)])
    add_room(84, 98, 34, 45, [(84, 39), (84, 40), (84, 41)])
    add_room(84, 98, 54, 64, [(84, 58), (84, 59), (84, 60)])
    add_room(84, 98, 64, 75, [(84, 69), (84, 70), (84, 71)])

    add_room(24, 34, 1, 15, [(28, 15), (29, 15), (30, 15)])
    add_room(34, 45, 1, 15, [(39, 15), (40, 15), (41, 15)])
    add_room(54, 64, 1, 15, [(58, 15), (59, 15), (60, 15)])
    add_room(64, 75, 1, 15, [(69, 15), (70, 15), (71, 15)])

    add_room(24, 34, 84, 98, [(28, 84), (29, 84), (30, 84)])
    add_room(34, 45, 84, 98, [(39, 84), (40, 84), (41, 84)])
    add_room(54, 64, 84, 98, [(58, 84), (59, 84), (60, 84)])
    add_room(64, 75, 84, 98, [(69, 84), (70, 84), (71, 84)])

    return [Obstacle(pos=p) for p in sorted(obstacles)]


def _get_school_room_specs() -> list[dict]:
    """Returns room boundary boxes and door positions for the 100x100 school layout."""
    return [
        {"bounds": (51, 73, 1, 48), "doors": [(51, 24), (62, 48)], "name": "Refectory"},
        {"bounds": (26, 48, 51, 98), "doors": [(48, 74), (37, 51)], "name": "Auditorium"},
        {"bounds": (1, 23, 1, 24), "doors": [(23, 12)], "name": "Classroom_N1_Top"},
        {"bounds": (1, 23, 24, 48), "doors": [(23, 36), (12, 48)], "name": "Classroom_N1_Bot"},
        {"bounds": (26, 48, 1, 24), "doors": [(26, 12)], "name": "Science_Lab"},
        {"bounds": (26, 48, 24, 48), "doors": [(26, 36)], "name": "Library"},
        {"bounds": (76, 98, 1, 24), "doors": [(76, 12)], "name": "Classroom_N4_Top"},
        {"bounds": (76, 98, 24, 48), "doors": [(76, 36), (87, 48)], "name": "Classroom_N4_Bot"},
        {"bounds": (1, 23, 51, 74), "doors": [(23, 62), (12, 51)], "name": "Classroom_S1_Top"},
        {"bounds": (1, 23, 74, 98), "doors": [(23, 86)], "name": "Classroom_S1_Bot"},
        {"bounds": (51, 73, 51, 74), "doors": [(51, 62)], "name": "Classroom_S3_Top"},
        {"bounds": (51, 73, 74, 98), "doors": [(51, 86)], "name": "Classroom_S3_Bot"},
        {"bounds": (76, 98, 51, 74), "doors": [(76, 62), (87, 51)], "name": "Classroom_S4_Top"},
        {"bounds": (76, 98, 74, 98), "doors": [(76, 86)], "name": "Classroom_S4_Bot"},
    ]


def _get_school_room_specs_42x50() -> list[dict]:
    """Returns the 16 classrooms of 7x9m in the reduced 42x50 school layout."""
    x_blocks = [(3, 11), (11, 19), (22, 30), (30, 38)]
    y_blocks = [(3, 13), (13, 23), (26, 36), (36, 46)]
    door_map = {
        (0, 0): [(7, 3)],
        (1, 0): [(15, 3)],
        (2, 0): [(26, 3)],
        (3, 0): [(34, 3)],
        (0, 1): [(3, 18)],
        (1, 1): [(15, 23)],
        (2, 1): [(26, 23)],
        (3, 1): [(38, 18)],
        (0, 2): [(3, 31)],
        (1, 2): [(15, 26)],
        (2, 2): [(26, 26)],
        (3, 2): [(38, 31)],
        (0, 3): [(7, 46)],
        (1, 3): [(15, 46)],
        (2, 3): [(26, 46)],
        (3, 3): [(34, 46)],
    }
    specs = []
    for c_idx, (x1, x2) in enumerate(x_blocks):
        for r_idx, (y1, y2) in enumerate(y_blocks):
            specs.append({
                "bounds": (x1, x2, y1, y2),
                "doors": door_map[(c_idx, r_idx)],
                "name": f"Sala_{r_idx*4 + c_idx + 1:02d}",
            })
    return specs


def get_school_rooms(width: int = 42, height: int = 50) -> list[list[tuple[int, int]]]:
    """Returns the list of interior walkable cells for each room in the school layout."""
    if width == 42 and height == 50:
        room_specs = _get_school_room_specs_42x50()
    elif width == 100 and height == 100:
        room_specs = _get_school_room_specs()
    else:
        raise ValueError(f"school layout requires a 42x50 or 100x100 grid, got {width}x{height}")

    rooms: list[list[tuple[int, int]]] = []
    for spec in room_specs:
        x1, x2, y1, y2 = spec["bounds"]
        interior = [
            (x, y)
            for x in range(x1 + 1, x2)
            for y in range(y1 + 1, y2)
        ]
        rooms.append(interior)
    return rooms


def _build_obstacles_school(width: int, height: int) -> list[Obstacle]:
    """Realistic school layout:
    - If 42x50: Reduced school layout with 16 classrooms of 7x9m, 2m narrow corridors,
      and 2 exits of 2m (West, East).
    - If 100x100: Standard school layout with 14 larger spaces and 2 exits.
    """
    if width == 42 and height == 50:
        obstacles: set[tuple[int, int]] = set()
        exit_door_cells = {
            (0, 24), (0, 25),
            (41, 24), (41, 25),
        }
        for x in range(width):
            if (x, 0) not in exit_door_cells:
                obstacles.add((x, 0))
            if (x, height - 1) not in exit_door_cells:
                obstacles.add((x, height - 1))
        for y in range(height):
            if (0, y) not in exit_door_cells:
                obstacles.add((0, y))
            if (width - 1, y) not in exit_door_cells:
                obstacles.add((width - 1, y))

        room_specs = _get_school_room_specs_42x50()
        for spec in room_specs:
            x1, x2, y1, y2 = spec["bounds"]
            doors = set(spec["doors"])
            for x in range(x1, x2 + 1):
                for y in range(y1, y2 + 1):
                    if x == x1 or x == x2 or y == y1 or y == y2:
                        if (x, y) not in doors:
                            obstacles.add((x, y))
        return [Obstacle(pos=p) for p in sorted(obstacles)]

    elif width == 100 and height == 100:
        obstacles_set: set[tuple[int, int]] = set()
        exit_door_cells = {(0, 49), (0, 50), (99, 49), (99, 50)}

        # Exterior perimeter walls
        for x in range(width):
            obstacles_set.add((x, 0))
            obstacles_set.add((x, height - 1))
        for y in range(height):
            if (0, y) not in exit_door_cells:
                obstacles_set.add((0, y))
            if (width - 1, y) not in exit_door_cells:
                obstacles_set.add((width - 1, y))

        room_specs = _get_school_room_specs()
        for spec in room_specs:
            x1, x2, y1, y2 = spec["bounds"]
            doors = set(spec["doors"])
            for x in range(x1, x2 + 1):
                for y in range(y1, y2 + 1):
                    if x == x1 or x == x2 or y == y1 or y == y2:
                        if (x, y) not in doors:
                            obstacles_set.add((x, y))

        return [Obstacle(pos=p) for p in sorted(obstacles_set)]

    else:
        raise ValueError(f"school layout requires a 42x50 or 100x100 grid, got {width}x{height}")


_OBSTACLE_BUILDERS: dict[str, Callable[[int, int], list[Obstacle]]] = {
    "none": lambda w, h: [],
    "corridor_central": _build_obstacles_corridor_central,
    "double_corridor": _build_obstacles_double_corridor,
    "floor_plan": _build_obstacles_floor_plan,
    "shopping_mall": _build_obstacles_shopping_mall,
    "school": _build_obstacles_school,
}


# ---------------------------------------------------------------------------
# Agent placement
# ---------------------------------------------------------------------------


def _place_agents(
    config: AgentConfig,
    grid_width: int,
    grid_height: int,
    occupied: set[tuple[int, int]],
) -> list[Agent]:
    rng = random.Random(config.seed)
    dist = config.distribution

    if dist == "fixed":
        if config.positions is None:
            raise ValueError("distribution='fixed' requires a 'positions' list.")
        invalid = [p for p in config.positions if p in occupied]
        if invalid:
            raise ValueError(
                f"Fixed agent positions overlap with occupied cells: {invalid}"
            )
        return [Agent(id=i, pos=pos) for i, pos in enumerate(config.positions)]

    elif dist == "uniform":
        pool = [
            (x, y)
            for x in range(grid_width)
            for y in range(grid_height)
            if (x, y) not in occupied
        ]

    elif dist == "school_balanced":
        rooms = get_school_rooms(grid_width, grid_height)
        num_rooms = len(rooms)
        base_per_room = config.count // num_rooms
        remainder = config.count % num_rooms
        selected_positions: list[tuple[int, int]] = []
        current_occupied = set(occupied)
        for i in range(num_rooms):
            quota = base_per_room + (1 if i < remainder else 0)
            room_cells = [p for p in rooms[i] if p not in current_occupied]
            if len(room_cells) < quota:
                raise ValueError(
                    f"Not enough free cells in school room {i} for {quota} agents: "
                    f"only {len(room_cells)} available."
                )
            rng.shuffle(room_cells)
            chosen = room_cells[:quota]
            selected_positions.extend(chosen)
            current_occupied.update(chosen)
        return [Agent(id=i, pos=pos) for i, pos in enumerate(selected_positions)]

    elif dist == "cluster_corner":
        cx_max = grid_width * 3 // 10
        cy_max = grid_height * 3 // 10
        pool = [
            (x, y)
            for x in range(cx_max)
            for y in range(cy_max)
            if (x, y) not in occupied
        ]

    elif dist == "cluster_hazard":
        cx_min = grid_width * 35 // 100
        cx_max = grid_width * 65 // 100
        cy_min = grid_height * 35 // 100
        cy_max = grid_height * 65 // 100
        pool = [
            (x, y)
            for x in range(cx_min, cx_max)
            for y in range(cy_min, cy_max)
            if (x, y) not in occupied
        ]

    elif dist == "ring":
        cx = grid_width // 2
        cy = grid_height // 2
        r_min = min(grid_width, grid_height) * 30 // 100
        r_max = min(grid_width, grid_height) * 45 // 100
        pool = [
            (x, y)
            for x in range(grid_width)
            for y in range(grid_height)
            if r_min <= max(abs(x - cx), abs(y - cy)) <= r_max
            and (x, y) not in occupied
        ]

    else:
        raise ValueError(f"Unknown agent distribution: {dist!r}")

    rng.shuffle(pool)
    candidates = pool[: config.count]

    if len(candidates) < config.count:
        raise ValueError(
            f"Not enough free cells for {config.count} agents "
            f"with distribution {dist!r}: only {len(candidates)} available."
        )

    return [Agent(id=i, pos=pos) for i, pos in enumerate(candidates)]


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def build_simulation(
    config: ScenarioConfig,
) -> tuple[GridManager, list[Agent], list[Exit], list[Hazard], list[Obstacle]]:
    """Instantiates all simulation objects from a ScenarioConfig."""
    grid = GridManager(config.grid_width, config.grid_height)

    builder = _OBSTACLE_BUILDERS.get(config.obstacle_layout)
    if builder is None:
        raise ValueError(f"Unknown obstacle_layout: {config.obstacle_layout!r}")
    obstacles = builder(config.grid_width, config.grid_height)
    obstacles += [Obstacle(pos=tuple(p)) for p in config.obstacle_positions]  # type: ignore[arg-type]

    exits = [Exit(pos=tuple(e.pos), width=e.width) for e in config.exits]
    hazards = [
        Hazard(pos=tuple(h.pos), risk_radius=h.risk_radius, intensity=h.intensity)
        for h in config.hazards
    ]

    obstacle_positions = {o.pos for o in obstacles}

    for e in exits:
        if e.pos in obstacle_positions:
            raise ValueError(f"Exit at {e.pos} overlaps with an obstacle.")
    for h in hazards:
        if h.pos in obstacle_positions:
            raise ValueError(f"Hazard at {h.pos} overlaps with an obstacle.")

    occupied = obstacle_positions | {e.pos for e in exits} | {h.pos for h in hazards}
    agents = _place_agents(config.agents, config.grid_width, config.grid_height, occupied)

    return grid, agents, exits, hazards, obstacles
