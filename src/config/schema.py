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
    intensity: float = 10.0
    risk_radius: int = 15


@dataclass
class ExitConfig:
    pos: tuple[int, int]
    width: int = 1


@dataclass
class AgentConfig:
    count: int
    distribution: str = "uniform"
    seed: int = 42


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
    max_ticks: int = 10_000


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Parses a YAML scenario file into a ScenarioConfig."""
    with open(path) as fh:
        data = yaml.safe_load(fh)

    agents_raw = data.get("agents", {})
    agents = AgentConfig(
        count=int(agents_raw["count"]),
        distribution=str(agents_raw.get("distribution", "uniform")),
        seed=int(agents_raw.get("seed", 42)),
    )

    exits = [
        ExitConfig(pos=tuple(e["pos"]), width=int(e.get("width", 1)))
        for e in data.get("exits", [])
    ]

    hazards = [
        HazardConfig(
            pos=tuple(h["pos"]),
            intensity=float(h.get("intensity", 10.0)),
            risk_radius=int(h.get("risk_radius", 15)),
        )
        for h in data.get("hazards", [])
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


_OBSTACLE_BUILDERS: dict[str, Callable[[int, int], list[Obstacle]]] = {
    "none": lambda w, h: [],
    "corridor_central": _build_obstacles_corridor_central,
    "double_corridor": _build_obstacles_double_corridor,
    "floor_plan": _build_obstacles_floor_plan,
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

    if dist == "uniform":
        pool = [
            (x, y)
            for x in range(grid_width)
            for y in range(grid_height)
            if (x, y) not in occupied
        ]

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
