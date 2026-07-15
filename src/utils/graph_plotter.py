from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pygraphviz as pgv

if TYPE_CHECKING:
    from config.schema import ScenarioConfig
    from entities import Agent, Exit, Hazard, Obstacle

_DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / "results" / "plots" / "initial"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

_COLOR_AGENT = "#4A90D9"
_COLOR_EXIT = "#27AE60"
_COLOR_HAZARD = "#E74C3C"
_COLOR_OBSTACLE = "#555555"


def _color_for_distance(d: int, risk_radius: int) -> str:
    """Gradient: red (#FF0000) at d=0 → yellow-orange (#FFCC00) at d=risk_radius."""
    if risk_radius == 0:
        return "#FF0000"
    ratio = d / risk_radius
    g = round(204 * ratio)
    return f"#FF{g:02X}00"


# ---------------------------------------------------------------------------
# Hazard zone computation (Chebyshev distance, consistent with 8-connectivity)
# ---------------------------------------------------------------------------


def _hazard_zone(
    hazards: list[Hazard],
    width: int,
    height: int,
    obstacle_positions: set[tuple[int, int]],
) -> dict[tuple[int, int], str]:
    """Returns a mapping pos → hex_color for all cells inside any hazard's risk_radius."""
    # best_d tracks the minimum Chebyshev distance to any hazard for overlap resolution
    best_d: dict[tuple[int, int], int] = {}

    for hazard in hazards:
        hx, hy = hazard.pos
        r = hazard.risk_radius
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                d = max(abs(dx), abs(dy))
                if d > r:
                    continue
                nx, ny = hx + dx, hy + dy
                if nx < 0 or nx >= width or ny < 0 or ny >= height:
                    continue
                if (nx, ny) in obstacle_positions:
                    continue
                prev = best_d.get((nx, ny))
                if prev is None or d < prev:
                    best_d[(nx, ny)] = d

    return {pos: _color_for_distance(d, hazards[0].risk_radius if hazards else 1)
            for pos, d in best_d.items()}


# ---------------------------------------------------------------------------
# Legend helper
# ---------------------------------------------------------------------------


def _add_legend(
    A: pgv.AGraph,
    width: int,
    height: int,
    scale: float,
    node_size: float,
) -> None:
    """Adds a small legend column to the right of the grid."""
    legend_items = [
        ("leg_agent",    _COLOR_AGENT,    "circle",       "0",   "Agent"),
        ("leg_exit",     _COLOR_EXIT,     "diamond",      "0.5", "Exit"),
        ("leg_hazard",   _COLOR_HAZARD,   "doublecircle", "0.5", "Hazard"),
        ("leg_obstacle", _COLOR_OBSTACLE, "square",       "0",   "Obstacle"),
        ("leg_zone",     "#FF8000",       "square",       "0",   "Risk Zone"),
    ]

    n = len(legend_items)
    legend_x = (width - 1) * scale + 1.2          # right margin
    label_x  = legend_x + node_size * 0.5 + 0.12  # label offset

    y_start = (height - 1) * scale
    y_step  = y_start / max(n - 1, 1)

    for i, (name, color, shape, penwidth, label) in enumerate(legend_items):
        y_pos = y_start - i * y_step
        pos_str = f"{legend_x:.4f},{y_pos:.4f}!"

        A.add_node(
            name,
            pos=pos_str,
            fillcolor=color,
            shape=shape,
            style="filled",
            fixedsize="true",
            width=str(round(node_size, 4)),
            height=str(round(node_size, 4)),
            label="",
            penwidth=penwidth,
        )

        lbl_name = f"{name}_lbl"
        A.add_node(
            lbl_name,
            pos=f"{label_x:.4f},{y_pos:.4f}!",
            shape="plaintext",
            label=label,
            fontsize="9",
            fontname="Helvetica",
            style="",
            fixedsize="false",
            width="0.001",
            height="0.001",
        )


# ---------------------------------------------------------------------------
# Core AGraph builder
# ---------------------------------------------------------------------------


def _build_agraph(
    config: ScenarioConfig,
    agents: list[Agent],
    exits: list[Exit],
    hazards: list[Hazard],
    obstacles: list[Obstacle],
) -> pgv.AGraph:
    W, H = config.grid_width, config.grid_height

    # Scale so the longest axis is ~10 inches
    scale     = 10.0 / max(W, H)
    node_size = round(scale * 0.85, 4)

    A = pgv.AGraph(strict=True, directed=False)
    A.graph_attr.update({
        "layout":   "neato",
        "bgcolor":  "white",
        "label":    f"{config.scenario_id}  —  {config.description}",
        "labelloc": "t",
        "fontsize": "14",
        "fontname": "Helvetica",
    })
    A.node_attr.update({
        "shape":     "square",
        "style":     "filled",
        "fixedsize": "true",
        "width":     str(node_size),
        "height":    str(node_size),
        "label":     "",
        "penwidth":  "0",
    })
    A.edge_attr.update({"style": "invis"})

    def _pos(x: int, y: int) -> str:
        return f"{x * scale:.4f},{(H - 1 - y) * scale:.4f}!"

    def _add(x: int, y: int, **attrs: object) -> None:
        A.add_node(f"{x}_{y}", pos=_pos(x, y), **attrs)

    # Invisible corner nodes to pin the full grid bounding box
    for cx, cy in [(0, 0), (0, H - 1), (W - 1, 0), (W - 1, H - 1)]:
        _add(cx, cy, style="invis", shape="point", width="0.001", height="0.001")

    obstacle_positions = {o.pos for o in obstacles}

    # 1 — Hazard zone (lowest priority)
    zone = _hazard_zone(hazards, W, H, obstacle_positions)
    for (x, y), color in zone.items():
        _add(x, y, fillcolor=color, shape="square", penwidth="0")

    # 2 — Agents
    for agent in agents:
        x, y = agent.current_pos
        _add(x, y, fillcolor=_COLOR_AGENT, shape="circle", penwidth="0")

    # 3 — Obstacles
    for obs in obstacles:
        x, y = obs.pos
        _add(x, y, fillcolor=_COLOR_OBSTACLE, shape="square", penwidth="0")

    # 4 — Hazard centres
    for hazard in hazards:
        x, y = hazard.pos
        _add(x, y, fillcolor=_COLOR_HAZARD, shape="doublecircle", penwidth="0.5")

    # 5 — Exits (highest priority)
    for exit_ in exits:
        x, y = exit_.pos
        _add(x, y, fillcolor=_COLOR_EXIT, shape="diamond", penwidth="0.5")

    _add_legend(A, W, H, scale, node_size)

    return A


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_initial_image(
    scenario_path: str | Path,
    output_dir: str | Path | None = None,
) -> Path:
    """Generates a PNG of the scenario's initial state and returns its path."""
    from config.schema import load_scenario, build_simulation

    config = load_scenario(scenario_path)
    _, agents, exits, hazards, obstacles = build_simulation(config)

    agraph = _build_agraph(config, agents, exits, hazards, obstacles)

    out_dir = Path(output_dir) if output_dir else _DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{config.scenario_id}.png"
    agraph.draw(str(out_path), prog="neato", args="-n -Gdpi=150")
    print(f"  Saved: {out_path}")
    return out_path


def generate_all(
    scenarios_dir: str | Path,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Generates initial-state images for all YAML scenarios in *scenarios_dir*."""
    scenarios_dir = Path(scenarios_dir)
    yaml_files = sorted(scenarios_dir.glob("*.yaml"))

    if not yaml_files:
        raise FileNotFoundError(f"No YAML files found in: {scenarios_dir}")

    paths: list[Path] = []
    for yaml_file in yaml_files:
        try:
            paths.append(generate_initial_image(yaml_file, output_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] {yaml_file.name}: {exc}")

    return paths
