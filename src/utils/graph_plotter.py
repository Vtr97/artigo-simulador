from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if TYPE_CHECKING:
    from config.schema import ScenarioConfig
    from entities import Agent, Exit, Hazard, Obstacle

_DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / "results" / "plots" / "initial"
_DEFAULT_PATHS_OUTPUT_DIR = Path(__file__).parent.parent / "results" / "plots" / "paths"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

_COLOR_AGENT = "#4A90D9"
_COLOR_EXIT = "#27AE60"
_COLOR_HAZARD = "#E74C3C"
_COLOR_OBSTACLE = "#555555"
_RISK_ALPHA     = 0.40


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
# Matplotlib helpers — shared
# ---------------------------------------------------------------------------


def _cy(grid_y: int, H: int) -> float:
    """Convert grid y-coordinate to matplotlib y (inverts so row 0 is at the top)."""
    return float(H - 1 - grid_y)


def _draw_base_grid(
    ax: plt.Axes,
    config: ScenarioConfig,
    exits: list[Exit],
    hazards: list[Hazard],
    obstacles: list[Obstacle],
) -> None:
    """Draw hazard zones, obstacles, exits (diamonds), hazard centres (double-circle),
    and grid lines onto *ax*.  Configures axis limits, aspect, and hides ticks."""
    W, H = config.grid_width, config.grid_height
    obstacle_positions = {o.pos for o in obstacles}

    # ── 1. Hazard zones ───────────────────────────────────────────────────
    zone = _hazard_zone(hazards, W, H, obstacle_positions)
    for (x, y), hex_color in zone.items():
        ax.add_patch(
            mpatches.Rectangle((x, _cy(y, H)), 1, 1, color=hex_color, alpha=_RISK_ALPHA, zorder=1)
        )

    # ── 2. Obstacles ──────────────────────────────────────────────────
    for obs in obstacles:
        x, y = obs.pos
        ax.add_patch(mpatches.Rectangle((x, _cy(y, H)), 1, 1, color=_COLOR_OBSTACLE, zorder=2))

    # ── 3. Exits (diamond polygon) ──────────────────────────────────
    for exit_ in exits:
        x, y = exit_.pos
        ecx, ecy = x + 0.5, _cy(y, H) + 0.5
        half = 0.42
        ax.add_patch(mpatches.Polygon(
            [(ecx, ecy + half), (ecx + half, ecy), (ecx, ecy - half), (ecx - half, ecy)],
            closed=True, facecolor=_COLOR_EXIT, linewidth=0, zorder=3,
        ))

    # ── 4. Hazard centres (double-circle) ────────────────────────────
    for hazard in hazards:
        x, y = hazard.pos
        hcx, hcy = x + 0.5, _cy(y, H) + 0.5
        ax.add_patch(mpatches.Circle((hcx, hcy), 0.42, color=_COLOR_HAZARD, linewidth=0, zorder=4))
        ax.add_patch(mpatches.Circle((hcx, hcy), 0.32, color="#FAFAFA",     linewidth=0, zorder=5))
        ax.add_patch(mpatches.Circle((hcx, hcy), 0.23, color=_COLOR_HAZARD, linewidth=0, zorder=6))

    # ── 5. Grid lines ─────────────────────────────────────────────────
    for xi in range(W + 1):
        ax.axvline(xi, color="#D0D0D0", linewidth=0.25, zorder=0)
    for yi in range(H + 1):
        ax.axhline(yi, color="#D0D0D0", linewidth=0.25, zorder=0)

    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")


def _make_initial_figure(
    config: ScenarioConfig,
    agents: list[Agent],
    exits: list[Exit],
    hazards: list[Hazard],
    obstacles: list[Obstacle],
) -> plt.Figure:
    """Build a matplotlib Figure showing the scenario's initial state."""
    W, H = config.grid_width, config.grid_height
    scale_in = 10.0 / max(W, H)

    fig, ax = plt.subplots(figsize=(W * scale_in + 2.5, H * scale_in + 0.8))
    ax.set_facecolor("#FAFAFA")

    _draw_base_grid(ax, config, exits, hazards, obstacles)

    # ── Agents (filled circles) ──────────────────────────────────────
    for agent in agents:
        x, y = agent.current_pos
        ax.add_patch(
            mpatches.Circle(
                (x + 0.5, _cy(y, H) + 0.5), 0.35, color=_COLOR_AGENT, linewidth=0, zorder=3,
            )
        )

    # ── Title ─────────────────────────────────────────────────────────
    title = config.scenario_id
    if config.description:
        title += f"\n{config.description}"
    ax.set_title(title, fontsize=11, pad=6)

    # ── Legend ─────────────────────────────────────────────────────
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=_COLOR_AGENT,
               markersize=8, label="Agent"),
        mpatches.Patch(color=_COLOR_EXIT, label="Exit"),
        mpatches.Patch(color=_COLOR_HAZARD, label="Hazard"),
        mpatches.Patch(color=_COLOR_OBSTACLE, label="Obstacle"),
        mpatches.Patch(facecolor="#FF8000", alpha=_RISK_ALPHA, label="Risk Zone"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
        fontsize=8,
        framealpha=0.9,
    )

    fig.tight_layout()
    return fig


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

    fig = _make_initial_figure(config, agents, exits, hazards, obstacles)

    out_dir = Path(output_dir) if output_dir else _DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{config.scenario_id}.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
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


# ---------------------------------------------------------------------------
# Path-visualisation figure
# ---------------------------------------------------------------------------


def _agent_color(index: int) -> tuple:
    """Returns a distinct RGBA colour for agent *index*, cycling the tab20 palette."""
    palette = matplotlib.colormaps["tab20"].colors  # 20 RGBA tuples (values 0–1)
    return palette[index % len(palette)]


def _make_path_figure(
    config: ScenarioConfig,
    agents: list[Agent],
    exits: list[Exit],
    hazards: list[Hazard],
    obstacles: list[Obstacle],
    algorithm_name: str,
) -> plt.Figure:
    """Build a matplotlib Figure showing each agent's evacuation path."""
    W, H = config.grid_width, config.grid_height
    scale_in = 10.0 / max(W, H)

    fig, ax = plt.subplots(figsize=(W * scale_in + 2.5, H * scale_in + 0.8))
    ax.set_facecolor("#FAFAFA")

    _draw_base_grid(ax, config, exits, hazards, obstacles)

    # ── Agent paths ──────────────────────────────────────────────────
    for i, agent in enumerate(agents):
        color = _agent_color(i)
        path = agent.path_history
        if not path:
            continue

        xs = [p[0] + 0.5 for p in path]
        ys = [_cy(p[1], H) + 0.5 for p in path]

        ax.plot(xs, ys, color=color, linewidth=1.4, alpha=0.85, zorder=3,
                solid_capstyle="round")
        ax.plot(xs[0], ys[0], "o", color=color, markersize=5,
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        end_marker, end_ms = ("*", 9) if agent.is_evacuated else ("X", 7)
        ax.plot(xs[-1], ys[-1], end_marker, color=color, markersize=end_ms,
                markeredgecolor="white", markeredgewidth=0.5, zorder=6)

    # ── Title ──────────────────────────────────────────────────────
    title = f"{config.scenario_id}  —  {algorithm_name}"
    if config.description:
        title += f"\n{config.description}"
    ax.set_title(title, fontsize=11, pad=6)

    # ── Legend ──────────────────────────────────────────────────────
    legend_elements = [
        mpatches.Patch(color=_COLOR_EXIT, label="Exit"),
        mpatches.Patch(color=_COLOR_HAZARD, label="Hazard"),
        mpatches.Patch(color=_COLOR_OBSTACLE, label="Obstacle"),
        mpatches.Patch(facecolor="#FF8000", alpha=_RISK_ALPHA, label="Risk Zone"),
        Line2D([0], [0], color="gray", linewidth=1.4, label="Agent Path"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=5, label="Start"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gray",
               markersize=9, label="Evacuated"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="gray",
               markersize=7, label="Not Evacuated"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
        fontsize=8,
        framealpha=0.9,
    )

    fig.tight_layout()
    return fig


def generate_path_image(
    config: ScenarioConfig,
    agents: list[Agent],
    exits: list[Exit],
    hazards: list[Hazard],
    obstacles: list[Obstacle],
    algorithm_name: str,
    output_dir: str | Path | None = None,
    suffix: str = "",
) -> Path:
    """Generates a PNG showing each agent's evacuation path and returns its path."""
    fig = _make_path_figure(config, agents, exits, hazards, obstacles, algorithm_name)

    out_dir = Path(output_dir) if output_dir else _DEFAULT_PATHS_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{config.scenario_id}_{algorithm_name}{suffix}.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path
