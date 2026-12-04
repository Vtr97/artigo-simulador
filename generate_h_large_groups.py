#!/usr/bin/env python3
"""Gera 32 YAMLs para o benchmark h_large_groups.

Para cada um dos 8 layouts h_large (50x50), cria uma versão 100x100 com:
  - Posições escaladas 2x
  - Exits: width=1, posições escaladas
  - Hazards: expansão density-aware
      denso  (vizinho Chebyshev <= 2): -> 2 células: (2x,2y),(2x+1,2y)
      esparso (isolado)               -> cluster 2x2: (2x,2y),(2x+1,2y),(2x,2y+1),(2x+1,2y+1)
    Deduplicação de posições finais.
  - 4 variantes de contagem de agentes: 200, 400, 800, 1600
"""
from __future__ import annotations

from pathlib import Path
import yaml

SCENARIOS_DIR = Path("src/config/scenarios")
SCALE        = 2
MAX_POS      = 99      # grid 100x100, 0-indexed
NAGENTS      = [200, 400, 800, 1600]
SEED         = 42
MAX_TICKS    = 10000
DENSITY_D    = 2       # Chebyshev threshold para "denso"

H_LARGE_LAYOUTS = [
    "h_large_even_v1",
    "h_large_even_v2",
    "h_large_even_v3",
    "h_large_even_v4",
    "h_large_ne_v1",
    "h_large_ne_v2",
    "h_large_ne_v3",
    "h_large_ne_v4",
]


def clamp(v: int) -> int:
    return min(v, MAX_POS)


def is_dense(pos: tuple[int, int], all_pos: list[tuple[int, int]]) -> bool:
    x, y = pos
    for ox, oy in all_pos:
        if (ox, oy) == (x, y):
            continue
        if max(abs(ox - x), abs(oy - y)) <= DENSITY_D:
            return True
    return False


def expand(scaled: tuple[int, int], dense: bool) -> list[tuple[int, int]]:
    x, y = scaled
    if dense:
        return [(x, y), (clamp(x + 1), y)]
    return [
        (x, y),
        (clamp(x + 1), y),
        (x, clamp(y + 1)),
        (clamp(x + 1), clamp(y + 1)),
    ]


def build_hazards(orig: list[dict]) -> list[dict]:
    positions = [(int(h["pos"][0]), int(h["pos"][1])) for h in orig]
    seen: set[tuple[int, int]] = set()
    result: list[dict] = []
    for h, orig_pos in zip(orig, positions):
        dense = is_dense(orig_pos, positions)
        sx = clamp(orig_pos[0] * SCALE)
        sy = clamp(orig_pos[1] * SCALE)
        for cell in expand((sx, sy), dense):
            if cell not in seen:
                seen.add(cell)
                result.append({
                    "pos": list(cell),
                    "intensity": float(h.get("intensity", 10.0)),
                    "risk_radius": int(h.get("risk_radius", 2)),
                })
    return result


def build_exits(orig: list[dict]) -> list[dict]:
    return [
        {
            "pos": [clamp(int(e["pos"][0]) * SCALE), clamp(int(e["pos"][1]) * SCALE)],
            "width": 1,
        }
        for e in orig
    ]


def main() -> None:
    created: list[str] = []

    for layout in H_LARGE_LAYOUTS:
        src = SCENARIOS_DIR / f"{layout}.yaml"
        with src.open() as fh:
            orig = yaml.safe_load(fh)

        exits_scaled   = build_exits(orig.get("exits", []))
        hazards_scaled = build_hazards(orig.get("hazards", []))

        n_orig   = len(orig.get("hazards", []))
        n_scaled = len(hazards_scaled)
        print(f"{layout}: {n_orig} hazards -> {n_scaled} ({n_scaled / n_orig:.1f}x avg)")

        for n in NAGENTS:
            sid = f"{layout}_n{n}"
            data: dict = {
                "scenario_id": sid,
                "group": layout,
                "description": (
                    f"100x100, {n} agentes uniformes. "
                    f"Layout: {layout} escala 2x, "
                    f"hazards density-aware ({n_scaled}/{n_orig}), width=1."
                ),
                "grid": {"width": 100, "height": 100},
                "agents": {"distribution": "uniform", "count": n, "seed": SEED},
                "exits": exits_scaled,
                "hazards": hazards_scaled,
                "max_ticks": MAX_TICKS,
            }

            out = SCENARIOS_DIR / f"{sid}.yaml"
            with out.open("w") as fh:
                yaml.dump(
                    data, fh,
                    default_flow_style=None,
                    allow_unicode=True,
                    sort_keys=False,
                )
            created.append(sid)

    print(f"\nTotal: {len(created)} YAMLs criados.")


if __name__ == "__main__":
    main()
