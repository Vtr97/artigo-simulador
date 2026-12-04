#!/usr/bin/env python3
"""Gera os arquivos YAML para os cenários de Shopping e Escola.

Cenários gerados:
  - Shopping: 100 a 2000 agentes (passo 100) -> 20 variações + shopping.yaml (base)
  - Escola: 100 a 300 agentes (passo 20) -> 11 variações + school.yaml (base)
"""
from __future__ import annotations

from pathlib import Path
import yaml

SCENARIOS_DIR = Path("src/config/scenarios")
SEED = 42
MAX_TICKS = 10000

SHOPPING_COUNTS = list(range(100, 2001, 100))
SCHOOL_COUNTS = list(range(100, 301, 20))

SHOPPING_EXITS = [
    # Saídas Norte (y=0) - 3 células cada
    {"pos": [19, 0], "width": 3},
    {"pos": [20, 0], "width": 3},
    {"pos": [21, 0], "width": 3},
    {"pos": [79, 0], "width": 3},
    {"pos": [80, 0], "width": 3},
    {"pos": [81, 0], "width": 3},
    # Saídas Sul (y=99) - 3 células cada
    {"pos": [19, 99], "width": 3},
    {"pos": [20, 99], "width": 3},
    {"pos": [21, 99], "width": 3},
    {"pos": [79, 99], "width": 3},
    {"pos": [80, 99], "width": 3},
    {"pos": [81, 99], "width": 3},
    # Saída Oeste (x=0) - 3 células
    {"pos": [0, 49], "width": 3},
    {"pos": [0, 50], "width": 3},
    {"pos": [0, 51], "width": 3},
    # Saída Leste (x=99) - 3 células
    {"pos": [99, 49], "width": 3},
    {"pos": [99, 50], "width": 3},
    {"pos": [99, 51], "width": 3},
]

# Área de perigo (6x6 células = 36 células) no interior da loja central (Bloco NW, Loja SE)
SHOPPING_HAZARDS = [
    {"pos": [x, y], "intensity": 0.0, "risk_radius": 0}
    for x in range(37, 43)
    for y in range(36, 42)
]

SCHOOL_EXITS = [
    {"pos": [0, 24], "width": 2},
    {"pos": [0, 25], "width": 2},
    {"pos": [41, 24], "width": 2},
    {"pos": [41, 25], "width": 2},
]

SCHOOL_HAZARDS = [
    {"pos": [x, y], "intensity": 0.0, "risk_radius": 0}
    for x in range(4, 8)
    for y in range(27, 31)
]


def generate_shopping_scenarios() -> list[str]:
    created = []
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    for n in SHOPPING_COUNTS:
        sid = f"shopping_n{n}"
        data = {
            "scenario_id": sid,
            "group": "shopping",
            "description": (
                f"Shopping Center (Térreo) — Grid 100x100, corredores largos (8m), "
                f"6 saídas (3 células cada), 40 lojas modulares, {n} agentes uniformes. "
                f"Com área de perigo em loja central."
            ),
            "grid": {"width": 100, "height": 100},
            "obstacle_layout": "shopping_mall",
            "agents": {
                "count": n,
                "distribution": "uniform",
                "seed": SEED,
            },
            "exits": SHOPPING_EXITS,
            "hazards": SHOPPING_HAZARDS,
            "max_ticks": MAX_TICKS,
        }
        out = SCENARIOS_DIR / f"{sid}.yaml"
        with out.open("w") as fh:
            yaml.dump(data, fh, default_flow_style=None, allow_unicode=True, sort_keys=False)
        created.append(sid)

    # Base scenario
    base_data = {
        "scenario_id": "shopping",
        "group": "shopping",
        "description": (
            "Shopping Center (Térreo) — Grid 100x100, corredores largos (8m), "
            "6 saídas (3 células cada), 40 lojas modulares, 500 agentes uniformes. "
            "Com área de perigo em loja central."
        ),
        "grid": {"width": 100, "height": 100},
        "obstacle_layout": "shopping_mall",
        "agents": {
            "count": 500,
            "distribution": "uniform",
            "seed": SEED,
        },
        "exits": SHOPPING_EXITS,
        "hazards": SHOPPING_HAZARDS,
        "max_ticks": MAX_TICKS,
    }
    with (SCENARIOS_DIR / "shopping.yaml").open("w") as fh:
        yaml.dump(base_data, fh, default_flow_style=None, allow_unicode=True, sort_keys=False)
    created.append("shopping")

    return created


def generate_school_scenarios() -> list[str]:
    created = []
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    for n in SCHOOL_COUNTS:
        sid = f"school_n{n}"
        data = {
            "scenario_id": sid,
            "group": "school",
            "description": (
                f"Escola Reduzida — Grid 42x50, corredores estreitos (2m), 2 saídas de 2m (Leste/Oeste), "
                f"16 salas de 7x9m (63m²), {n} agentes balanceados entre as salas. Com incêndio na Sala 09."
            ),
            "grid": {"width": 42, "height": 50},
            "obstacle_layout": "school",
            "agents": {
                "count": n,
                "distribution": "school_balanced",
                "seed": SEED,
            },
            "exits": SCHOOL_EXITS,
            "hazards": SCHOOL_HAZARDS,
            "max_ticks": MAX_TICKS,
        }
        out = SCENARIOS_DIR / f"{sid}.yaml"
        with out.open("w") as fh:
            yaml.dump(data, fh, default_flow_style=None, allow_unicode=True, sort_keys=False)
        created.append(sid)

    # Base scenario
    base_data = {
        "scenario_id": "school",
        "group": "school",
        "description": (
            "Escola Reduzida — Grid 42x50, corredores estreitos (2m), 2 saídas de 2m (Leste/Oeste), "
            "16 salas de 7x9m (63m²), 160 agentes balanceados entre as salas. Com incêndio na Sala 09."
        ),
        "grid": {"width": 42, "height": 50},
        "obstacle_layout": "school",
        "agents": {
            "count": 160,
            "distribution": "school_balanced",
            "seed": SEED,
        },
        "exits": SCHOOL_EXITS,
        "hazards": SCHOOL_HAZARDS,
        "max_ticks": MAX_TICKS,
    }
    with (SCENARIOS_DIR / "school.yaml").open("w") as fh:
        yaml.dump(base_data, fh, default_flow_style=None, allow_unicode=True, sort_keys=False)
    created.append("school")

    return created


def main() -> None:
    shopping_list = generate_shopping_scenarios()
    school_list = generate_school_scenarios()
    print(f"Sucesso: {len(shopping_list)} cenários de shopping gerados.")
    print(f"Sucesso: {len(school_list)} cenários de escola gerados.")


if __name__ == "__main__":
    main()
