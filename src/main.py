from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src/ is on sys.path regardless of the working directory.
sys.path.insert(0, str(Path(__file__).parent))

from algorithms import BellmanFordAlgorithm, BEMEAlgorithm, DijkstraAlgorithm, ECSSNAlgorithm
from config.schema import load_scenario, build_simulation
from core.simulation_engine import SimulationEngine
from utils.exporter import export_results

_ALGORITHMS = {
    "bellman_ford": BellmanFordAlgorithm,
    "beme": BEMEAlgorithm,
    "dijkstra": DijkstraAlgorithm,
    "ecssn": ECSSNAlgorithm,
}


def _run_one(
    scenario_path: str,
    algorithm_name: str,
    seed: int | None,
    no_export: bool,
    plot_paths: bool = False,
    plot_output_dir: str | None = None,
) -> int:
    config = load_scenario(scenario_path)
    if seed is not None:
        config.agents.seed = seed

    grid, agents, exits, hazards, obstacles = build_simulation(config)
    engine = SimulationEngine(
        grid, _ALGORITHMS[algorithm_name](), agents, exits, hazards, obstacles, seed=config.agents.seed
    )
    results = engine.run(max_ticks=config.max_ticks)

    exec_t = results.get("execution_time") or {}
    avg_risk = results.get("average_path_risk")

    print(f"\nScenario : {config.scenario_id}  |  Algorithm : {algorithm_name}")
    print(f"  TET              : {results['tet']} ticks")
    print(f"  MCE              : {results['mce']}")
    print(f"  APS              : {results['aps']:.4f}")
    if avg_risk is not None:
        print(f"  Avg Path Risk    : {avg_risk:.4f}")
    print(f"  Exec Time Total  : {exec_t.get('total', 0):.4f} s")
    print(f"  Finalized        : {results['finalized']}")

    if not no_export:
        csv_path = export_results(
            results,
            scenario_id=config.scenario_id,
            group=config.group,
            algorithm=algorithm_name,
            seed=config.agents.seed,
        )
        print(f"  Results saved to : {csv_path}")

    if plot_paths:
        from utils.graph_plotter import generate_path_image
        img_path = generate_path_image(
            config, agents, exits, hazards, obstacles, algorithm_name, plot_output_dir
        )
        print(f"  Path plot saved  : {img_path}")

    return 0 if results["finalized"] else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evacuation-sim",
        description="Benchmark comparativo de algoritmos de evacuação.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- run --
    run_p = sub.add_parser("run", help="Executa um único cenário.")
    run_p.add_argument("scenario", help="Caminho para o arquivo YAML do cenário.")
    run_p.add_argument(
        "--algorithm", "-a",
        choices=list(_ALGORITHMS),
        required=True,
        help="Algoritmo de evacuação.",
    )
    run_p.add_argument("--seed", type=int, default=None, help="Override do seed dos agentes.")
    run_p.add_argument("--no-export", action="store_true", help="Não exporta CSV.")
    run_p.add_argument(
        "--plot-paths", action="store_true",
        help="Gera imagem das trajetórias dos agentes após a simulação.",
    )
    run_p.add_argument(
        "--plot-output-dir", default=None, metavar="DIR",
        help="Diretório de saída para o plot de trajetórias (padrão: src/results/plots/paths/).",
    )

    # -- run-all --
    all_p = sub.add_parser("run-all", help="Executa todos os YAMLs de um diretório para todos os algoritmos.")
    all_p.add_argument(
        "scenarios_dir",
        nargs="?",
        default=str(Path(__file__).parent / "config" / "scenarios"),
        help="Diretório com os arquivos YAML de cenários.",
    )
    all_p.add_argument(
        "--algorithm", "-a",
        choices=list(_ALGORITHMS),
        default=None,
        help="Executa apenas este algoritmo (padrão: todos os três).",
    )
    all_p.add_argument("--no-export", action="store_true", help="Não exporta CSV.")

    # -- plot --
    plot_p = sub.add_parser("plot", help="Gera gráficos comparativos a partir do benchmark.csv.")
    plot_p.add_argument(
        "--csv",
        default=None,
        help="Caminho para o CSV (padrão: src/results/benchmark.csv).",
    )

    # -- plot-initial --
    pi_p = sub.add_parser(
        "plot-initial",
        help="Gera imagens da situação inicial de cenário(s).",
    )
    pi_p.add_argument(
        "target",
        help="Arquivo YAML de cenário ou diretório com vários YAMLs.",
    )
    pi_p.add_argument(
        "--output-dir",
        default=None,
        help="Diretório de saída (padrão: src/results/plots/initial/).",
    )
    pi_p.add_argument(
        "--no-agents",
        action="store_true",
        default=False,
        help="Omite os agentes da imagem, exibindo apenas exits, hazards e obstáculos.",
    )

    # -- plot-paths --
    pp_p = sub.add_parser(
        "plot-paths",
        help="Executa um cenário e gera imagem das trajetórias de evacuação dos agentes.",
    )
    pp_p.add_argument("scenario", help="Caminho para o arquivo YAML do cenário.")
    pp_p.add_argument(
        "--algorithm", "-a",
        choices=list(_ALGORITHMS),
        required=True,
        help="Algoritmo de evacuação.",
    )
    pp_p.add_argument("--seed", type=int, default=None, help="Override do seed dos agentes.")
    pp_p.add_argument(
        "--output-dir",
        default=None,
        help="Diretório de saída (padrão: src/results/plots/paths/).",
    )

    return parser


def main() -> None:
    args = _build_parser().parse_args()

    if args.command == "run":
        sys.exit(_run_one(
            args.scenario, args.algorithm, args.seed, args.no_export,
            plot_paths=args.plot_paths, plot_output_dir=args.plot_output_dir,
        ))

    elif args.command == "run-all":
        scenarios_dir = Path(args.scenarios_dir)
        yaml_files = sorted(scenarios_dir.glob("*.yaml"))
        if not yaml_files:
            print(f"Nenhum arquivo YAML encontrado em: {scenarios_dir}", file=sys.stderr)
            sys.exit(1)

        algos = [args.algorithm] if args.algorithm else list(_ALGORITHMS)
        errors = 0
        for yaml_file in yaml_files:
            for algo in algos:
                rc = _run_one(str(yaml_file), algo, None, args.no_export)
                if rc != 0:
                    errors += 1

        if errors:
            print(f"\n{errors} cenário(s) não finalizaram.", file=sys.stderr)
            sys.exit(1)

    elif args.command == "plot":
        from utils.plotter import plot_all
        plot_all(args.csv)

    elif args.command == "plot-initial":
        from utils.graph_plotter import generate_initial_image, generate_all
        target = Path(args.target)
        out_dir = args.output_dir
        show_agents = not args.no_agents
        if target.is_dir():
            paths = generate_all(target, out_dir, show_agents=show_agents)
            print(f"\n{len(paths)} imagem(ns) gerada(s).")
        else:
            generate_initial_image(target, out_dir, show_agents=show_agents)

    elif args.command == "plot-paths":
        sys.exit(_run_one(
            args.scenario, args.algorithm, args.seed, no_export=True,
            plot_paths=True, plot_output_dir=args.output_dir,
        ))


if __name__ == "__main__":
    main()
