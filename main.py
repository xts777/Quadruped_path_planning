from terrain import TerrainMap
from config import RobotConfig, CostFunctionWeight
from cost_function import PathEvaluator
from planners.astar_planner import AStarPlanner
from visualizer import plot_terrain_with_paths
from coordinate_generator import (
    BenchmarkCase,
    generate_benchmark_cases,
    generate_random_benchmark_cases,
)
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import csv


@dataclass
class HeuristicBenchmarkResult:
    path: list[tuple[float, float]]
    cost: float
    time: float


@dataclass
class BenchmarkRunResult:
    case: BenchmarkCase
    heuristic_results: dict[str, HeuristicBenchmarkResult]


def export_heuristic_benchmark_csv(
    benchmark_runs: list[BenchmarkRunResult],
    output_dir: str = "outputs",
) -> tuple[Path, Path]:
    """
    Exports benchmark summary and path points to CSV files.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_csv = output_path / f"heuristic_benchmark_summary_{timestamp}.csv"
    path_csv = output_path / f"heuristic_benchmark_paths_{timestamp}.csv"

    with summary_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "case_name",
            "heuristic_name",
            "found",
            "steps",
            "cost",
            "time_sec",
            "start_x",
            "start_y",
            "goal_x",
            "goal_y",
        ])

        for run_result in benchmark_runs:
            for heuristic_name, result in run_result.heuristic_results.items():
                writer.writerow([
                    run_result.case.case_name,
                    heuristic_name,
                    bool(result.path),
                    len(result.path),
                    result.cost,
                    result.time,
                    run_result.case.start_pos[0],
                    run_result.case.start_pos[1],
                    run_result.case.goal_pos[0],
                    run_result.case.goal_pos[1],
                ])

    with path_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["case_name", "heuristic_name", "step_index", "x", "y"])

        for run_result in benchmark_runs:
            for heuristic_name, result in run_result.heuristic_results.items():
                for step_index, (x, y) in enumerate(result.path):
                    writer.writerow([run_result.case.case_name, heuristic_name, step_index, x, y])

    return summary_csv, path_csv


def run_heuristic_benchmark(
    planner: AStarPlanner,
    start_pos: tuple[float, float],
    goal_pos: tuple[float, float],
    heuristic_names: list[str],
) -> dict[str, HeuristicBenchmarkResult]:
    """
    Runs A* with multiple heuristics and collects the results.
    """
    results: dict[str, HeuristicBenchmarkResult] = {}

    print("\n=== Heuristic Benchmark ===")
    for heuristic_name in heuristic_names:
        print(f"\nRunning heuristic: {heuristic_name}")
        path, cost, exec_time = planner.plan(start_pos, goal_pos, heuristic=heuristic_name)

        results[heuristic_name] = HeuristicBenchmarkResult(path=path, cost=cost, time=exec_time)

        if path:
            print(f"  Success: {len(path)} steps, cost={cost:.2f}, time={exec_time:.4f}s")
        else:
            print(f"  Failed: time={exec_time:.4f}s")

    return results


def run_benchmark_cases(
    planner: AStarPlanner,
    benchmark_cases: list[BenchmarkCase],
    heuristic_names: list[str],
) -> list[BenchmarkRunResult]:
    """
    Runs the benchmark suite across multiple coordinate cases.
    """
    benchmark_runs: list[BenchmarkRunResult] = []

    for benchmark_case in benchmark_cases:
        print(f"\n=== Case: {benchmark_case.case_name} ===")
        print(f"Start: {benchmark_case.start_pos} -> Goal: {benchmark_case.goal_pos}")
        heuristic_results = run_heuristic_benchmark(
            planner,
            benchmark_case.start_pos,
            benchmark_case.goal_pos,
            heuristic_names,
        )
        benchmark_runs.append(
            BenchmarkRunResult(case=benchmark_case, heuristic_results=heuristic_results)
        )

    return benchmark_runs


def select_representative_path(
    benchmark_runs: list[BenchmarkRunResult],
    preferred_heuristic_order: list[str] | None = None,
) -> tuple[str, list[tuple[float, float]]] | None:
    """
    Picks one representative path for plotting.
    """
    preferred_heuristic_order = preferred_heuristic_order or ["octile", "euclidean", "manhattan"]

    for heuristic_name in preferred_heuristic_order:
        for run_result in benchmark_runs:
            result = run_result.heuristic_results.get(heuristic_name)
            if result and result.path:
                return f"{run_result.case.case_name}:{heuristic_name}", result.path

    for run_result in benchmark_runs:
        for heuristic_name, result in run_result.heuristic_results.items():
            if result.path:
                return f"{run_result.case.case_name}:{heuristic_name}", result.path

    return None

def main():
    print("=== Quadruped Path Planning System ===")
    
    print("Generating terrain data...")
    terrain = TerrainMap(width=50, height=50, noise_scale=10.0, max_height=5.0)

    config = RobotConfig()
    weights = CostFunctionWeight()
    evaluator = PathEvaluator(terrain, config, weights)
    planner = AStarPlanner(evaluator)

    benchmark_cases = generate_benchmark_cases(terrain.width, terrain.height)
    benchmark_cases.extend(
        generate_random_benchmark_cases(
            terrain.width,
            terrain.height,
            count=10,
            seed=42,
        )
    )

    heuristic_names = [
        "dijkstra",
        "manhattan",
        "euclidean",
        "octile",
        "weighted_euclidean:1.2",
    ]

    print("\nStart A* Search...")
    benchmark_runs = run_benchmark_cases(planner, benchmark_cases, heuristic_names)

    print("\n=== Search Results ===")
    paths_to_plot: dict[str, list[tuple[float, float]]] = {}
    for run_result in benchmark_runs:
        print(f"\nCase: {run_result.case.case_name}")
        for heuristic_name, result in run_result.heuristic_results.items():
            path = result.path
            cost = result.cost
            exec_time = result.time

            if path:
                print(
                    f"{heuristic_name}: steps={len(path)}, cost={cost:.2f}, time={exec_time:.4f}s"
                )
                paths_to_plot[f"{run_result.case.case_name}:{heuristic_name}"] = path
            else:
                print(f"{heuristic_name}: path not found, time={exec_time:.4f}s")

    summary_csv, path_csv = export_heuristic_benchmark_csv(benchmark_runs)

    print(f"\nCSV saved: {summary_csv}")
    print(f"CSV saved: {path_csv}")

    representative = select_representative_path(benchmark_runs)
    if representative:
        label, path = representative
        paths_to_plot[label] = path

    if paths_to_plot:
        plot_terrain_with_paths(terrain, paths_to_plot)
    else:
        print("Path Not Found. (Constraints too strict or goal surrounded by obstacles)")

if __name__ == "__main__":
    main()