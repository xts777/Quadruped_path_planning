from terrain import TerrainMap
from config import RobotConfig, CostFunctionWeight
from cost_function import PathEvaluator
from planners.astar_planner import AStarPlanner
from visualizer import plot_terrain_with_paths
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import csv


@dataclass
class HeuristicBenchmarkResult:
    path: list[tuple[float, float]]
    cost: float
    time: float


def export_heuristic_benchmark_csv(
    benchmark_results: dict[str, HeuristicBenchmarkResult],
    start_pos: tuple[float, float],
    goal_pos: tuple[float, float],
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

        for heuristic_name, result in benchmark_results.items():
            writer.writerow([
                heuristic_name,
                bool(result.path),
                len(result.path),
                result.cost,
                result.time,
                start_pos[0],
                start_pos[1],
                goal_pos[0],
                goal_pos[1],
            ])

    with path_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["heuristic_name", "step_index", "x", "y"])

        for heuristic_name, result in benchmark_results.items():
            for step_index, (x, y) in enumerate(result.path):
                writer.writerow([heuristic_name, step_index, x, y])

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

def main():
    print("=== Quadruped Path Planning System ===")
    
    print("Generating terrain data...")
    terrain = TerrainMap(width=50, height=50, noise_scale=10.0, max_height=5.0)

    config = RobotConfig()
    weights = CostFunctionWeight()
    evaluator = PathEvaluator(terrain, config, weights)
    planner = AStarPlanner(evaluator)

    start_pos = (2.0, 2.0)
    goal_pos = (45.0, 45.0)

    heuristic_names = [
        "zero",
        "manhattan",
        "euclidean",
        "octile",
        "weighted_euclidean:1.2",
    ]

    print("\nStart A* Search...")
    print(f"Start: {start_pos} -> Goal: {goal_pos}")

    benchmark_results = run_heuristic_benchmark(planner, start_pos, goal_pos, heuristic_names)

    print("\n=== Search Results ===")
    paths_to_plot: dict[str, list[tuple[float, float]]] = {}
    for heuristic_name, result in benchmark_results.items():
        path = result.path
        cost = result.cost
        exec_time = result.time

        if path:
            print(
                f"{heuristic_name}: steps={len(path)}, cost={cost:.2f}, time={exec_time:.4f}s"
            )
            paths_to_plot[heuristic_name] = path
        else:
            print(f"{heuristic_name}: path not found, time={exec_time:.4f}s")

    summary_csv, path_csv = export_heuristic_benchmark_csv(
        benchmark_results,
        start_pos,
        goal_pos,
    )

    print(f"\nCSV saved: {summary_csv}")
    print(f"CSV saved: {path_csv}")

    if paths_to_plot:
        plot_terrain_with_paths(terrain, paths_to_plot)
    else:
        print("Path Not Found. (Constraints too strict or goal surrounded by obstacles)")

if __name__ == "__main__":
    main()