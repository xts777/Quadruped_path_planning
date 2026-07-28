from terrain import TerrainMap
from config import RobotConfig, CostFunctionWeight
from cost_function import PathEvaluator
from planners import AStarPlanner, ThetaStarPlanner, BidirectionalAStarPlanner
from planners.base_planner import BasePlanner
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
class PlannerBenchmarkResult:
    path: list[tuple[float, float]]
    cost: float
    time: float


@dataclass
class BenchmarkRunResult:
    case: BenchmarkCase
    # key: f"{planner_name} ({heuristic_name})" -> PlannerBenchmarkResult
    combo_results: dict[str, PlannerBenchmarkResult]


def export_benchmark_csv(
    benchmark_runs: list[BenchmarkRunResult],
    output_dir: str = "outputs",
) -> tuple[Path, Path]:
    """
    Exports benchmark summary and path points to CSV files.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_csv = output_path / f"planner_benchmark_summary_{timestamp}.csv"
    path_csv = output_path / f"planner_benchmark_paths_{timestamp}.csv"

    with summary_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "case_name",
            "planner_heuristic_combo",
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
            for combo_name, result in run_result.combo_results.items():
                writer.writerow([
                    run_result.case.case_name,
                    combo_name,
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
        writer.writerow(["case_name", "planner_heuristic_combo", "step_index", "x", "y"])

        for run_result in benchmark_runs:
            for combo_name, result in run_result.combo_results.items():
                for step_index, (x, y) in enumerate(result.path):
                    writer.writerow([run_result.case.case_name, combo_name, step_index, x, y])

    return summary_csv, path_csv


def run_benchmark_cases(
    planners: dict[str, BasePlanner],
    benchmark_cases: list[BenchmarkCase],
    heuristic_names: list[str],
) -> list[BenchmarkRunResult]:
    """
    Runs the benchmark suite across multiple planners and heuristics.
    """
    benchmark_runs: list[BenchmarkRunResult] = []

    for benchmark_case in benchmark_cases:
        print(f"\n=== Case: {benchmark_case.case_name} ===")
        print(f"Start: {benchmark_case.start_pos} -> Goal: {benchmark_case.goal_pos}")
        
        combo_results: dict[str, PlannerBenchmarkResult] = {}

        for planner_name, planner in planners.items():
            print(f"\n  --- Planner: {planner_name} ---")
            for heuristic_name in heuristic_names:
                combo_label = f"{planner_name} ({heuristic_name})"
                
                # Check if planner accepts heuristic parameter
                path, cost, exec_time = planner.plan(
                    benchmark_case.start_pos,
                    benchmark_case.goal_pos,
                    heuristic=heuristic_name,
                )

                combo_results[combo_label] = PlannerBenchmarkResult(
                    path=path, cost=cost, time=exec_time
                )

                if path:
                    print(f"    {heuristic_name}: Success ({len(path)} steps, cost={cost:.2f}, time={exec_time:.4f}s)")
                else:
                    print(f"    {heuristic_name}: Failed (time={exec_time:.4f}s)")

        benchmark_runs.append(
            BenchmarkRunResult(case=benchmark_case, combo_results=combo_results)
        )

    return benchmark_runs


def select_plot_paths_for_case(
    benchmark_runs: list[BenchmarkRunResult],
    target_case_name: str = "diagonal_long",
    preferred_heuristics: list[str] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    """
    Selects clean, representative paths for plotting from a single target benchmark case.
    This avoids overwhelming the 3D plot with hundreds of lines.
    """
    preferred_heuristics = preferred_heuristics or ["octile", "euclidean", "dijkstra"]
    paths_to_plot: dict[str, list[tuple[float, float]]] = {}

    target_run = next((run for run in benchmark_runs if run.case.case_name == target_case_name), None)
    if not target_run and benchmark_runs:
        target_run = benchmark_runs[0]

    if target_run:
        for combo_name, result in target_run.combo_results.items():
            # Filter for clean visualization (e.g. preferred heuristics)
            if any(h_name in combo_name for h_name in preferred_heuristics):
                if result.path:
                    paths_to_plot[combo_name] = result.path

    return paths_to_plot


def main():
    print("=== Quadruped Path Planning System ===")
    
    print("Generating terrain data...")
    terrain = TerrainMap(width=50, height=50, noise_scale=10.0, max_height=5.0)

    config = RobotConfig()
    weights = CostFunctionWeight()
    evaluator = PathEvaluator(terrain, config, weights)

    # Initialize all 3 planners
    planners: dict[str, BasePlanner] = {
        "A*": AStarPlanner(evaluator),
        "Theta*": ThetaStarPlanner(evaluator),
        "Bidirectional A*": BidirectionalAStarPlanner(evaluator),
    }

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

    print("\nStarting Multi-Planner Multi-Heuristic Benchmark...")
    benchmark_runs = run_benchmark_cases(planners, benchmark_cases, heuristic_names)

    summary_csv, path_csv = export_benchmark_csv(benchmark_runs)
    print(f"\nCSV saved: {summary_csv}")
    print(f"CSV saved: {path_csv}")

    # Select clean paths from a single representative case for beautiful visualization
    target_case = "diagonal_long"
    paths_to_plot = select_plot_paths_for_case(
        benchmark_runs,
        target_case_name=target_case,
        preferred_heuristics=["octile", "dijkstra"],  # Compare Octile & Dijkstra across planners
    )

    if paths_to_plot:
        print(f"\nDisplaying and saving 3D plot for case '{target_case}' ({len(paths_to_plot)} paths)...")
        plot_terrain_with_paths(terrain, paths_to_plot, save_path="outputs/3d_path_comparison.png")
    else:
        print("Path Not Found for plotting.")


if __name__ == "__main__":
    main()