from terrain import TerrainMap
from config import RobotConfig, CostFunctionWeight
from cost_function import PathEvaluator
from planners.astar_planner import AStarPlanner
from visualizer import plot_terrain_with_paths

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

    print(f"\nStart A* Search...")
    print(f"Start: {start_pos} -> Goal: {goal_pos}")

    path, cost, exec_time = planner.plan(start_pos, goal_pos)

    print("\n=== Search Results ===")
    if path:
        print(f"Path Planning Success!")
        print(f"Number of steps: {len(path)}")
        print(f"Total cost: {cost:.2f}")
        print(f"Calculation time: {exec_time:.4f} seconds")
        print(f"Path sample: {path[:5]} ...")
        paths_to_plot = {"A* (A-star)": path}
        plot_terrain_with_paths(terrain, paths_to_plot)
    else:
        print("Path Not Found. (Constraints too strict or goal surrounded by obstacles)")

if __name__ == "__main__":
    main()