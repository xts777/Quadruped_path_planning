import glob
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def find_latest_summary_csv(output_dir: str = "outputs") -> str:
    """
    Finds the most recent planner_benchmark_summary_*.csv file in output_dir.
    """
    pattern = os.path.join(output_dir, "planner_benchmark_summary_*.csv")
    files = glob.glob(pattern)
    if not files:
        pattern = os.path.join(output_dir, "heuristic_benchmark_summary_*.csv")
        files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No summary CSV file found in {output_dir}")
    
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def parse_planner_and_heuristic(combo_name: str) -> tuple[str, str]:
    """
    Parses 'Planner (Heuristic)' string into (Planner, Heuristic).
    e.g. 'Theta* (octile)' -> ('Theta*', 'octile')
    """
    if "(" in combo_name and combo_name.endswith(")"):
        parts = combo_name.rsplit(" (", 1)
        planner = parts[0].strip()
        heuristic = parts[1][:-1].strip()
        return planner, heuristic
    return "A*", combo_name


def plot_summary_charts(csv_path: str, save_path: str = "outputs/benchmark_summary_charts.png"):
    print(f"Loading benchmark data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Filter only successful runs
    if "found" in df.columns:
        df = df[df["found"] == True].copy()

    combo_col = "planner_heuristic_combo" if "planner_heuristic_combo" in df.columns else "heuristic_name"
    
    # Extract Planner and Heuristic columns
    parsed = df[combo_col].apply(parse_planner_and_heuristic)
    df["planner"] = [p[0] for p in parsed]
    df["heuristic"] = [p[1] for p in parsed]

    # Filter out invalid costs
    df = df[np.isfinite(df["cost"])].copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Quadruped Path Planning Benchmark: A* vs Theta* vs Bidirectional A*", fontsize=16, fontweight='bold')

    planner_order = ["A*", "Theta*", "Bidirectional A*"]
    found_planners = df["planner"].unique().tolist()
    planners = [p for p in planner_order if p in found_planners] + [p for p in found_planners if p not in planner_order]
    
    colors = {"A*": "#1f77b4", "Theta*": "#ff7f0e", "Bidirectional A*": "#2ca02c"}

    # 1. Execution Time Comparison (Bar Chart)
    ax1 = axes[0, 0]
    time_grouped = df.groupby("planner")["time_sec"].mean().reindex(planners)
    bars1 = ax1.bar(time_grouped.index, time_grouped.values, color=[colors.get(p, "gray") for p in time_grouped.index], alpha=0.85, edgecolor='black')
    ax1.set_title("Average Execution Time (Lower is Better)")
    ax1.set_ylabel("Time (seconds)")
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.001, f"{yval:.4f}s", ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 2. Path Cost Comparison (Bar Chart)
    ax2 = axes[0, 1]
    cost_grouped = df.groupby("planner")["cost"].mean().reindex(planners)
    bars2 = ax2.bar(cost_grouped.index, cost_grouped.values, color=[colors.get(p, "gray") for p in cost_grouped.index], alpha=0.85, edgecolor='black')
    ax2.set_title("Average Path Cost (Lower is Better - Theta* Shortcuts)")
    ax2.set_ylabel("Cost")
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f"{yval:.1f}", ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 3. Execution Time by Heuristic (Grouped Bar Chart)
    ax3 = axes[1, 0]
    heuristic_order = ["dijkstra", "manhattan", "euclidean", "octile", "weighted_euclidean:1.2"]
    found_heuristics = df["heuristic"].unique().tolist()
    heuristics = [h for h in heuristic_order if h in found_heuristics] + [h for h in found_heuristics if h not in heuristic_order]

    x = np.arange(len(heuristics))
    width = 0.25

    for idx, p_name in enumerate(planners):
        p_df = df[df["planner"] == p_name]
        mean_times = p_df.groupby("heuristic")["time_sec"].mean().reindex(heuristics).fillna(0)
        ax3.bar(x + idx * width - width/2, mean_times, width, label=p_name, color=colors.get(p_name, "gray"), alpha=0.85, edgecolor='black')

    ax3.set_title("Execution Time by Heuristic")
    ax3.set_xticks(x)
    ax3.set_xticklabels(heuristics, rotation=15, ha='right')
    ax3.set_ylabel("Time (seconds)")
    ax3.legend()
    ax3.grid(axis='y', linestyle='--', alpha=0.7)

    # 4. Cost vs Time Trade-off (Scatter Plot)
    ax4 = axes[1, 1]
    for p_name in planners:
        p_df = df[df["planner"] == p_name]
        ax4.scatter(p_df["time_sec"], p_df["cost"], label=p_name, color=colors.get(p_name, "gray"), s=60, alpha=0.7, edgecolors='black')

    ax4.set_title("Cost vs Time Trade-off Scatter")
    ax4.set_xlabel("Execution Time (seconds)")
    ax4.set_ylabel("Path Cost")
    ax4.legend()
    ax4.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=300)
    print(f"Summary charts successfully saved to: {save_path}")
    plt.show()


def main():
    csv_file = find_latest_summary_csv()
    plot_summary_charts(csv_file)


if __name__ == "__main__":
    main()
