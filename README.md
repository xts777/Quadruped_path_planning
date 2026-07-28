# Quadruped Robot Path Planning Benchmark System

A 2D/3D path planning and benchmarking framework designed for quadruped robots operating on 3D rough terrain environments.

> **Note:** This project models global path planning by treating the quadruped robot as a point-mass Center of Mass (CoM).

---

## 📌 Project Overview

Key components and techniques used in this project:

* **Terrain Model:** 3D elevation map generated using Perlin noise (`TerrainMap`).
* **Evaluation & Constraints:** Multi-objective cost function (distance, energy, slope risk) and robot motion constraints (max stride, step height, slope gradient).
* **Search Algorithms:** A*, Theta* (Any-Angle shortcut planning), and Bidirectional A*.
* **Heuristics:** Dijkstra, Manhattan ($L_1$), Euclidean ($L_2$), Octile, and Weighted Euclidean.
* **Visualization & Analytics:** 3D terrain path renderer and 2x2 benchmark summary charts using `matplotlib` and `pandas`.

---

## 📁 Directory Structure

```text
Quadruped_path_planning/
├── main.py                        # Main benchmark execution & 3D path plotting
├── plot_benchmark_summary.py      # Generates 2x2 comparison charts from benchmark CSV results
├── terrain.py                     # Perlin-noise based 3D rough terrain map generation
├── config.py                      # Robot physical constraints & cost weights configuration
├── cost_function.py               # Path validity check & cost evaluation (PathEvaluator)
├── coordinate_generator.py        # Benchmark coordinate case generator (fixed & random)
├── visualizer.py                  # 3D terrain map and path visualization
├── planners/                      # Path planning algorithm implementations
│   ├── __init__.py
│   ├── base_planner.py            # Abstract base class for planners (BasePlanner)
│   ├── heuristics.py              # Heuristic strategy classes
│   ├── astar_planner.py           # Standard A* algorithm
│   ├── theta_star_planner.py      # Theta* algorithm (Any-Angle shortcut planning)
│   └── bidirectional_astar_planner.py # Bidirectional A* algorithm (Simultaneous search)
└── outputs/                       # Benchmark CSV reports and saved charts
```

---

## ⚙️ Key Scripts & Components

### 1. `main.py`
The primary benchmark execution entry point:
* Generates a 50x50 3D rough terrain environment.
* Sets up 5 fixed benchmark cases and 10 random coordinate cases.
* Evaluates all **3 Planners × 5 Heuristics = 15 Combinations** across all test cases.
* Exports detailed summary and path coordinate CSVs to `outputs/` and plots 3D paths for representative cases.

### 2. `plot_benchmark_summary.py`
Reads the latest benchmark CSV summary and outputs publication-ready comparison charts (`outputs/benchmark_summary_charts.png`):
* **Average Execution Time Comparison**
* **Average Path Cost Comparison** (highlights Theta* shortcut efficiency)
* **Execution Time per Heuristic**
* **Cost vs Execution Time Trade-off Scatter Plot**

---

## 🤖 Supported Planners & Heuristics

### Path Planners (`planners/`)
| Planner | Description |
|---|---|
| **A\*** (`AStarPlanner`) | Standard 8-connected grid search algorithm. |
| **Theta\*** (`ThetaStarPlanner`) | Any-Angle path planner using Line-of-Sight (LoS) checks to form **straight-line shortcuts** skipping intermediate grid points. |
| **Bidirectional A\*** (`BidirectionalAStarPlanner`) | Simultaneous search from both start and goal nodes until frontiers meet. |

### Heuristics (`planners/heuristics.py`)
* **Dijkstra (`dijkstra`)**: Uninformed search ($h(n) = 0$).
* **Manhattan (`manhattan`)**: $L_1$ norm distance.
* **Euclidean (`euclidean`)**: Straight-line $L_2$ distance.
* **Octile (`octile`)**: Tight lower-bound distance for 8-connected grid movement (Default).
* **Weighted Euclidean (`weighted_euclidean:1.2`)**: Scaled Euclidean distance for accelerated search.

---

## 🚀 Setup & Environment Instructions

### 1. Prerequisites
* Python 3.10 or higher.

### 2. Virtual Environment Setup
It is strongly recommended to run this project inside a Python virtual environment (`.venv`).

#### On Windows (PowerShell):
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Upgrade pip & install dependencies
python -m pip install --upgrade pip
pip install numpy matplotlib pandas noise
```

#### On Linux / macOS (Bash):
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip & install dependencies
pip install --upgrade pip
pip install numpy matplotlib pandas noise
```

---

## 💻 Usage Instructions

### 1. Run Main Benchmark
Execute the multi-planner multi-heuristic benchmark suite:
```bash
python main.py
```
* Results are saved as timestamped CSV files in `outputs/`.
* A 3D top-down perspective plot displays the generated paths and automatically saves `outputs/3d_path_comparison.png`.

### 2. Generate Summary Comparison Charts
Produce 2x2 comparison figures from the benchmark results:
```bash
python plot_benchmark_summary.py
```
* Charts are saved to `outputs/benchmark_summary_charts.png` and displayed on screen.

---

## 📊 Benchmark Outputs (`outputs/`)

* `planner_benchmark_summary_YYYYMMDD_HHMMSS.csv`: Metrics including execution time, path cost, step count, and success status for each combination.
* `planner_benchmark_paths_YYYYMMDD_HHMMSS.csv`: Full step-by-step $(x, y)$ path coordinates for all benchmark runs.
* `3d_path_comparison.png`: High-resolution 3D visualization of comparing paths on the terrain (top-down perspective).
* `benchmark_summary_charts.png`: 2x2 aggregated performance comparison figures.
