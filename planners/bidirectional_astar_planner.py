import time
import heapq
import math
from planners.base_planner import BasePlanner
from cost_function import PathEvaluator
from planners.heuristics import Heuristic, OctileHeuristic, create_heuristic


class BidirectionalAStarPlanner(BasePlanner):
    """
    Bidirectional A* Algorithm Skeleton for Terrain Path Planning.
    
    Performs forward search from start -> goal and backward search from goal -> start simultaneously.
    The search terminates when the two search frontiers intersect at a meeting node.
    """

    def __init__(self, evaluator: PathEvaluator, heuristic: Heuristic | str | None = None):
        super().__init__(evaluator)
        # search direction(8 directions:up, down, left, right, diagonal)
        self.directions = [
            (0, 1), (1, 0), (0, -1), (-1, 0),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]
        self.heuristic = self._resolve_heuristic(heuristic)

    def _resolve_heuristic(self, heuristic: Heuristic | str | None) -> Heuristic:
        if heuristic is None:
            return OctileHeuristic()
        if isinstance(heuristic, str):
            return create_heuristic(heuristic)
        return heuristic

    def _reconstruct_bidirectional_path(
        self,
        meeting_node: tuple[float, float],
        came_from_fwd: dict[tuple[float, float], tuple[float, float]],
        came_from_bwd: dict[tuple[float, float], tuple[float, float]],
        start_pos: tuple[float, float],
        goal_pos: tuple[float, float],
    ) -> list[tuple[float, float]]:
        """
        Returns Path using forward and backward search result
        """
        # --- Forward Path ---
        path_fwd = [meeting_node]
        curr = meeting_node
        while curr in came_from_fwd:
            curr = came_from_fwd[curr]
            path_fwd.append(curr)
        path_fwd.reverse()

        # --- Backward Path ---
        path_bwd = []
        curr = meeting_node
        while curr in came_from_bwd:
            curr = came_from_bwd[curr]
            path_bwd.append(curr)

        # Avoid duplicate meeting_node
        return path_fwd + path_bwd[1:]

    def plan(
        self,
        start_pos: tuple[float, float],
        goal_pos: tuple[float, float],
        heuristic: Heuristic | str | None = None
    ) -> tuple[list[tuple[float, float]], float, float]:
        """
        Bidirectional A* Main Search Loop
        """
        active_heuristic = self._resolve_heuristic(heuristic)
        start_time = time.time()

        # --- Forward Search Structures (Start -> Goal) ---
        open_fwd = []
        heapq.heappush(open_fwd, (active_heuristic.estimate(start_pos, goal_pos, self.evaluator), start_pos))
        g_fwd: dict[tuple[float, float], float] = {start_pos: 0.0}
        came_from_fwd: dict[tuple[float, float], tuple[float, float]] = {}
        closed_fwd: set[tuple[float, float]] = set()

        # --- Backward Search Structures (Goal -> Start) ---
        open_bwd = []
        heapq.heappush(open_bwd, (active_heuristic.estimate(goal_pos, start_pos, self.evaluator), goal_pos))
        g_bwd: dict[tuple[float, float], float] = {goal_pos: 0.0}
        came_from_bwd: dict[tuple[float, float], tuple[float, float]] = {}
        closed_bwd: set[tuple[float, float]] = set()

        best_meeting_node = None
        min_total_cost = float('inf')

        # Main search loop
        while open_fwd and open_bwd:

            # Expand 1 node from the smaller priority queue
            if len(open_fwd) <= len(open_bwd):
                # --- Forward Step ---
                current_f, current = heapq.heappop(open_fwd)
                if current in closed_fwd:
                    continue
                closed_fwd.add(current)

                # Meeting Check
                if current in closed_bwd:
                    total_cost = g_fwd[current] + g_bwd[current]
                    if total_cost < min_total_cost:
                        min_total_cost = total_cost
                        best_meeting_node = current
                        break

                for dx, dy in self.directions:
                    neighbor = (current[0] + dx, current[1] + dy)
                    if neighbor in closed_fwd or not self.evaluator.is_valid_path(current, neighbor):
                        continue

                    step_cost = self.evaluator.calculate_cost(current, neighbor)
                    tentative_g = g_fwd[current] + step_cost

                    if tentative_g < g_fwd.get(neighbor, float('inf')):
                        came_from_fwd[neighbor] = current
                        g_fwd[neighbor] = tentative_g
                        f_score = tentative_g + active_heuristic.estimate(neighbor, goal_pos, self.evaluator)
                        heapq.heappush(open_fwd, (f_score, neighbor))
            else:
                # --- Backward Step ---
                current_f, current = heapq.heappop(open_bwd)
                if current in closed_bwd:
                    continue
                closed_bwd.add(current)

                # Meeting Check
                if current in closed_fwd:
                    total_cost = g_fwd[current] + g_bwd[current]
                    if total_cost < min_total_cost:
                        min_total_cost = total_cost
                        best_meeting_node = current
                        break

                for dx, dy in self.directions:
                    neighbor = (current[0] + dx, current[1] + dy)
                    if neighbor in closed_bwd or not self.evaluator.is_valid_path(current, neighbor):
                        continue

                    step_cost = self.evaluator.calculate_cost(current, neighbor)
                    tentative_g = g_bwd[current] + step_cost

                    if tentative_g < g_bwd.get(neighbor, float('inf')):
                        came_from_bwd[neighbor] = current
                        g_bwd[neighbor] = tentative_g
                        f_score = tentative_g + active_heuristic.estimate(neighbor, start_pos, self.evaluator)
                        heapq.heappush(open_bwd, (f_score, neighbor))

        if best_meeting_node is not None:
            path = self._reconstruct_bidirectional_path(
                best_meeting_node, came_from_fwd, came_from_bwd, start_pos, goal_pos
            )
            end_time = time.time()
            return path, min_total_cost, end_time - start_time

        end_time = time.time()
        print("Bidirectional A*: Path not found.")
        return [], float('inf'), end_time - start_time
