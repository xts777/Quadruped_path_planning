import time
import heapq
import math
from planners.base_planner import BasePlanner
from cost_function import PathEvaluator
from planners.heuristics import Heuristic, OctileHeuristic, create_heuristic


class ThetaStarPlanner(BasePlanner):
    """
    Theta* (Theta-star) Algorithm Skeleton for Terrain Path Planning.
    
    Theta* is an Any-Angle Path Planning algorithm.
    Unlike standard A*, if a "Line-of-Sight" (straight path) exists between the parent 
    of the current node parent(current) and a neighbor node, Theta* skips the intermediate 
    node (current) and connects parent(current) directly to the neighbor.
    """

    def __init__(self, evaluator: PathEvaluator, heuristic: Heuristic | str | None = None):
        super().__init__(evaluator)
        # search direction(8 directions:up, down, left, right, diagonal)
        self.directions = [
            (0, 1), (1, 0), (0, -1), (-1, 0),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]
        self.goal_tolerance = 1e-3
        self.heuristic = self._resolve_heuristic(heuristic)

    def _resolve_heuristic(self, heuristic: Heuristic | str | None) -> Heuristic:
        if heuristic is None:
            return OctileHeuristic()
        if isinstance(heuristic, str):
            return create_heuristic(heuristic)
        return heuristic

    def _line_of_sight(self, p1: tuple[float, float], p2: tuple[float, float]) -> tuple[bool, float]:
        """
        Checks whether a straight line exists between p1 and p2 without obstacles/steep terrain,
        and calculates the cost along this line segment.
        """
        if not self.evaluator.is_valid_path(p1, p2):
            return False, float('inf')
        cost = self.evaluator.calculate_cost(p1, p2)
        return cost < float('inf'), cost

    def _reconstruct_path(
        self,
        came_from: dict[tuple[float, float], tuple[float, float]],
        current: tuple[float, float],
        start_pos: tuple[float, float]
    ) -> list[tuple[float, float]]:
        """
        Reconstructs the path from the start node to the current node.
        """
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        if path[-1] != start_pos:
            path.append(start_pos)
        path.reverse()
        return path

    def plan(
        self,
        start_pos: tuple[float, float],
        goal_pos: tuple[float, float],
        heuristic: Heuristic | str | None = None
    ) -> tuple[list[tuple[float, float]], float, float]:
        """
        Theta* Main Search Loop
        """
        active_heuristic = self._resolve_heuristic(heuristic)
        start_time = time.time()

        open_set = []
        heapq.heappush(open_set, (active_heuristic.estimate(start_pos, goal_pos, self.evaluator), start_pos))

        came_from: dict[tuple[float, float], tuple[float, float]] = {}
        g_score: dict[tuple[float, float], float] = {start_pos: 0.0}
        closed_set: set[tuple[float, float]] = set()

        while open_set:
            current_f, current = heapq.heappop(open_set)

            if current in closed_set:
                continue
            closed_set.add(current)

            # Goal reached judgment
            dist_to_goal = math.hypot(goal_pos[0] - current[0], goal_pos[1] - current[1])
            if dist_to_goal < self.goal_tolerance:
                path = self._reconstruct_path(came_from, current, start_pos)
                end_time = time.time()
                return path, g_score[current], end_time - start_time

            # Check neighbors
            for dx, dy in self.directions:
                neighbor = (current[0] + dx, current[1] + dy)

                if neighbor in closed_set:
                    continue

                parent_of_current = came_from.get(current, current)
                has_los, los_cost = self._line_of_sight(parent_of_current, neighbor)
                if has_los:
                    tentative_g = g_score[parent_of_current] + los_cost
                    parent = parent_of_current
                else:
                    if not self.evaluator.is_valid_path(current, neighbor):
                        continue
                    step_cost = self.evaluator.calculate_cost(current, neighbor)
                    tentative_g = g_score[current] + step_cost
                    parent = current
                
                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = parent
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + active_heuristic.estimate(neighbor, goal_pos, self.evaluator)
                    heapq.heappush(open_set, (f_score, neighbor))

        end_time = time.time()
        print("Theta*: Path not found.")
        return [], float('inf'), end_time - start_time
