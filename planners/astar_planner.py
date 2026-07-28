import time
import heapq
import math
from planners.base_planner import BasePlanner
from cost_function import PathEvaluator
from planners.heuristics import Heuristic, OctileHeuristic, create_heuristic

class AStarPlanner(BasePlanner):
    """
    A* (A-star) algorithm implementation for terrain path planning.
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
        """
        Resolves the configured heuristic object.
        """
        if heuristic is None:
            return OctileHeuristic()
        if isinstance(heuristic, str):
            return create_heuristic(heuristic)
        return heuristic

    def _goal_reached(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        heuristic: Heuristic
    ) -> bool:
        """
        Returns True when the current node is close enough to the goal.
        """
        dist = math.hypot(goal[0] - current[0], goal[1] - current[1])
        return dist < self.goal_tolerance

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

    def _heuristic(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        heuristic: Heuristic | None = None
    ) -> float:
        """
        Delegates to the configured heuristic strategy.
        """
        active_heuristic = heuristic or self.heuristic
        return active_heuristic.estimate(p1, p2, self.evaluator)

    def plan(
        self,
        start_pos: tuple[float, float],
        goal_pos: tuple[float, float],
        heuristic: Heuristic | str | None = None
    ) -> tuple[list[tuple[float, float]], float, float]:
        """
        A* algorithm main loop.
        """
        active_heuristic = self._resolve_heuristic(heuristic)
        start_time = time.time()

        # open_set: Priority queue of nodes to visit. (F cost, (x, y))
        open_set = []
        heapq.heappush(open_set, (self._heuristic(start_pos, goal_pos, active_heuristic), start_pos))

        # came_from: Dictionary to reconstruct the path.
        came_from: dict[tuple[float, float], tuple[float, float]] = {}

        # g_score: Dictionary to store the cost from start to each node. {position: G cost}
        g_score: dict[tuple[float, float], float] = {start_pos: 0.0}
        closed_set: set[tuple[float, float]] = set()

        while open_set:
            
            # Get the node with the lowest F cost from open_set
            current_f, current = heapq.heappop(open_set)

            if current in closed_set:
                continue
            closed_set.add(current)
            
            # Goal reached judgment: If current is equal to (or sufficiently close to) goal_pos, the search ends
            if self._goal_reached(current, goal_pos, active_heuristic):
                path = self._reconstruct_path(came_from, current, start_pos)
                end_time = time.time()
                return path, g_score[current], end_time - start_time
            
            # Check neighbors
            for dx, dy in self.directions:
                neighbor = (current[0] + dx, current[1] + dy)

                if neighbor in closed_set:
                    continue
                
                # Check if the path is valid
                if not self.evaluator.is_valid_path(current, neighbor):
                    continue
                
                step_cost = self.evaluator.calculate_cost(current, neighbor)
                
                tentative_g_score = g_score[current] + step_cost
                
                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score = tentative_g_score + self._heuristic(neighbor, goal_pos, active_heuristic)
                    heapq.heappush(open_set, (f_score, neighbor))

        end_time = time.time()
        print("Path not found.")
        return [], float('inf'), end_time - start_time