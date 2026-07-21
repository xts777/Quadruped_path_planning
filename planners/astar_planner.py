import time
import math
import heapq
from planners.base_planner import BasePlanner
from cost_function import PathEvaluator

class AStarPlanner(BasePlanner):
    """
    A* (A-star) algorithm implementation for terrain path planning.
    """
    def __init__(self, evaluator: PathEvaluator):
        super().__init__(evaluator)
        # search direction(8 directions:up, down, left, right, diagonal)
        self.directions = [
            (0, 1), (1, 0), (0, -1), (-1, 0),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]

    def _heuristic(self, p1: tuple[float, float], p2: tuple[float, float]) -> float:
        """
        H function to estimate the cost from p1 to p2.
        This function uses the Euclidean distance.
        """
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def plan(
        self,
        start_pos: tuple[float, float],
        goal_pos: tuple[float, float]
    ) -> tuple[list[tuple[float, float]], float, float]:
        """
        A* algorithm main loop.
        """
        start_time = time.time()

        # 1. Initialize data structures
        # open_set: Priority queue of nodes to visit. (F cost, (x, y))
        open_set = []
        heapq.heappush(open_set, (0.0, start_pos))

        # came_from: Dictionary to reconstruct the path. {current position: parent position}
        came_from: dict[tuple[float, float], tuple[float, float]] = {}

        # g_score: Dictionary to store the cost from start to each node. {position: G cost}
        g_score: dict[tuple[float, float], float] = {start_pos: 0.0}

        # 2. Main loop: Repeat until open_set is empty
        while open_set:
            
            # a. Get the node with the lowest F cost from open_set
            current_f, current = heapq.heappop(open_set)
            
            # b. Goal reached judgment: If current is equal to (or sufficiently close to) goal_pos, the search ends
            if self._heuristic(current, goal_pos) < 1e-3:
                path = []
                curr_node = current
                while curr_node in came_from:
                    path.append(curr_node)
                    curr_node = came_from[curr_node]
                path.append(start_pos)
                path.reverse()
                end_time = time.time()
                return path, g_score[current], end_time - start_time
            
            # c. Check neighbors
            for dx, dy in self.directions:
                neighbor = (current[0] + dx, current[1] + dy)
                
                # Check if the path is valid
                if not self.evaluator.is_valid_path(current, neighbor):
                    continue
                
                step_cost = self.evaluator.calculate_cost(current, neighbor)
                
                tentative_g_score = g_score[current] + step_cost
                
                # If the neighbor is not in g_score or the new G cost is lower
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score = tentative_g_score + self._heuristic(neighbor, goal_pos)
                    heapq.heappush(open_set, (f_score, neighbor))

        # 3. Path not found (open_set is empty and goal is not reached)
        end_time = time.time()
        print("Path not found.")
        return [], float('inf'), end_time - start_time