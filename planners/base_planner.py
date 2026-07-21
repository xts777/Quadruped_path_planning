from abc import ABC, abstractmethod
from cost_function import PathEvaluator

class BasePlanner(ABC):
    def __init__(self, evaluator: PathEvaluator):
        self.evaluator = evaluator

    @abstractmethod
    def plan(
        self,
        start_pos: tuple[float, float],
        goal_pos: tuple[float, float]
    ) -> tuple[list[tuple[float, float]], float, float]:
        """
        method to plan from start pos to goal pos

        args:
            start_pos: start position (x, y)
            goal_pos: goal position (x, y)
        
        returns:
            tuple:
                path: list of positions (x, y) from start to goal [(x0, y0), (x1, y1), ...]
                cost: total cost of the path
                time: execution time
        """
        pass