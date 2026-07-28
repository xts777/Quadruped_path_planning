from abc import ABC, abstractmethod
import math

from cost_function import PathEvaluator


class Heuristic(ABC):
    """
    Base class for A* heuristic strategies.
    """

    @abstractmethod
    def estimate(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        evaluator: PathEvaluator
    ) -> float:
        """
        Returns an estimated remaining cost from current to goal.
        """


class EuclideanHeuristic(Heuristic):
    """
    Uses straight-line distance as the estimate.
    """

    def estimate(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        evaluator: PathEvaluator
    ) -> float:
        dist = math.hypot(goal[0] - current[0], goal[1] - current[1])
        return evaluator.cost_weight.w_dist * dist


class ManhattanHeuristic(Heuristic):
    """
    Uses Manhattan distance, which suits 4-connected grids better.
    """

    def estimate(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        evaluator: PathEvaluator
    ) -> float:
        dist = abs(goal[0] - current[0]) + abs(goal[1] - current[1])
        return evaluator.cost_weight.w_dist * dist


class OctileHeuristic(Heuristic):
    """
    Uses octile distance, which is a tight lower bound for 8-connected grids.
    """

    def estimate(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        evaluator: PathEvaluator
    ) -> float:
        dx = abs(goal[0] - current[0])
        dy = abs(goal[1] - current[1])
        diagonal = min(dx, dy)
        straight = max(dx, dy) - diagonal
        dist = diagonal * math.sqrt(2.0) + straight
        return evaluator.cost_weight.w_dist * dist


class WeightedEuclideanHeuristic(Heuristic):
    """
    Scales Euclidean distance with an explicit multiplier.
    """

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def estimate(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        evaluator: PathEvaluator
    ) -> float:
        dist = math.hypot(goal[0] - current[0], goal[1] - current[1])
        return self.scale * evaluator.cost_weight.w_dist * dist


class ZeroHeuristic(Heuristic):
    """
    Returns 0 for all estimates, turning A* into Dijkstra's algorithm.
    """

    def estimate(
        self,
        current: tuple[float, float],
        goal: tuple[float, float],
        evaluator: PathEvaluator
    ) -> float:
        return 0.0


def create_heuristic(name: str | None) -> Heuristic:
    """
    Creates a heuristic instance from a string name.
    """
    normalized = "octile" if name is None else name.strip().lower()

    if normalized in {"zero", "dijkstra", "none"}:
        return ZeroHeuristic()
    if normalized in {"euclidean", "l2"}:
        return EuclideanHeuristic()
    if normalized in {"manhattan", "l1"}:
        return ManhattanHeuristic()
    if normalized in {"octile", "default"}:
        return OctileHeuristic()
    if normalized.startswith("weighted_euclidean:"):
        _, raw_scale = normalized.split(":", 1)
        return WeightedEuclideanHeuristic(float(raw_scale))

    raise ValueError(f"Unknown heuristic: {name}")