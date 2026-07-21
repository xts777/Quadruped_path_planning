from terrain import TerrainMap
from config import RobotConfig, CostFunctionWeight
import math

class PathEvaluator:
    """
    A class to check whether moving from p1 to p2 is available, and 
    calculate the cost of the movement.
    """
    def __init__(
        self, terrain_map: TerrainMap, robot_config: RobotConfig, cost_weight: CostFunctionWeight
    ):
        self.terrain = terrain_map
        self.robot_config = robot_config
        self.cost_weight = cost_weight

    def _get_step_metrics(self, p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float, float]:
        """
        internal method to calculate stride, step height, and gradient
        """
        stride: float = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        
        p1_height: float = self.terrain.get_height_continuous(p1[0], p1[1])
        p2_height: float = self.terrain.get_height_continuous(p2[0], p2[1])
        step_height: float = abs(p2_height - p1_height)
        
        gradient: float = step_height / (stride + 1e-10)
        
        return stride, step_height, gradient

    def is_valid_path(
        self,
        p1: tuple[float, float], 
        p2: tuple[float, float]
    ) -> bool:
        """
        Returns true if the path is valid, false otherwise.
        """
        stride, step_height, gradient = self._get_step_metrics(p1, p2)
        check_stride: bool = stride <= self.robot_config.max_stride
        check_step_height: bool = step_height <= self.robot_config.max_step_height
        check_gradient: bool = gradient <= self.robot_config.max_gradient
        
        return check_stride and check_step_height and check_gradient

    def calculate_cost(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float]
    ) -> float:
        """
        Calculates the cost of moving from p1 to p2.
        """
        stride, step_height, gradient = self._get_step_metrics(p1, p2)
        if not (stride <= self.robot_config.max_stride and 
                step_height <= self.robot_config.max_step_height and 
                gradient <= self.robot_config.max_gradient):
            return float('inf')

        c_dist: float = self.cost_weight.w_dist * stride
        c_energy: float = self.cost_weight.w_energy * (step_height ** 2)
        c_risk: float = self.cost_weight.w_risk * math.exp(self.cost_weight.risk_alpha * (gradient ** 2))
        
        total_cost: float = c_dist + c_energy + c_risk

        return total_cost

if __name__ == "__main__":
    print("=== PathEvaluator Test ===")
    
    print("Generating TerrainMap...")
    terrain = TerrainMap(width=10, height=10, noise_scale=5.0)
    
    config = RobotConfig()
    weights = CostFunctionWeight()
    
    evaluator = PathEvaluator(terrain, config, weights)
    
    print("\n[Test 1: Safe short step on flat ground]")
    p1_safe = (5.0, 5.0)
    p2_safe = (6.0, 5.0)
    
    is_valid_1 = evaluator.is_valid_path(p1_safe, p2_safe)
    cost_1 = evaluator.calculate_cost(p1_safe, p2_safe)
    print(f"p1: {p1_safe} -> p2: {p2_safe}")
    print(f"Valid: {is_valid_1}, Cost: {cost_1:.3f}")
    
    print("\n[Test 2: Step over stride limit (expected error)]")
    p2_far = (10.0, 5.0)
    
    is_valid_2 = evaluator.is_valid_path(p1_safe, p2_far)
    cost_2 = evaluator.calculate_cost(p1_safe, p2_far)
    print(f"p1: {p1_safe} -> p2: {p2_far}")
    print(f"Valid: {is_valid_2}, Cost: {cost_2}")
    
    print("\n[Test 3: Staying at the same location (check for division by zero)]")
    is_valid_3 = evaluator.is_valid_path(p1_safe, p1_safe)
    cost_3 = evaluator.calculate_cost(p1_safe, p1_safe)
    print(f"p1: {p1_safe} -> p2: {p1_safe}")
    print(f"Valid: {is_valid_3}, Cost: {cost_3:.3f}")

    print("\n=== Test Finished ===")