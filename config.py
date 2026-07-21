from dataclasses import dataclass

@dataclass
class RobotConfig:
    """regulation for robot"""
    max_stride: float = 2.0
    max_step_height: float = 1.5
    max_gradient: float = 1.0

@dataclass
class CostFunctionWeight:
    w_dist: float = 1.0
    w_energy: float = 2.0
    w_risk: float = 5.0
    risk_alpha: float = 2.0
