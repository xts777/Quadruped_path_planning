from dataclasses import dataclass
import random
import math


@dataclass(frozen=True)
class BenchmarkCase:
    case_name: str
    start_pos: tuple[float, float]
    goal_pos: tuple[float, float]


def generate_benchmark_cases(width: int, height: int) -> list[BenchmarkCase]:
    """
    Generates a small but varied set of start/goal pairs for path planning benchmarks.
    """
    margin = 2.0
    near = 8.0
    mid_x = width / 2.0
    mid_y = height / 2.0

    cases = [
        BenchmarkCase(
            case_name="diagonal_long",
            start_pos=(margin, margin),
            goal_pos=(width - margin - 1.0, height - margin - 1.0),
        ),
        BenchmarkCase(
            case_name="reverse_diagonal_long",
            start_pos=(width - margin - 1.0, margin),
            goal_pos=(margin, height - margin - 1.0),
        ),
        BenchmarkCase(
            case_name="center_to_corner",
            start_pos=(mid_x, mid_y),
            goal_pos=(width - margin - 1.0, height - margin - 1.0),
        ),
        BenchmarkCase(
            case_name="short_horizontal",
            start_pos=(near, mid_y),
            goal_pos=(near + 12.0, mid_y),
        ),
        BenchmarkCase(
            case_name="short_vertical",
            start_pos=(mid_x, near),
            goal_pos=(mid_x, near + 12.0),
        ),
    ]

    clipped_cases: list[BenchmarkCase] = []
    for case in cases:
        start_x = min(max(case.start_pos[0], 0.0), width - 2.0)
        start_y = min(max(case.start_pos[1], 0.0), height - 2.0)
        goal_x = min(max(case.goal_pos[0], 0.0), width - 2.0)
        goal_y = min(max(case.goal_pos[1], 0.0), height - 2.0)

        clipped_cases.append(
            BenchmarkCase(
                case_name=case.case_name,
                start_pos=(start_x, start_y),
                goal_pos=(goal_x, goal_y),
            )
        )

    return clipped_cases


def generate_random_benchmark_cases(
    width: int,
    height: int,
    count: int,
    seed: int | None = None,
    margin: float = 2.0,
    min_separation: float = 4.0,
) -> list[BenchmarkCase]:
    """
    Generates random start/goal pairs for larger-scale benchmarking.

    Start and goal are sampled independently as real-valued coordinates within
    the map bounds, with a small margin from the edges.
    """
    rng = random.Random(seed)
    cases: list[BenchmarkCase] = []
    max_x = max(0.0, width - 2.0)
    max_y = max(0.0, height - 2.0)

    def sample_point() -> tuple[float, float]:
        return (
            round(rng.uniform(margin, max_x - margin)),
            round(rng.uniform(margin, max_y - margin)),
        )

    attempts = 0
    max_attempts = max(50, count * 20)

    while len(cases) < count and attempts < max_attempts:
        attempts += 1
        start_pos = sample_point()
        goal_pos = sample_point()

        distance = math.hypot(goal_pos[0] - start_pos[0], goal_pos[1] - start_pos[1])
        if distance < min_separation:
            continue

        cases.append(
            BenchmarkCase(
                case_name=f"random_{len(cases):03d}",
                start_pos=start_pos,
                goal_pos=goal_pos,
            )
        )

    return cases