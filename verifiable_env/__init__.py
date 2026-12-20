"""Verifiable RL environment for code optimization.

An episode is a budget of iterative code submissions for one task.
Every submission is graded by an untrusted-code evaluator (correctness
on held-out, seeded inputs computed by a trusted reference, timed and
profiled in a subprocess) and a strict reward function whose central
invariant is: **no positive reward without a 100% unit-test pass rate**.
"""

from .reward import RewardBreakdown, compute_reward
from .tasks import TASKS, get_task
from . import cpp_tasks  # noqa: F401  (registers C++/CUDA tasks in TASKS)
from .environment import CodeOptimizationEnv
from .evaluator import EvalResult, evaluate

__all__ = [
    "RewardBreakdown", "compute_reward",
    "TASKS", "get_task",
    "CodeOptimizationEnv",
    "EvalResult", "evaluate",
]
__version__ = "1.0.0"
