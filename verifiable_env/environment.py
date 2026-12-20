"""Iterative RL environment (Gymnasium-style API, stdlib-only core).

    env = CodeOptimizationEnv(task_id="dedup_preserve_order", max_steps=5)
    obs, info = env.reset(seed=0)    # deterministic for a given seed
    obs, reward, terminated, truncated, info = env.step({"code": candidate})

Observation: dict with the task prompt, starter code, iteration budget
and (after each step) the full verifier feedback for the last submission.
The episode's held-out evaluation seed is derived from ``reset(seed)``
and never exposed in the observation, so successive episodes grade on
fresh inputs. ``terminated`` fires early when a submission is fully
correct and reaches reward >= 0.9; ``truncated`` at the step budget.
"""
from __future__ import annotations

import random

from .evaluator import evaluate
from .tasks import TASKS, get_task


class CodeOptimizationEnv:
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, task_id: str | None = None, max_steps: int = 5,
                 include_compiled: bool = False):
        self.task_ids = sorted(
            t.id for t in TASKS.values()
            if include_compiled or t.language == "python")
        if task_id is not None:
            get_task(task_id)  # validates
            self.task_ids = [task_id]
        self.max_steps = max_steps
        self.task = None
        self.iteration = 0
        self._eval_seed = 0
        self._bench_seed = 0
        self.best_reward = float("-inf")
        self.history: list[dict] = []

    # -- gym-style API ------------------------------------------------ #
    def reset(self, seed=None, task_id: str | None = None, options=None):
        rng = random.Random(seed)
        chosen = task_id or rng.choice(self.task_ids)
        self.task = get_task(chosen)
        # Holdout seeds: derived from the episode seed, kept out of obs.
        self._eval_seed = rng.randrange(1, 2**31)
        self._bench_seed = rng.randrange(1, 2**31)
        self.iteration = 0
        self.best_reward = float("-inf")
        self.history = []
        return self._obs(last_feedback=None), {}

    def step(self, action):
        if self.task is None:
            raise RuntimeError("call reset(seed=...) before step()")
        if self.iteration >= self.max_steps:
            raise RuntimeError("episode finished; call reset()")
        code = action["code"] if isinstance(action, dict) else str(action)
        result = evaluate(self.task, code, seed=self._eval_seed,
                          bench_seed=self._bench_seed)
        self.iteration += 1
        self.best_reward = max(self.best_reward, result.reward)
        feedback = {
            "status": result.status,
            "pass_rate": result.pass_rate,
            "passed": result.passed, "total": result.total,
            "speedup": result.speedup,
            "memory_ratio": result.memory_ratio,
            "median_time_s": result.median_time_s,
            "baseline_median_time_s": result.baseline_median_time_s,
            "peak_memory_bytes": result.peak_memory_bytes,
            "errors": result.errors[:3],
            "code_sha256": result.code_sha256,
        }
        self.history.append({"iteration": self.iteration, "reward": result.reward,
                             **feedback})
        terminated = (result.status == "ok" and result.pass_rate == 1.0
                      and result.reward >= 0.9)
        truncated = self.iteration >= self.max_steps and not terminated
        info = {"feedback": feedback, "best_reward": self.best_reward,
                "result": result}
        return self._obs(feedback), result.reward, terminated, truncated, info

    def render(self, mode="ansi"):
        if self.task is None:
            return "call reset() first"
        lines = [f"[{self.task.id}] {self.task.title}", self.task.prompt,
                 f"iteration {self.iteration}/{self.max_steps}  best={self.best_reward}"]
        for h in self.history:
            lines.append(
                f"  step {h['iteration']}: reward={h['reward']:.3f} "
                f"pass={h['passed']}/{h['total']} speedup={h['speedup']} "
                f"errors={h['errors'][:1]}")
        return "\n".join(lines)

    def close(self):
        pass

    # -- helpers ------------------------------------------------------ #
    def _obs(self, last_feedback):
        return {
            "task_id": self.task.id,
            "language": self.task.language,
            "title": self.task.title,
            "prompt": self.task.prompt,
            "entry_point": self.task.entry_point,
            "starter_code": self.task.starter_code,
            "target_speedup": self.task.target_speedup,
            "iteration": self.iteration,
            "max_steps": self.max_steps,
            "last_feedback": last_feedback,
            "best_reward": None if self.best_reward == float("-inf") else self.best_reward,
        }

    def gymnasium_env(self):
        """Wrap in a real gymnasium.Env if gymnasium is installed.

        Observation/action spaces are Text, matching the dict->str
        rendering; ``step`` accepts a code string. Raises ImportError
        with install instructions otherwise (core env needs no deps).
        """
        try:
            import gymnasium as gym
            from gymnasium import spaces
        except ImportError as e:
            raise ImportError(
                "gymnasium not installed; `pip install 'verifiable-rl-env[gymnasium]'`. "
                "The stdlib CodeOptimizationEnv API is otherwise identical.") from e

        outer = self

        class _GymEnv(gym.Env):
            metadata = {"render_modes": ["ansi"]}
            def __init__(self):
                self.action_space = spaces.Text(max_length=200_000)
                self.observation_space = spaces.Text(max_length=200_000)
            def reset(self, seed=None, options=None):
                super().reset(seed=seed)
                obs, _ = outer.reset(seed=seed)
                return outer.render(), {}
            def step(self, action):
                obs, r, term, trunc, info = outer.step(action)
                return outer.render(), r, term, trunc, {k: v for k, v in info.items() if k != "result"}
            def render(self):
                return outer.render()
        return _GymEnv()
