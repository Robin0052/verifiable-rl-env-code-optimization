"""Strict, verifiable reward shaping.

Invariants (enforced here, tested in tests/test_reward.py):
  * pass_rate == 0            -> reward == -1
  * 0 < pass_rate < 1         -> -1 < reward < -0.5   (never positive)
  * pass_rate == 1, baseline-speed/memory -> reward == 0.3
  * pass_rate == 1, >= target speedup and >= 2x memory saving -> 1.0
  * slower / heavier than baseline, but correct -> 0.3 - something (> -0.4)

Formula for a fully correct submission:
    latency_norm = clamp(log(speedup) / log(target_speedup), -1, 1)
    memory_norm  = clamp(log(memory_ratio) / log(2),         -1, 1)
    perf         = 0.8 * latency_norm + 0.2 * memory_norm
    reward       = 0.3 + 0.7 * perf

memory_ratio == 1.0 (neutral) when memory cannot be measured on the
platform, so perf degrades gracefully to the latency term alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class RewardBreakdown:
    pass_rate: float
    speedup: float | None          # baseline_time / candidate_time
    memory_ratio: float | None     # baseline_peak / candidate_peak
    target_speedup: float
    latency_norm: float
    memory_norm: float
    reward: float

    def to_dict(self) -> dict:
        return {
            "pass_rate": self.pass_rate,
            "speedup": self.speedup,
            "memory_ratio": self.memory_ratio,
            "target_speedup": self.target_speedup,
            "latency_norm": self.latency_norm,
            "memory_norm": self.memory_norm,
            "reward": self.reward,
        }


def compute_reward(pass_rate: float, speedup: float | None = None,
                   memory_ratio: float | None = None,
                   target_speedup: float = 2.0) -> RewardBreakdown:
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError(f"pass_rate out of [0,1]: {pass_rate}")
    if pass_rate <= 0.0:
        return RewardBreakdown(pass_rate, speedup, memory_ratio,
                               target_speedup, 0.0, 0.0, -1.0)
    if pass_rate < 1.0:
        # Partial credit, but strictly negative: correctness is a gate,
        # not a trade-off against speed.
        return RewardBreakdown(pass_rate, speedup, memory_ratio,
                               target_speedup, 0.0, 0.0, -1.0 + 0.5 * pass_rate)

    if speedup is None or speedup <= 0:
        latency_norm = 0.0
    elif target_speedup <= 1.0:
        latency_norm = _clamp(math.log(speedup) / math.log(2.0))
    else:
        latency_norm = _clamp(math.log(speedup) / math.log(target_speedup))

    if memory_ratio is None or memory_ratio <= 0:
        memory_norm = 0.0
    else:
        memory_norm = _clamp(math.log(memory_ratio) / math.log(2.0))

    perf = 0.8 * latency_norm + 0.2 * memory_norm
    reward = 0.3 + 0.7 * perf
    return RewardBreakdown(pass_rate, speedup, memory_ratio, target_speedup,
                           latency_norm, memory_norm, reward)
