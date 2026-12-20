from pathlib import Path

from verifiable_env import CodeOptimizationEnv

SOL = Path(__file__).resolve().parents[1] / "examples" / "solutions"


def test_reset_is_deterministic():
    a, _ = CodeOptimizationEnv().reset(seed=42)
    b, _ = CodeOptimizationEnv().reset(seed=42)
    assert a["task_id"] == b["task_id"]
    assert a["starter_code"] == b["starter_code"]
    assert "eval_seed" not in a and "_eval_seed" not in a  # holdout hidden


def test_episode_iterates_and_truncates():
    env = CodeOptimizationEnv(task_id="sum_evens", max_steps=2)
    obs, _ = env.reset(seed=1)
    _, r1, term1, trunc1, _ = env.step({"code": obs["starter_code"]})
    assert not term1 and not trunc1 and r1 > 0  # correct baseline
    _, _, term2, trunc2, _ = env.step({"code": obs["starter_code"]})
    assert trunc2 and not term2  # budget exhausted


def test_optimised_beats_starter_within_episode():
    env = CodeOptimizationEnv(task_id="dedup_preserve_order", max_steps=3)
    obs, _ = env.reset(seed=5)
    _, r_base, _, _, _ = env.step(obs["starter_code"])
    opt = (SOL / "dedup_preserve_order.py").read_text(encoding="utf-8")
    _, r_opt, _, _, info = env.step({"code": opt})
    assert r_opt > r_base
    assert info["best_reward"] == r_opt
    assert info["feedback"]["pass_rate"] == 1.0


def test_step_before_reset_raises():
    env = CodeOptimizationEnv(task_id="sum_evens")
    try:
        env.step("def sum_evens(xs):\n    return 0\n")
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
