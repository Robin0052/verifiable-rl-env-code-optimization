import pytest
from verifiable_env.reward import compute_reward


def test_total_failure_is_minus_one():
    assert compute_reward(0.0, speedup=100, memory_ratio=100).reward == -1.0


def test_partial_correctness_never_positive():
    for pr in (0.1, 0.5, 0.9, 0.999):
        r = compute_reward(pr, speedup=1000, memory_ratio=1000)
        assert -1.0 < r.reward < 0.0


def test_baseline_correct_scores_point_three():
    r = compute_reward(1.0, speedup=1.0, memory_ratio=1.0, target_speedup=2.0)
    assert r.reward == pytest.approx(0.3)


def test_faster_and_lighter_scores_higher():
    base = compute_reward(1.0, 1.0, 1.0, 2.0).reward
    fast = compute_reward(1.0, 2.0, 2.0, 2.0).reward
    faster = compute_reward(1.0, 10.0, 10.0, 2.0).reward
    slow = compute_reward(1.0, 0.5, 0.5, 2.0).reward
    assert fast == pytest.approx(1.0)
    assert faster == pytest.approx(1.0)   # saturates, never exceeds 1
    assert base > slow
    assert 0.3 > slow > -1.0


def test_reward_monotonic_in_speedup():
    vals = [compute_reward(1.0, s, 1.0, 4.0).reward for s in (0.5, 1, 2, 4, 8)]
    assert vals == sorted(vals)
