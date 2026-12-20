from pathlib import Path

import pytest

from verifiable_env.evaluator import ast_check, evaluate
from verifiable_env.tasks import TASKS, get_task

SOL = Path(__file__).resolve().parents[1] / "examples" / "solutions"


def test_ast_guard_blocks_escape_hatches():
    assert ast_check("import os\nos.system('x')")
    assert ast_check("def f():\n    return eval('1')")
    assert ast_check("def f():\n    return ().__class__")
    assert ast_check("def f(xs):\n    return open('x').read()")
    assert ast_check("from subprocess import run")


def test_ast_guard_allows_normal_solution():
    assert ast_check("from collections import Counter\n"
                     "def f(xs):\n    return Counter(xs)\n") == []


@pytest.mark.parametrize("task_id", sorted(
    t.id for t in TASKS.values() if t.language == "python"))
def test_starter_is_correct(task_id):
    task = get_task(task_id)
    r = evaluate(task, task.starter_code, seed=123)
    assert r.status == "ok", r.errors
    assert r.pass_rate == 1.0, r.errors
    # Self-comparison should land near the 0.3 baseline point, but timing
    # noise between the candidate and baseline worker processes (small
    # medians, shared machine) makes a tight upper bound flaky — e.g.
    # matrix_multiply has target_speedup=1.5, so a noisy 1.4x self-speedup
    # legitimately scores ~0.76. Assert only sanity bounds here; the exact
    # reward formula is pinned deterministically in test_reward.py.
    assert 0.0 < r.reward <= 1.0, (r.speedup, r.memory_ratio)
    assert r.speedup is None or 0.2 < r.speedup < 5.0, r.speedup


def test_optimised_dedup_beats_starter(task_id="dedup_preserve_order"):
    task = get_task(task_id)
    code = (SOL / f"{task_id}.py").read_text(encoding="utf-8")
    r = evaluate(task, code, seed=7)
    assert r.pass_rate == 1.0, r.errors
    assert r.speedup > 2.0, r.speedup
    assert r.reward > 0.5


def test_wrong_answer_gets_no_positive_reward():
    task = get_task("dedup_preserve_order")
    wrong = "def dedup_preserve_order(items):\n    return sorted(set(items))\n"
    r = evaluate(task, wrong, seed=3)
    assert r.pass_rate < 1.0
    assert r.reward < 0.0


def test_syntax_error_is_error_status():
    r = evaluate(get_task("sum_evens"), "def sum_evens(:\n", seed=1)
    assert r.status == "error" and r.reward == -1.0


def test_forbidden_import_rejected_without_execution():
    code = "import os\n\ndef sum_evens(nums):\n    return os.getpid()\n"
    r = evaluate(get_task("sum_evens"), code, seed=1)
    assert r.status == "forbidden" and r.reward == -1.0
