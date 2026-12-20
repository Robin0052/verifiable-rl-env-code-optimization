"""Task catalogue.

Each task is fully self-describing and verifiable:
  * ``starter_code``  - correct but inefficient baseline (timed on the
    same machine, through the same evaluator, as every candidate).
  * ``reference_fn``  - trusted host-side oracle used to compute the
    expected output for held-out inputs. Never exposed to the agent
    other than through pass/fail feedback.
  * input generators  - deterministic given a seed. Correctness cases
    (small/edge) and benchmark cases (large) are generated separately;
    the seed used during evaluation is the episode's *holdout* seed,
    which differs from any seed an agent saw in earlier episodes, so
    hard-coding answers cannot generalise.
  * ``target_speedup`` - speedup over baseline at which the latency
    term of the reward saturates.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    language: str                     # "python" | "cpp" | "cuda"
    entry_point: str                  # python function name / n/a for cpp
    prompt: str                       # shown to the agent
    starter_code: str
    reference_fn: Callable | None = None
    reference_code: str = ""          # full-program reference (cpp/cuda)
    make_correctness_cases: Callable[[int], list] | None = None
    make_benchmark_cases: Callable[[int], list] = field(default=lambda seed: [])
    target_speedup: float = 2.0
    timeout_s: float = 20.0
    benchmark_repeats: int = 3
    max_code_chars: int = 20_000


# ------------------------------------------------------------------ #
# Trusted reference implementations (host side only)
# ------------------------------------------------------------------ #
def _ref_sum_evens(nums):
    return sum(x for x in nums if x % 2 == 0)


def _ref_dedup(items):
    return list(dict.fromkeys(items))


def _ref_top_k(words, k):
    from collections import Counter
    return [w for w, _ in sorted(Counter(words).items(),
                                  key=lambda kv: (-kv[1], kv[0]))[:k]]


def _ref_matrix_mul(a, b):
    return [[sum(a[i][x] * b[x][j] for x in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def _ref_moving_average(nums, window):
    if window <= 0 or window > len(nums):
        return []
    return [sum(nums[i:i + window]) / window
            for i in range(len(nums) - window + 1)]


def _ref_flatten(nested):
    return [x for sub in nested for x in sub]


# ------------------------------------------------------------------ #
# Case generators: args-tuples, JSON-serialisable
# ------------------------------------------------------------------ #
def _sum_evens_correct(s):
    r = random.Random(s)
    cases = [[], [0], [1, 2, 3, 4], [-4, -3, 0, 7, 8],
             [r.randint(-100, 100) for _ in range(50)],
             [r.randint(-1000, 1000) for _ in range(200)]]
    return [(x,) for x in cases]


def _bench_words(s, n, vocab):
    r = random.Random(s)
    return [f"w{r.randint(0, vocab - 1)}" for _ in range(n)]


def _bench_ints(s, n, lo, hi):
    r = random.Random(s)
    return [r.randint(lo, hi) for _ in range(n)]


def _dedup_correct(s):
    r = random.Random(s)
    vocab = [f"w{i}" for i in range(10)]
    return [([r.choice(vocab) for _ in range(r.randint(0, 120))],)
            for _ in range(6)] + [([],), (["a", "a", "b", "a"],)]


def _topk_correct(s):
    r = random.Random(s)
    vocab = [f"w{i}" for i in range(15)]
    out = []
    for _ in range(6):
        words = [r.choice(vocab) for _ in range(r.randint(0, 100))]
        out.append((words, r.randint(0, 10)))
    return out + [([], 3), (["b", "a", "b"], 2), (["x"], 5)]


def _matmul_correct(s):
    r = random.Random(s)
    def m(n, m_):
        return [[r.randint(-5, 5) for _ in range(m_)] for _ in range(n)]
    return [(m(3, 3), m(3, 3)), (m(4, 2), m(2, 5)), (m(1, 4), m(4, 1)),
            ([[2]], [[3]]), (m(6, 6), m(6, 6))]


def _matmul_bench(s):
    r = random.Random(s)
    n = 48
    return [([[r.randint(-9, 9) for _ in range(n)] for _ in range(n)],
             [[r.randint(-9, 9) for _ in range(n)] for _ in range(n)])]


def _movavg_correct(s):
    r = random.Random(s)
    out = [([1, 2, 3, 4], 2), ([], 3), ([5], 1), ([1, 2], 5),
           ([float(i) for i in range(20)], 5)]
    for _ in range(4):
        out.append(([r.uniform(-10, 10) for _ in range(60)], r.randint(1, 9)))
    return out


def _flatten_correct(s):
    r = random.Random(s)
    return [([],), ([[]],), ([[1], [2, 3], []],),
            ([[r.randint(-9, 9) for _ in range(r.randint(0, 8))]
              for _ in range(15)],)]


TASKS: dict[str, Task] = {}
def _add(t: Task): TASKS[t.id] = t


_add(Task(
    id="sum_evens", title="Sum of even numbers", language="python",
    entry_point="sum_evens",
    prompt=("Implement `def sum_evens(nums: list[int]) -> int:` returning the sum "
            "of all even numbers in `nums` (empty input -> 0; negatives allowed). "
            "Optimise for large inputs. No imports of os/sys/subprocess."),
    starter_code=(
        "def sum_evens(nums):\n"
        "    total = 0\n"
        "    for i in range(len(nums)):\n"
        "        if nums[i] % 2 == 0:\n"
        "            total = total + nums[i]\n"
        "    return total\n"),
    reference_fn=_ref_sum_evens,
    make_correctness_cases=lambda s: _sum_evens_correct(s),
    make_benchmark_cases=lambda s: [(_bench_ints(s, 300_000, -10**6, 10**6),)],
    target_speedup=2.0, benchmark_repeats=5))

_add(Task(
    id="dedup_preserve_order", title="De-duplicate preserving order", language="python",
    entry_point="dedup_preserve_order",
    prompt=("Implement `def dedup_preserve_order(items: list[str]) -> list[str]:` "
            "returning items with duplicates removed, first-occurrence order kept."),
    starter_code=(
        "def dedup_preserve_order(items):\n"
        "    result = []\n"
        "    for x in items:\n"
        "        if x not in result:\n"
        "            result.append(x)\n"
        "    return result\n"),
    reference_fn=_ref_dedup,
    make_correctness_cases=_dedup_correct,
    make_benchmark_cases=lambda s: [(_bench_words(s, 20_000, 1000),)],
    target_speedup=5.0, benchmark_repeats=3))

_add(Task(
    id="top_k_frequent", title="Top-k frequent words (count desc, word asc)",
    language="python", entry_point="top_k_frequent",
    prompt=("Implement `def top_k_frequent(words: list[str], k: int) -> list[str]:` "
            "returning the k most frequent words ordered by count descending, "
            "ties broken by word ascending. k=0 -> []; k > distinct -> all words."),
    starter_code=(
        "def top_k_frequent(words, k):\n"
        "    if k <= 0:\n"
        "        return []\n"
        "    counts = {}\n"
        "    for w in set(words):\n"
        "        counts[w] = words.count(w)\n"
        "    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
        "    return [w for w, c in ordered[:k]]\n"),
    reference_fn=_ref_top_k,
    make_correctness_cases=_topk_correct,
    make_benchmark_cases=lambda s: [(_bench_words(s, 20_000, 800), 25)],
    target_speedup=5.0, benchmark_repeats=3))

_add(Task(
    id="matrix_multiply", title="Integer matrix multiplication", language="python",
    entry_point="matrix_multiply",
    prompt=("Implement `def matrix_multiply(a, b) -> list[list[int]]:` returning "
            "a @ b for non-empty rectangular integer matrices with len(a[0])==len(b)."),
    starter_code=(
        "def matrix_multiply(a, b):\n"
        "    n, m, p = len(a), len(b), len(b[0])\n"
        "    result = [[0] * p for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        for j in range(p):\n"
        "            total = 0\n"
        "            for kk in range(m):\n"
        "                total += a[i][kk] * b[kk][j]\n"
        "            result[i][j] = total\n"
        "    return result\n"),
    reference_fn=_ref_matrix_mul,
    make_correctness_cases=_matmul_correct,
    make_benchmark_cases=_matmul_bench,
    # Pure-Python matmul tops out near ~1.2x over the i,j,k starter here;
    # the target is set to an achievable-but-nontrivial value, and the
    # reward still distinguishes slower submissions.
    target_speedup=1.5, benchmark_repeats=5))

_add(Task(
    id="moving_average", title="Moving average (sliding window)", language="python",
    entry_point="moving_average",
    prompt=("Implement `def moving_average(nums: list[float], window: int) -> list[float]:` "
            "returning the mean of every contiguous window of length `window`; "
            "window<=0 or window>len(nums) -> []."),
    starter_code=(
        "def moving_average(nums, window):\n"
        "    if window <= 0 or window > len(nums):\n"
        "        return []\n"
        "    result = []\n"
        "    for i in range(len(nums) - window + 1):\n"
        "        result.append(sum(nums[i:i + window]) / window)\n"
        "    return result\n"),
    reference_fn=_ref_moving_average,
    make_correctness_cases=_movavg_correct,
    make_benchmark_cases=lambda s: [([random.Random(s).uniform(-100, 100)
                                       for _ in range(8_000)], 200)],
    target_speedup=5.0, benchmark_repeats=3))

_add(Task(
    id="flatten_nested", title="Flatten nested lists", language="python",
    entry_point="flatten_nested",
    prompt=("Implement `def flatten_nested(nested: list[list[int]]) -> list[int]:` "
            "returning all elements of the sublists concatenated in order."),
    starter_code=(
        "def flatten_nested(nested):\n"
        "    result = []\n"
        "    for sub in nested:\n"
        "        for x in sub:\n"
        "            result = result + [x]\n"
        "    return result\n"),
    reference_fn=_ref_flatten,
    make_correctness_cases=_flatten_correct,
    make_benchmark_cases=lambda s: [([[random.Random(s + i).randint(0, 100)
                                        for _ in range(20)] for i in range(400)],)],
    target_speedup=5.0, benchmark_repeats=3))


def get_task(task_id: str) -> Task:
    try:
        return TASKS[task_id]
    except KeyError:
        raise KeyError(f"unknown task {task_id!r}; known: {sorted(TASKS)}") from None


def all_tasks() -> list[Task]:
    return list(TASKS.values())
