# Verifiable RL Environment for Code Optimization

A benchmark environment where an agent **iteratively submits code** and is
graded *strictly* on two axes at once:

1. **Functional correctness** — pass rate on held-out unit tests whose
   expected outputs come from a trusted reference implementation, on
   inputs generated from a per-episode holdout seed the agent never sees.
2. **Execution performance** — median latency and peak memory measured in a
   subprocess, compared against the task's starter-code baseline measured
   through the exact same path on the same machine.

The central invariant: **no positive reward without a 100% pass rate.**
Speed can never compensate for a wrong answer.

Stdlib-only core (Python ≥ 3.9). Optional Gymnasium wrapper. No network,
no GPU, and no compiler required for the Python tasks.

## Quickstart

```bash
pip install -e .            # or just run from the repo root
python -m verifiable_env list
python -m verifiable_env.cli benchmark --solutions examples/solutions --out results/benchmark.json
python scripts/demo_rollout.py --task dedup_preserve_order
python -m pytest -q
```

## RL usage

```python
from verifiable_env import CodeOptimizationEnv

env = CodeOptimizationEnv(task_id="dedup_preserve_order", max_steps=5)
obs, info = env.reset(seed=0)                 # deterministic per seed
obs, reward, terminated, truncated, info = env.step({"code": candidate_code})
print(info["feedback"])   # pass_rate, speedup, memory_ratio, errors, ...
```

`reset(seed)` picks the task (or use `task_id=`) and derives hidden
holdout seeds for correctness/benchmark inputs — different every episode,
so memorised answers don't generalise. `terminated` fires early at
reward ≥ 0.9 with a perfect pass rate; `truncated` at the step budget.
`env.gymnasium_env()` returns a real `gymnasium.Env` (Text spaces) when
Gymnasium is installed.

## Reward (verifiable by construction, `verifiable_env/reward.py`)

| Submission | Reward |
|---|---|
| 0% tests pass | −1.0 |
| partial pass rate *p* | −1 + 0.5·p  (always < −0.5) |
| 100% pass, baseline speed/memory | 0.3 |
| 100% pass, ≥ target speedup, ≥ 2× less memory | 1.0 |
| 100% pass but slower/heavier than baseline | < 0.3 (down to −0.4) |

For a fully correct submission:
`reward = 0.3 + 0.7 · (0.8·latency_norm + 0.2·memory_norm)` where
`latency_norm = clamp(log(speedup)/log(target_speedup), −1, 1)` and
`memory_norm = clamp(log(memory_ratio)/log 2, −1, 1)`.
Every `EvalResult` carries the full breakdown inputs (hash of the code,
times, peak bytes, ratios), so any reward can be re-derived by hand.

## How verification works (`verifiable_env/evaluator.py`)

```
candidate code ─► AST guard ─► subprocess worker ─► host-side comparison
                   │                │                     │
        allow-list imports,   correctness cases     trusted reference_fn
        no dunder/eval/open   timing (median of     (expected outputs,
        exec/getattr/...      repeats, untraced)     float-tolerant)
                              memory (tracemalloc   reward from
                              peak, separate pass)  reward.py only
```

- Expected outputs are computed **on the host** by the task's trusted
  `reference_fn`; candidate code never runs in the host process and
  never sees expected outputs.
- The worker captures `perf_counter` *before* exec'ing the candidate,
  deep-copies inputs outside the timed region, and times an untraced
  pass separately from the `tracemalloc` memory pass (profiling would
  otherwise dominate the timing signal).
- Baseline timing uses the identical worker path and is cached per
  (task, seed) — speedups are same-machine ratios, never absolute claims.
- Hard wall-clock timeout per evaluation; POSIX workers also get
  `RLIMIT_CPU`/`RLIMIT_AS` (see Limitations).

## Tasks

| ID | Language | Target speedup | What to discover |
|---|---|---:|---|
| `sum_evens` | Python | 2.0× | generator + `sum` over index loop |
| `dedup_preserve_order` | Python | 5.0× | O(n²) scan → `dict.fromkeys` |
| `top_k_frequent` | Python | 5.0× | per-word `list.count` → `Counter` (ties: count desc, word asc) |
| `matrix_multiply` | Python | 1.5× | i,j,k → transposed columns + `map(mul)` (pure-Python ceiling ≈1.2×) |
| `moving_average` | Python | 5.0× | re-slicing sums → sliding window |
| `flatten_nested` | Python | 5.0× | repeated concatenation → `extend` |
| `cpp_dedup_preserve_order`, `cpp_sum_evens` | C++17 | 5.0× / 1.5× | full-program stdin→stdout, compiled `-O2` |
| `cuda_vector_add` | CUDA | 2.0× | compiled with `nvcc -O3` when available |

Optimised reference solutions live in `examples/solutions/`.

## C++ / CUDA status (honest)

`verifiable_env/cpp_evaluator.py` compiles candidate, starter, and a
reference program with identical flags, compares stdout tokens against
the reference program, and times repeated host-side runs. Where no
compiler exists it returns `status="skipped"` with the reason — never a
fabricated score (skipped tasks are excluded from `mean_reward`).
The C++ path is live-verified on the development machine with
MinGW-w64 g++ 16.2.0 (WinLibs, installed per-user at
`%LOCALAPPDATA%\Programs\mingw64`, `bin` on the user PATH — any
`g++`/`clang++` on PATH works): `cpp_dedup_preserve_order` example
scores 5/5 at ~4.6×, `cpp_sum_evens` 4/4 at ~6.6×. Full suite with a
compiler present: **23 passed**. Without one, the C++ test skips
cleanly. CUDA remains unverified end-to-end on the development
machine for a hardware reason, verified by inspection: its GPUs are
Intel HD 5500 + AMD Radeon R5 M330 (no NVIDIA device, no
`nvidia-smi`), and the Windows `nvidia-cuda-nvcc` pip wheel ships
only `ptxas` — no `nvcc` frontend — so even a compile-only check
isn't available via pip (the full toolkit needs an admin install).
Accordingly `cuda_vector_add` reports `skipped`; if `nvcc` is
present but no GPU/driver is detected, the evaluator also returns
`skipped` rather than a spurious runtime-error score. It will
compile and run the same way wherever `nvcc` + a GPU exist.
C++ memory is reported only on POSIX (Windows: neutral term).

## Limitations & threat model

- The subprocess + AST guard is a *benchmark* sandbox, not a security
  boundary for hostile multi-tenant code — run untrusted agents in a
  container/VM. On Windows there are no `rlimit`s; the wall-clock
  timeout is the hard bound. Memory is Python allocations
  (`tracemalloc`), not RSS, except POSIX C++ child peak.
- Absolute timings vary by machine/load; only same-run speedups are
  meaningful. Fast tasks (<1 ms) have noisier ratios.
- Float outputs are compared with rel/abs tolerance 1e-6.

## Extending with a new task

Add a `Task` in `verifiable_env/tasks.py`: prompt, inefficient-but-correct
`starter_code`, trusted `reference_fn`, seeded correctness/benchmark case
generators, and a realistic `target_speedup`. The evaluator, reward, env,
and CLI need no changes; a solution file named `<task_id>.py` in the
solutions dir is picked up by `benchmark` automatically.

## Layout

```
verifiable_env/  tasks.py · cpp_tasks.py · evaluator.py · cpp_evaluator.py
                 reward.py · environment.py · cli.py
examples/solutions/   optimised solutions per task
scripts/demo_rollout.py
tests/                reward invariants · evaluator · env · compiled-skip
results/benchmark.json  last full benchmark run (regenerate with the CLI)
```
