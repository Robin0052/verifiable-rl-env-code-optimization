"""Untrusted-code evaluator.

Trust boundary: expected outputs are computed on the *host* by the
task's trusted ``reference_fn``. Candidate code only ever runs in a
child subprocess (``sys.executable`` worker) with a hard wall-clock
timeout; the host never imports or execs candidate code.

Verification pipeline for a Python submission:
  1. AST guard (allow-list imports, no dunder access, no exec/eval/
     open/__import__/getattr/...). Rejection => status="forbidden".
  2. Correctness worker: calls the entry point on every held-out case
     (deep-copied through JSON) and returns the outputs.
  3. Benchmark worker run: warmup + repeats with ``perf_counter``
     captured *before* the candidate is exec'd, plus ``tracemalloc``
     peak Python allocation. The baseline (starter code) is measured
     through exactly the same path and cached per (task, seed).
  4. Reward from ``reward.compute_reward`` — correctness gates speed.

On POSIX the worker additionally gets RLIMIT_CPU / RLIMIT_AS via
preexec_fn. On Windows those are unavailable; the wall-clock timeout
is the hard bound (documented limitation, not hidden).

C++/CUDA submissions are full programs in a stdin->stdout protocol,
compiled with -O2/-O3 and timed by the host across repeated runs.
If no compiler is present they return status="skipped" — never a
fabricated score.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

from .reward import compute_reward
from .tasks import Task

ALLOWED_IMPORTS = {
    "math", "collections", "itertools", "heapq", "functools", "typing",
    "re", "string", "statistics", "bisect", "array", "operator",
}
FORBIDDEN_NAMES = {
    "eval", "exec", "open", "compile", "__import__", "input", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
    "exit", "quit", "help",
}


def ast_check(code: str, max_chars: int = 20_000) -> list[str]:
    """Return a list of violations (empty == allowed)."""
    if len(code) > max_chars:
        return [f"code too large: {len(code)} > {max_chars} chars"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"forbidden import: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"forbidden import-from: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                problems.append(f"forbidden name: {node.id}")
            if node.id.startswith("__"):
                problems.append(f"dunder access forbidden: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                problems.append(f"dunder attribute forbidden: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # cheap tripwire against smuggling code through strings
            if "__import__" in node.value or "eval(" in node.value:
                problems.append("suspicious string literal")
    return problems


@dataclass
class EvalResult:
    task_id: str
    status: str                    # ok|forbidden|error|timeout|skipped
    reward: float = -1.0
    pass_rate: float = 0.0
    passed: int = 0
    total: int = 0
    errors: list[str] = field(default_factory=list)
    median_time_s: float | None = None
    min_time_s: float | None = None
    peak_memory_bytes: int | None = None
    baseline_median_time_s: float | None = None
    baseline_peak_memory_bytes: int | None = None
    speedup: float | None = None
    memory_ratio: float | None = None
    code_sha256: str = ""
    wall_time_s: float = 0.0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def _close(expected, got, tol=1e-6) -> bool:
    if isinstance(expected, float) or isinstance(got, float):
        try:
            return math.isclose(float(expected), float(got),
                                rel_tol=tol, abs_tol=tol)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, (list, tuple)) and isinstance(got, (list, tuple)):
        return len(expected) == len(got) and all(
            _close(e, g, tol) for e, g in zip(expected, got))
    return expected == got


# ------------------------------------------------------------------ #
# Python worker (runs candidate code; contains no expected answers)
# ------------------------------------------------------------------ #
_WORKER = r'''
import copy, json, sys, time, tracemalloc, statistics

_perf_counter = time.perf_counter           # captured pre-exec
_start = tracemalloc.start
_get_peak = lambda: tracemalloc.get_traced_memory()[1]

def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    namespace = {}
    try:
        code = open(spec["code_path"], encoding="utf-8").read()
        exec(compile(code, "<candidate>", "exec"), namespace)
        fn = namespace[spec["entry"]]
    except Exception as e:                     # noqa: BLE001 - reported, not raised
        print("RESULT_JSON:" + json.dumps(
            {"status": "load_error", "error": f"{type(e).__name__}: {e}"}))
        return
    results, errors = [], []
    for args in spec["correctness_cases"]:
        try:
            out = fn(*copy.deepcopy(args))
            json.dumps(out)                    # must be serialisable
            results.append(out); errors.append(None)
        except Exception as e:                 # noqa: BLE001
            results.append(None); errors.append(f"{type(e).__name__}: {e}"[:300])
    times, peak = [], 0
    if spec["benchmark_cases"]:
        # Timing pass: untraced (tracemalloc would dominate the signal),
        # args deep-copied *outside* the timed region.
        for args in spec["benchmark_cases"]:
            for _ in range(spec.get("warmup", 1)):
                fn(*copy.deepcopy(args))
            for _ in range(spec["repeats"]):
                call_args = copy.deepcopy(args)
                t0 = _perf_counter()
                fn(*call_args)
                times.append(_perf_counter() - t0)
        # Memory pass: one traced run per case.
        _start()
        for args in spec["benchmark_cases"]:
            fn(*copy.deepcopy(args))
        peak = _get_peak()
        tracemalloc.stop()
    payload = {"status": "ok", "results": results, "errors": errors,
               "times": times, "peak": peak}
    print("RESULT_JSON:" + json.dumps(payload))

main()
'''


def _posix_limits():
    import resource
    def preexec():  # POSIX only; guarded by caller
        resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
        except (ValueError, OSError):
            pass
    return preexec


def _run_python_worker(task: Task, code: str, correct_cases, bench_cases,
                       bench_seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="verifiable_") as td:
        code_path = os.path.join(td, "candidate.py")
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code)
        spec = {"code_path": code_path, "entry": task.entry_point,
                "correctness_cases": correct_cases,
                "benchmark_cases": bench_cases,
                "repeats": task.benchmark_repeats, "warmup": 1,
                "seed": bench_seed}
        spec_path = os.path.join(td, "spec.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec, f)
        worker_path = os.path.join(td, "worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(_WORKER)
        kwargs = dict(capture_output=True, text=True, timeout=task.timeout_s + 10)
        if os.name == "posix":
            kwargs["preexec_fn"] = _posix_limits()
        proc = subprocess.run([sys.executable, "-I", worker_path, spec_path], **kwargs)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"worker produced no result (rc={proc.returncode}); "
                       f"stderr tail: {proc.stderr[-800:]!r}")


_baseline_cache: dict = {}


def _measure_baseline(task: Task, bench_seed: int):
    key = (task.id, task.language, bench_seed, task.benchmark_repeats)
    if key in _baseline_cache:
        return _baseline_cache[key]
    if task.language == "python":
        bench = task.make_benchmark_cases(bench_seed)
        out = _run_python_worker(task, task.starter_code, [], bench, bench_seed)
        times = out["times"]
        res = (statistics.median(times), out["peak"] or None)
    else:  # cpp / cuda handled by host-side runner
        from .cpp_evaluator import measure_cpp_baseline
        res = measure_cpp_baseline(task, bench_seed)
    _baseline_cache[key] = res
    return res


def evaluate_python(task: Task, code: str, seed: int = 0,
                    bench_seed: int | None = None) -> EvalResult:
    t_start = time.perf_counter()
    bench_seed = seed if bench_seed is None else bench_seed
    result = EvalResult(
        task_id=task.id, status="ok",
        code_sha256=hashlib.sha256(code.encode()).hexdigest())
    violations = ast_check(code, task.max_code_chars)
    if violations:
        result.status = ("error" if violations[0].startswith("SyntaxError")
                         else "forbidden")
        result.errors = violations[:5]
        result.wall_time_s = time.perf_counter() - t_start
        return result
    correct_cases = task.make_correctness_cases(seed)
    bench_cases = task.make_benchmark_cases(bench_seed)
    # Expected outputs: trusted host reference on fresh deep copies.
    expected = [task.reference_fn(*copy.deepcopy(args)) for args in correct_cases]
    try:
        out = _run_python_worker(task, code, correct_cases, bench_cases, bench_seed)
    except subprocess.TimeoutExpired:
        result.status = "timeout"
        result.errors = [f"exceeded {task.timeout_s + 10}s wall-clock limit"]
        result.wall_time_s = time.perf_counter() - t_start
        return result
    except Exception as e:  # noqa: BLE001
        result.status = "error"
        result.errors = [str(e)]
        result.wall_time_s = time.perf_counter() - t_start
        return result
    if out["status"] != "ok":
        result.status = "error"
        result.errors = [out.get("error", "load error")]
        result.wall_time_s = time.perf_counter() - t_start
        return result

    result.total = len(correct_cases)
    for i, (exp, got, err) in enumerate(zip(expected, out["results"], out["errors"])):
        if err is not None:
            if len(result.errors) < 5:
                result.errors.append(f"case {i}: raised {err}")
        elif _close(exp, got):
            result.passed += 1
        elif len(result.errors) < 5:
            result.errors.append(f"case {i}: expected {exp!r:.200} got {got!r:.200}")
    result.pass_rate = result.passed / result.total if result.total else 0.0

    if out["times"]:
        result.median_time_s = statistics.median(out["times"])
        result.min_time_s = min(out["times"])
        result.peak_memory_bytes = out["peak"] or None
    try:
        base_t, base_m = _measure_baseline(task, bench_seed)
    except Exception as e:  # noqa: BLE001 - baseline failure != candidate failure
        base_t, base_m = None, None
        result.errors.append(f"baseline measurement failed: {e}")
    result.baseline_median_time_s = base_t
    result.baseline_peak_memory_bytes = base_m
    if base_t and result.median_time_s:
        result.speedup = base_t / result.median_time_s
    if base_m and result.peak_memory_bytes:
        result.memory_ratio = base_m / max(result.peak_memory_bytes, 1)

    result.reward = compute_reward(result.pass_rate, result.speedup,
                                   result.memory_ratio,
                                   task.target_speedup).reward
    result.wall_time_s = time.perf_counter() - t_start
    return result


def evaluate(task: Task, code: str, seed: int = 0,
             bench_seed: int | None = None) -> EvalResult:
    """Dispatch by task language."""
    if task.language == "python":
        return evaluate_python(task, code, seed=seed, bench_seed=bench_seed)
    from .cpp_evaluator import evaluate_compiled
    return evaluate_compiled(task, code, seed=seed, bench_seed=bench_seed)
