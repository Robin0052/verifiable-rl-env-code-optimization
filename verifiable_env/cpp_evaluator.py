"""Compiled-language (C++/CUDA) evaluator.

Candidates are complete programs speaking a stdin -> stdout protocol
(per task). The host compiles candidate *and* reference with the same
flags, feeds identical generated inputs, compares stdout tokens to the
reference program's output, and times repeated host-side runs (median
wall-clock). Peak memory is reported only where the OS exposes it
(POSIX ``getrusage``); elsewhere it is ``None`` and the reward's memory
term is neutral. Missing compilers yield status="skipped", never a
fabricated measurement.
"""
from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import tempfile
import time

from .evaluator import EvalResult
from .reward import compute_reward

_COMPILERS = {"cpp": ("g++", ["-O2", "-std=c++17"]),
              "cuda": ("nvcc", ["-O3"])}


def _find_compiler(language: str):
    name, flags = _COMPILERS[language]
    path = shutil.which(name) or (shutil.which("clang++") if language == "cpp" else None)
    return (path, flags) if path else (None, flags)


def _compile(src: str, language: str, td: str, stem: str):
    compiler, flags = _find_compiler(language)
    if not compiler:
        return None, f"no compiler available for {language} (looked for {compiler})"
    src_path = os.path.join(td, stem + (".cu" if language == "cuda" else ".cpp"))
    exe = os.path.join(td, stem + (".exe" if os.name == "nt" else ""))
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(src)
    try:
        p = subprocess.run([compiler, *flags, "-o", exe, src_path],
                           capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None, "compilation timed out after 60s"
    if p.returncode != 0:
        return None, f"compile error: {p.stderr[-600:]}"
    return exe, None


def _run_exe(exe: str, inp: str, timeout_s: float):
    t0 = time.perf_counter()
    p = subprocess.run([exe], input=inp, capture_output=True, text=True,
                       timeout=timeout_s)
    return p.stdout, time.perf_counter() - t0


def _peak_children_kb() -> int | None:
    if os.name != "posix":
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss


def _eval_compiled(task, code, seed, bench_seed):
    bench_seed = seed if bench_seed is None else bench_seed
    result = EvalResult(task_id=task.id, status="ok")
    compiler, _ = _find_compiler(task.language)
    if not compiler:
        result.status = "skipped"
        result.errors = [f"no {task.language} compiler on PATH; cannot verify"]
        result.reward = 0.0  # excluded from aggregates by callers
        return result
    if task.language == "cuda" and shutil.which("nvidia-smi") is None:
        # nvcc can exist (e.g. pip wheels ship ptxas only) on machines with
        # no NVIDIA GPU/driver — compiling would succeed but execution
        # cannot. Report skipped, never a spurious runtime error score.
        result.status = "skipped"
        result.errors = ["nvcc present but no NVIDIA GPU/driver detected "
                         "(nvidia-smi not found); cannot execute CUDA"]
        result.reward = 0.0
        return result
    with tempfile.TemporaryDirectory(prefix="verifiable_cpp_") as td:
        cand_exe, err = _compile(code, task.language, td, "candidate")
        if err:
            result.status = "error"; result.errors = [err]; return result
        ref_exe, err = _compile(task.reference_code, task.language, td, "reference")
        if err:
            result.status = "error"; result.errors = [f"reference failed: {err}"]
            return result
        base_exe, err = _compile(task.starter_code, task.language, td, "baseline")
        if err:
            result.status = "error"; result.errors = [f"baseline failed: {err}"]
            return result

        cases = task.make_correctness_cases(seed)
        result.total = len(cases)
        for i, inp in enumerate(cases):
            try:
                got, _ = _run_exe(cand_exe, inp, task.timeout_s)
                exp, _ = _run_exe(ref_exe, inp, task.timeout_s)
            except subprocess.TimeoutExpired:
                result.errors.append(f"case {i}: timeout"); continue
            if got.split() == exp.split():
                result.passed += 1
            elif len(result.errors) < 5:
                result.errors.append(
                    f"case {i}: token mismatch (expected {exp.split()[:8]}..., "
                    f"got {got.split()[:8]}...)")
        result.pass_rate = result.passed / result.total if result.total else 0.0

        bench_inputs = task.make_benchmark_cases(bench_seed)
        def time_runs(exe):
            ts = []
            for inp in bench_inputs:
                _run_exe(exe, inp, task.timeout_s)  # warmup
                for _ in range(task.benchmark_repeats):
                    _, dt = _run_exe(exe, inp, task.timeout_s)
                    ts.append(dt)
            return ts
        try:
            cand_times = time_runs(cand_exe)
        except subprocess.TimeoutExpired:
            result.status = "timeout"; result.errors.append("benchmark timeout")
            return result
        base_times = time_runs(base_exe)
        result.median_time_s = statistics.median(cand_times)
        result.min_time_s = min(cand_times)
        result.baseline_median_time_s = statistics.median(base_times)
        if result.baseline_median_time_s and result.median_time_s:
            result.speedup = result.baseline_median_time_s / result.median_time_s
        kb = _peak_children_kb()
        if kb:
            result.peak_memory_bytes = kb * 1024
    result.reward = compute_reward(result.pass_rate, result.speedup,
                                   result.memory_ratio,
                                   task.target_speedup).reward
    return result


def measure_cpp_baseline(task, bench_seed):  # used only if evaluator asks
    return None, None


def evaluate_compiled(task, code, seed=0, bench_seed=None) -> EvalResult:
    return _eval_compiled(task, code, seed, bench_seed)
