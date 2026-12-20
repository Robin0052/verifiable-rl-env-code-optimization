"""C++/CUDA: verified when a compiler exists, honestly skipped otherwise."""
import shutil

import pytest

from verifiable_env import cpp_tasks  # noqa: F401
from verifiable_env.evaluator import evaluate
from verifiable_env.tasks import get_task


@pytest.mark.skipif(shutil.which("g++") is None and shutil.which("clang++") is None,
                    reason="no C++ compiler on PATH")
def test_cpp_dedup_starter_passes():
    task = get_task("cpp_dedup_preserve_order")
    r = evaluate(task, task.starter_code, seed=2)
    assert r.status == "ok" and r.pass_rate == 1.0, r.errors


def test_cuda_skips_cleanly_without_nvcc():
    if shutil.which("nvcc"):
        pytest.skip("nvcc present; CUDA path would compile for real")
    task = get_task("cuda_vector_add")
    r = evaluate(task, task.starter_code, seed=2)
    assert r.status == "skipped"
    assert r.errors and "compiler" in r.errors[0]


def test_cuda_skips_when_nvcc_present_but_no_gpu(monkeypatch):
    import verifiable_env.cpp_evaluator as ce
    real_which = shutil.which
    monkeypatch.setattr(ce, "_find_compiler",
                        lambda lang: ("fake-nvcc", ["-O3"]))
    monkeypatch.setattr(shutil, "which",
                        lambda name: None if name == "nvidia-smi" else real_which(name))
    task = get_task("cuda_vector_add")
    r = evaluate(task, task.starter_code, seed=2)
    assert r.status == "skipped"
    assert "no NVIDIA GPU" in r.errors[0]
