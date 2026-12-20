"""CLI: list tasks, evaluate one file, or benchmark a solutions dir."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import cpp_tasks  # noqa: F401  (registers compiled tasks)
from .evaluator import evaluate
from .tasks import TASKS, get_task


def _fmt(r) -> str:
    sp = f"{r.speedup:.2f}x" if r.speedup else "-"
    return (f"{r.task_id:28s} status={r.status:9s} pass={r.passed}/{r.total} "
            f"reward={r.reward:+.3f} speedup={sp} "
            f"time={r.median_time_s} mem={r.peak_memory_bytes} "
            f"errors={r.errors[:1]}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="verifiable-env")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list tasks")
    ev = sub.add_parser("evaluate", help="evaluate one solution file")
    ev.add_argument("--task", required=True)
    ev.add_argument("--file", required=True)
    ev.add_argument("--seed", type=int, default=0)
    bm = sub.add_parser("benchmark", help="evaluate every task against a solutions dir")
    bm.add_argument("--solutions", default="examples/solutions")
    bm.add_argument("--out", default="results/benchmark.json")
    bm.add_argument("--seed", type=int, default=0)
    bm.add_argument("--include-cpp", action="store_true",
                    help="also run C++/CUDA tasks (skipped if no compiler)")
    bm.add_argument("--task", default=None, help="only this task")
    args = p.parse_args(argv)

    if args.cmd == "list":
        for t in TASKS.values():
            print(f"{t.id:30s} {t.language:7s} target={t.target_speedup}x  {t.title}")
        return 0

    if args.cmd == "evaluate":
        task = get_task(args.task)
        code = Path(args.file).read_text(encoding="utf-8")
        r = evaluate(task, code, seed=args.seed)
        print(_fmt(r))
        return 0 if r.status == "ok" and r.pass_rate == 1.0 else 1

    if args.cmd == "benchmark":
        tasks = [get_task(args.task)] if args.task else [
            t for t in TASKS.values()
            if args.include_cpp or t.language == "python"]
        rows, rewards = [], []
        for task in tasks:
            sol = Path(args.solutions) / f"{task.id}.py"
            if task.language != "python":
                sol = sol.with_suffix(".cpp" if task.language == "cpp" else ".cu")
            label = sol.name if sol.exists() else "<starter baseline>"
            code = sol.read_text(encoding="utf-8") if sol.exists() else task.starter_code
            r = evaluate(task, code, seed=args.seed)
            print(f"{label:35s} " + _fmt(r))
            rows.append({"solution": str(sol), **r.to_dict()})
            if r.status != "skipped":
                rewards.append(r.reward)
        summary = {"seed": args.seed, "n_tasks": len(rows),
                   "mean_reward": sum(rewards) / len(rewards) if rewards else None,
                   "results": rows}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nmean_reward={summary['mean_reward']}  -> {out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
