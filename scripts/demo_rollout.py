"""Scripted-agent rollout: starter -> feedback -> optimized example.

Run:  python scripts/demo_rollout.py [--task dedup_preserve_order] [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verifiable_env import CodeOptimizationEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="dedup_preserve_order")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=3)
    args = ap.parse_args()

    env = CodeOptimizationEnv(task_id=args.task, max_steps=args.max_steps)
    obs, _info = env.reset(seed=args.seed)
    print(f"task: {obs['task_id']}  target_speedup={obs['target_speedup']}x\n{obs['prompt']}\n")

    submissions = [("starter (baseline)", obs["starter_code"])]
    sol = Path(__file__).resolve().parents[1] / "examples" / "solutions" / f"{args.task}.py"
    if sol.exists():
        submissions.append(("optimised example", sol.read_text(encoding="utf-8")))
    submissions.append(("deliberately wrong (gate check)",
                        obs["starter_code"].replace("return result", "return result[::-1]")
                        if "return result" in obs["starter_code"] else "def f():\n    pass\n"))

    for label, code in submissions:
        obs, reward, terminated, truncated, info = env.step({"code": code})
        fb = info["feedback"]
        print(f"{label:34s} reward={reward:+.3f} pass={fb['passed']}/{fb['total']} "
              f"speedup={fb['speedup']} status={fb['status']} errors={fb['errors'][:1]}")
        if terminated or truncated:
            break
    print(f"\n{env.render()}")


if __name__ == "__main__":
    main()
