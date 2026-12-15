"""Prepare the shared reference cache once, serially, so RL runs can reuse it.

Reference preparation is the only part of the reward pipeline that needs a GPU for
every task, and running it concurrently with a policy on the same device causes
out-of-memory failures. Doing it once up front keeps the training loop clean.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from kernel_training.rl.reward import KernelBenchReward
from kernel_training.rl.tasks import load_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="cpu avoids GPU contention; cuda is much faster")
    args = ap.parse_args()

    tasks = []
    seen = set()
    for path in args.data:
        for task in load_tasks(path):
            if task["name"] not in seen:
                seen.add(task["name"])
                tasks.append(task)

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    log(f"preparing {len(tasks)} references into {args.ref_dir}")
    reward = KernelBenchReward(Path(args.ref_dir) / "work", timeout=args.timeout,
                               workers=args.workers, ref_dir=args.ref_dir,
                               ref_device=args.device)
    reward.prepare(tasks, log=log)
    ok = sum(1 for t in tasks if reward.reference_ok(t["name"]))
    log(f"done: {ok}/{len(tasks)} usable")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
