"""RL over CUDA kernels: GRPO with a compile-and-run reward.

Two configurations are supported, which is the comparison the experiment needs:

    --init base                 RL from the base model
    --init sft --adapter DIR    RL from an SFT adapter

Evaluation uses the same reward machinery as training but with greedy decoding and
``n=1``, so the reported numbers are directly comparable to the SFT-only runs.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from .grpo import GRPO, RFT
from .reward import KernelBenchReward
from .rollout import Policy
from .tasks import load_tasks as _load_tasks

SYSTEM = ("You are an expert in writing fast, correct CUDA kernels. Answer with a "
          "single Python code block and no explanation.")

PROMPT = """Optimize the following model:

```python
{code}
```

Write a complete Python file that defines a `ModelNew` class with the same behavior but faster. The constructor must accept the same arguments as `Model.__init__`, and `forward` must accept the same arguments as `Model.forward`.

If you use a custom CUDA kernel, load it with exactly this signature:

```python
import torch.utils.cpp_extension
mod = torch.utils.cpp_extension.load_inline(
    name="unique_module_name",
    cpp_sources="torch::Tensor run(torch::Tensor x);",
    cuda_sources="<your .cu code with the kernel and the run() binding>",
    functions=["run"],
    extra_cuda_cflags=["-O3"],
)
```

`load_inline` accepts `cpp_sources` and `cuda_sources`, not `sources`. Return only the Python code, no explanation.
"""


def load_tasks(path):
    return _load_tasks(path, shrink=True)


def evaluate(policy, reward, tasks, max_new_tokens, log=print):
    usable = [t for t in tasks if reward.reference_ok(t["name"])]
    if not usable:
        return {"total": 0, "correct": 0, "correct_rate": 0.0, "median_ms": 0.0}
    prompts = [policy.chat(SYSTEM, PROMPT.format(code=t["code"])) for t in usable]
    samples = policy.generate(prompts, n=1, max_new_tokens=max_new_tokens,
                              temperature=0.0)
    results = reward.score_batch([(t, s["code"]) for t, s in zip(usable, samples)])
    correct = [r for r in results if r["status"] == "correct"]
    times = sorted(r["ms"] for r in correct if r["ms"] > 0)
    n = len(usable)
    summary = {
        "total": n,
        "correct": len(correct),
        "correct_rate": len(correct) / n,
        "median_ms": times[len(times) // 2] if times else 0.0,
        "statuses": {},
    }
    for r in results:
        summary["statuses"][r["status"]] = summary["statuses"].get(r["status"], 0) + 1
    log(f"[eval] {json.dumps(summary)}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init", choices=["base", "sft"], default="base")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--tasks-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--algo", choices=["grpo", "rft"], default="grpo")
    ap.add_argument("--reward-mode", choices=["correctness", "speedup"],
                    default="speedup")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--micro-batch", type=int, default=1,
                    help="samples per log-prob pass; lower uses less device memory")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--speedup-cap", type=float, default=2.0)
    ap.add_argument("--reward-workers", type=int, default=4)
    ap.add_argument("--ref-dir", default=None,
                    help="shared reference cache; several runs can reuse one prep")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--ddp", action="store_true",
                    help="run under torchrun; each rank owns one GPU and gradients "
                         "are all-reduced, which multiplies the samples per step")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rank, world = 0, 1
    if args.ddp:
        import torch.distributed as dist
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(rank)
        args.device = rank
    is_main = rank == 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    train = load_tasks(args.train_data)
    evals = load_tasks(args.eval_data)
    log(f"train tasks={len(train)} eval tasks={len(evals)} init={args.init} "
        f"rank={rank}/{world}")

    reward = KernelBenchReward(out / "work" / f"rank{rank}", timeout=300,
                               workers=args.reward_workers,
                               speedup_cap=args.speedup_cap,
                               reward_mode=args.reward_mode,
                               ref_dir=args.ref_dir, gpu=args.device)
    reward.prepare(train + evals, log=log if is_main else None)
    ok = sum(1 for t in train if reward.reference_ok(t["name"]))
    log(f"reference ok: train {ok}/{len(train)} "
        f"eval {sum(1 for t in evals if reward.reference_ok(t['name']))}/{len(evals)}")
    train = [t for t in train if reward.reference_ok(t["name"])]

    policy = Policy(args.model,
                    adapter=args.adapter if args.init == "sft" else None,
                    device=args.device, grad_checkpointing=True)
    if args.ddp:
        import torch.nn as nn
        from torch.nn.parallel import DistributedDataParallel as DDP
        policy.model = DDP(policy.model, device_ids=[args.device],
                           find_unused_parameters=True)
    if args.algo == "rft":
        trainer = RFT(policy, lr=args.lr, accum=1)
    else:
        trainer = GRPO(policy, lr=args.lr, kl_coef=args.kl_coef,
                       accum=1, temperature=args.temperature,
                       micro_batch=args.micro_batch)
    log(f"algo={args.algo} reward_mode={args.reward_mode} lr={args.lr} "
        f"world={world}")

    history = []
    baseline = evaluate(policy, reward, evals, args.max_new, log) if is_main else {}
    if is_main:
        history.append({"step": 0, **baseline})

    for step in range(1, args.steps + 1):
        batch = random.sample(train, min(args.tasks_per_step, len(train)))
        prompts = [policy.chat(SYSTEM, PROMPT.format(code=t["code"])) for t in batch]
        prompt_ids = [policy.tok(p, add_special_tokens=False)["input_ids"]
                      for p in prompts]
        t0 = time.time()
        samples = policy.generate(prompts, n=args.group_size,
                                  max_new_tokens=args.max_new,
                                  temperature=args.temperature)
        gen_s = time.time() - t0

        items, groups = [], []
        for i, task in enumerate(batch):
            chunk = samples[i * args.group_size:(i + 1) * args.group_size]
            items.extend((task, s["code"]) for s in chunk)
            groups.append({"task": task, "chunk": chunk,
                           "prompt_ids": prompt_ids[i]})
        t0 = time.time()
        results = reward.score_batch(items)
        rew_s = time.time() - t0

        cursor = 0
        for group in groups:
            chunk = group["chunk"]
            group["samples"] = [
                {"ids": s["ids"], "reward": results[cursor + j]["reward"]}
                for j, s in enumerate(chunk)]
            cursor += len(chunk)

        stats = trainer.update(groups)
        log(f"step {step}/{args.steps} reward={stats['reward_mean']:.3f} "
            f"max={stats['reward_max']:.3f} correct={stats['correct_rate']:.2f} "
            f"kl={stats['kl']:.4f} loss={stats['loss']:.4f} "
            f"gen={gen_s:.0f}s rew={rew_s:.0f}s")
        reward.cleanup()

        if step % args.eval_every == 0 or step == args.steps:
            if is_main:
                policy.save_adapter(out / f"adapter-{step}")
                summary = evaluate(policy, reward, evals, args.max_new, log)
                history.append({"step": step, **summary})
                with open(out / "history.json", "w", encoding="utf-8") as fh:
                    json.dump(history, fh, indent=2)
            if args.ddp:
                import torch.distributed as dist
                dist.barrier()

    if is_main:
        policy.save_adapter(out / "adapter-final")
        with open(out / "history.json", "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)
    log("done")
    if args.ddp:
        import torch.distributed as dist
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
