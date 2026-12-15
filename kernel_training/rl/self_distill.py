"""Self-distillation: keep the model's own correct KernelBench solutions and SFT on them.

The base model already solves a fraction of the tasks, so its own passing samples are
the cheapest source of in-format training data. Unlike GRPO this needs no advantage
signal, which matters when the pass rate is low enough that most groups are all-zero.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from .reward import KernelBenchReward
from .rollout import Policy
from .tasks import load_tasks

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=2560)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--reward-workers", type=int, default=4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train = load_tasks(args.train_data)
    evals = load_tasks(args.eval_data)
    reward = KernelBenchReward(out / "work", timeout=300,
                               workers=args.reward_workers, ref_dir=args.ref_dir)
    reward.prepare(train + evals, log=log)
    train = [t for t in train if reward.reference_ok(t["name"])]
    log(f"train={len(train)} eval={len(evals)} samples={args.samples}")

    policy = Policy(args.model, adapter=args.adapter, device=args.device,
                    grad_checkpointing=True)

    # ---------------------------------------------------------------- collect
    kept = []
    stats = {"sampled": 0, "correct": 0}
    # Append as we go: a long collection must survive a crash or a machine restart.
    kept_path = out / "kept.jsonl"
    kept_fh = open(kept_path, "a", encoding="utf-8")
    for i, task in enumerate(train, 1):
        prompt = policy.chat(SYSTEM, PROMPT.format(code=task["code"]))
        prompt_ids = policy.tok(prompt, add_special_tokens=False)["input_ids"]
        samples = policy.generate([prompt], n=args.samples,
                                  max_new_tokens=args.max_new,
                                  temperature=args.temperature)
        results = reward.score_batch([(task, s["code"]) for s in samples])
        stats["sampled"] += len(samples)
        for sample, res in zip(samples, results):
            if res["status"] == "correct":
                stats["correct"] += 1
                row = {"prompt_ids": prompt_ids, "ids": sample["ids"],
                       "task": task["name"], "speedup": res["speedup"],
                       "code": sample["code"]}
                kept.append(row)
                kept_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        kept_fh.flush()
        log(f"[collect] {i}/{len(train)} {task['name']} "
            f"correct={sum(1 for r in results if r['status'] == 'correct')}"
            f"/{len(samples)} total_kept={len(kept)}")
        reward.cleanup()
    kept_fh.close()

    log(f"[collect] done sampled={stats['sampled']} correct={stats['correct']} "
        f"pass_rate={stats['correct'] / max(stats['sampled'], 1):.3f}")
    if not kept:
        log("no correct samples; nothing to distil")
        return

    # ------------------------------------------------------------------- train
    policy.model.train()
    params = policy.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99))
    pad_id = policy.tok.pad_token_id
    steps_per_epoch = max(1, len(kept) // (args.batch * args.accum))
    total = int(steps_per_epoch * args.epochs)
    log(f"distilling {len(kept)} samples, {total} optimizer steps")

    step = 0
    for epoch in range(int(args.epochs) + 1):
        random.shuffle(kept)
        for start in range(0, len(kept), args.batch):
            chunk = kept[start:start + args.batch]
            if not chunk:
                continue
            width = max(len(c["ids"]) for c in chunk)
            comp = [c["ids"] + [pad_id] * (width - len(c["ids"])) for c in chunk]
            lengths = [len(c["ids"]) for c in chunk]
            prompt_ids = [c["prompt_ids"] for c in chunk]
            logp, keep = policy.token_logprobs(prompt_ids, comp, lengths)
            loss = -(logp * keep).sum() / keep.sum().clamp(min=1)
            (loss / args.accum).backward()
            if (start // args.batch + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    log(f"step {step}/{total} loss {float(loss):.4f}")
                if step >= total:
                    break
        if step >= total:
            break

    policy.save_adapter(out / "adapter")
    log("saved adapter")

    # -------------------------------------------------------------------- eval
    policy.model.eval()
    usable = [t for t in evals if reward.reference_ok(t["name"])]
    prompts = [policy.chat(SYSTEM, PROMPT.format(code=t["code"])) for t in usable]
    samples = policy.generate(prompts, n=1, max_new_tokens=args.max_new,
                              temperature=0.0)
    results = reward.score_batch([(t, s["code"]) for t, s in zip(usable, samples)])
    correct = sum(1 for r in results if r["status"] == "correct")
    summary = {"total": len(usable), "correct": correct,
               "correct_rate": correct / max(len(usable), 1),
               "statuses": {}}
    for r in results:
        summary["statuses"][r["status"]] = summary["statuses"].get(r["status"], 0) + 1
    log(f"[eval] {json.dumps(summary)}")
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
