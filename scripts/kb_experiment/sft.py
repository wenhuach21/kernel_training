"""LoRA SFT for the KernelBench design comparison."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


class SFTData(Dataset):
    def __init__(self, path, tok, max_len):
        self.rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.tok, self.max_len = tok, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        msgs = self.rows[i]["messages"]
        text = self.tok.apply_chat_template(msgs, tokenize=False)
        enc = self.tok(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        ids = enc["input_ids"][0]
        labels = ids.clone()
        prompt = self.tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        plen = len(self.tok(prompt, truncation=True, max_length=self.max_len)["input_ids"])
        labels[:plen] = -100
        return {"input_ids": ids, "labels": labels, "attention_mask": enc["attention_mask"][0]}


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        n = width - len(b["input_ids"])
        out["input_ids"].append(torch.cat([b["input_ids"], torch.full((n,), pad_id, dtype=torch.long)]))
        out["labels"].append(torch.cat([b["labels"], torch.full((n,), -100, dtype=torch.long)]))
        out["attention_mask"].append(torch.cat([b["attention_mask"], torch.zeros(n, dtype=torch.long)]))
    return {k: torch.stack(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    ds = SFTData(args.data, tok, args.max_len)
    if args.limit:
        ds.rows = ds.rows[: args.limit]
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    steps_per_epoch = math.ceil(len(dl) / args.accum)
    total = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(total, 1),
                                                pct_start=0.03)
    print(f"rows={len(ds)} steps/epoch={steps_per_epoch} total_steps={total}", flush=True)

    model.train()
    step, t0, running = 0, time.time(), 0.0
    for epoch in range(math.ceil(args.epochs)):
        for i, batch in enumerate(dl):
            batch = {k: v.cuda() for k, v in batch.items()}
            loss = model(**batch).loss / args.accum
            loss.backward()
            running += loss.item()
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    print(f"step {step}/{total} loss {running / 20:.4f} "
                          f"{(time.time() - t0) / step:.2f}s/step", flush=True)
                    running = 0.0
                if step >= total:
                    break
        if step >= total:
            break

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
