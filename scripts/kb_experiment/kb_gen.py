"""Generate KernelBench L1 candidates with a causal LM."""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = """You are an expert in writing fast, correct CUDA kernels. Optimize the following model:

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


def normalize_api(text):
    """Mechanical load_inline API rename, applied identically to every config."""
    text = re.sub(r"(?<![A-Za-z0-9_])sources\s*=", "cuda_sources=", text)
    text = re.sub(r"(?<![A-Za-z0-9_])extra_flags\s*=", "extra_cuda_cflags=", text)
    text = re.sub(r"extra_cuda_cflags\s*=\s*\[[^\]]*\]",
                  'extra_cuda_cflags=["-O3"]', text)
    return text


def extract(text):
    text = re.sub(r"^.*?</think>", "", text, flags=re.S)
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1]
    m = re.search(r"^(?:import |from |class |def )", text, re.M)
    return text[m.start():] if m else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=1536)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("level") == 1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    done = 0
    for start in range(0, len(rows), args.batch):
        group = rows[start:start + args.batch]
        prompts = []
        for r in group:
            msgs = [{"role": "user", "content": PROMPT.format(code=r["code"])}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=4096).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        width = enc["input_ids"].shape[1]
        for r, ids in zip(group, gen):
            text = tok.decode(ids[width:], skip_special_tokens=True)
            (out / f"{r['name']}.py").write_text(normalize_api(extract(text)), encoding="utf-8")
            done += 1
        print(f"{done}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
