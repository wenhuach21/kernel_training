"""Subprocess worker: run one KernelBench reference or candidate model in isolation.

Invoked as ``python -m kernel_training.rl.worker <spec.json>``. The spec is
``{"mode": "reference"|"candidate", "code": path, "out": path, "inputs": path}``.
Isolation matters because a candidate may segfault, hang, or exhaust device memory;
none of that may take down the trainer.
"""
import json
import os
import re
import sys

import torch

# Cap each worker's share of the device so one oversized reference model fails on its
# own instead of starving the other workers running beside it.
_fraction = os.environ.get("KB_WORKER_MEM_FRACTION")
if _fraction:
    torch.cuda.set_per_process_memory_fraction(float(_fraction), 0)

spec = json.load(open(sys.argv[1], encoding="utf-8"))
code = open(spec["code"], encoding="utf-8").read()

# torch already supplies -arch/-std; model-authored duplicates such as
# "-Xcuda -arch=sm_80" are rejected by nvcc and would mask the kernel itself.
code = re.sub(r"extra_cuda_cflags\s*=\s*\[[^\]]*\]",
              'extra_cuda_cflags=["-O3"]', code)
code = re.sub(r"(?<![A-Za-z0-9_])sources\s*=", "cuda_sources=", code)
code = re.sub(r"(?<![A-Za-z0-9_])extra_flags\s*=", "extra_cuda_cflags=", code)

# Boilerplate includes are harness plumbing, not kernel logic. Supplying them keeps a
# missing `#include` from being scored as a wrong kernel.
for header in ("torch/extension.h", "ATen/cuda/CUDAContext.h"):
    if header not in code:
        code = re.sub(r'(cuda_sources\s*=\s*[rbfuRBFU]{0,2}""")',
                      rf'\1\n#include <{header}>\n', code, count=1)

ns = {}
exec(compile(code, spec["code"], "exec"), ns)

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)


def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


if spec["mode"] == "reference":
    Model = ns["Model"]
    init = ns.get("get_init_inputs", lambda: [])()
    device = spec.get("device", "cuda")
    model = Model(*init).to(device).eval()
    inputs = ns["get_inputs"]()
    inputs = [x.to(device) if torch.is_tensor(x) else x for x in inputs]
    with torch.no_grad():
        out = model(*inputs)
        ms = timed(lambda: model(*inputs)) if device == "cuda" else 0.0
    torch.save({"inputs": inputs, "output": out, "init": init, "ms": ms}, spec["out"])
else:
    saved = torch.load(spec["inputs"], weights_only=False)
    ModelNew = ns["ModelNew"]
    model = ModelNew(*saved["init"]).cuda().eval()
    # References may have been produced on CPU to avoid device contention, so the
    # saved inputs are not necessarily on the device the candidate expects.
    inputs = [x.cuda() if torch.is_tensor(x) else x for x in saved["inputs"]]
    with torch.no_grad():
        out = model(*inputs)
        ms = timed(lambda: model(*inputs))
    torch.save({"output": out, "ms": ms}, spec["out"])
