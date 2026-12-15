"""Subprocess helper: run one KernelBench reference or candidate model in isolation."""
import json
import re
import sys
import time

import torch

spec = json.load(open(sys.argv[1], encoding="utf-8"))
code = open(spec["code"], encoding="utf-8").read()

# torch already supplies -arch/-std; model-authored duplicates such as
# "-Xcuda -arch=sm_80" are rejected by nvcc and would mask the kernel itself.
code = re.sub(r"extra_cuda_cflags\s*=\s*\[[^\]]*\]",
              'extra_cuda_cflags=["-O3"]', code)
ns = {}
exec(compile(code, spec["code"], "exec"), ns)

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)


def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


if spec["mode"] == "reference":
    Model = ns["Model"]
    init = ns.get("get_init_inputs", lambda: [])()
    model = Model(*init).cuda().eval()
    inputs = ns["get_inputs"]()
    inputs = [x.cuda() if torch.is_tensor(x) else x for x in inputs]
    with torch.no_grad():
        out = model(*inputs)
        ms = timed(lambda: model(*inputs))
    torch.save({"inputs": inputs, "output": out, "init": init, "ms": ms}, spec["out"])
else:
    saved = torch.load(spec["inputs"], weights_only=False)
    ModelNew = ns["ModelNew"]
    model = ModelNew(*saved["init"]).cuda().eval()
    with torch.no_grad():
        out = model(*saved["inputs"])
        ms = timed(lambda: model(*saved["inputs"]))
    torch.save({"output": out, "ms": ms}, spec["out"])
