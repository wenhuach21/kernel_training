"""Compile-check generated KernelBench-format SFT rows.

A row is only usable for training if its ``cuda_sources`` compiles. This extracts the
source from the assistant message and runs ``nvcc -c`` on it, so a broken wrapper is
caught before it reaches the trainer.
"""
import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CUDA_SRC = re.compile(r'cuda_sources=r"""(.*?)"""', re.S)


def extract(answer):
    m = CUDA_SRC.search(answer)
    return m.group(1) if m else None


def compile_one(args):
    idx, row, nvcc, arch, includes = args
    src = extract(row["messages"][2]["content"])
    if src is None:
        return idx, "no cuda_sources", ""
    # load_inline supplies the torch headers itself; reproduce that here so the check
    # measures the kernel rather than the missing include.
    src = "#include <torch/extension.h>\n" + src
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "k.cu"
        path.write_text(src, encoding="utf-8")
        cmd = [nvcc, "-c", "-o", str(Path(tmp) / "k.o"), f"-arch={arch}",
               "-std=c++20", "--expt-relaxed-constexpr"]
        for inc in includes:
            cmd += ["-I", inc]
        cmd.append(str(path))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            tail = [l for l in proc.stderr.splitlines() if "error" in l.lower()]
            return idx, "compile_failed", (tail[0] if tail else proc.stderr[-200:])
    return idx, "ok", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--nvcc", default="/usr/local/cuda-12.8/bin/nvcc")
    ap.add_argument("--arch", default="sm_100a")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    random.seed(0)
    picked = random.sample(rows, min(args.sample, len(rows)))

    import torch.utils.cpp_extension as cpp
    import sysconfig
    includes = [str(Path(p)) for p in cpp.include_paths()]
    includes.append(sysconfig.get_paths()["include"])
    print(f"checking {len(picked)} of {len(rows)} rows with {args.nvcc} -arch={args.arch}")

    counts, examples = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, status, detail in pool.map(
                compile_one,
                [(i, r, args.nvcc, args.arch, includes) for i, r in enumerate(picked)]):
            counts[status] = counts.get(status, 0) + 1
            if status != "ok" and status not in examples:
                examples[status] = (picked[idx]["instance_id"], detail)

    total = len(picked)
    for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {status}: {count}/{total}")
    for status, (iid, detail) in examples.items():
        print(f"  example {status} [{iid}]: {detail[:200]}")
    return 0 if counts.get("ok", 0) == total else 1


if __name__ == "__main__":
    sys.exit(main())
