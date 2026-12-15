"""Convert the verified kernel corpus into KernelBench-format SFT rows.

KernelBench does not ask for a bare `.cu` file; it asks for a Python module that
defines ``ModelNew`` and loads a CUDA extension with ``load_inline``. Training on
kernel-only answers teaches the kernel but not that contract, and the model then
answers the KernelBench prompt with plain PyTorch.

This script rewrites each verified instance into the contract the evaluator actually
uses. The ``run()`` binding is derived mechanically from the frozen harness: the
``Buffer<T>`` declarations give the tensor arguments and the launch statement gives
their order, so no kernel source is modified.

Rows whose launch statement cannot be parsed are skipped and counted, never guessed.
"""
import argparse
import json
import re
from pathlib import Path

BUFFER_DECL = re.compile(r"Buffer<([A-Za-z_][A-Za-z0-9_]*)>\s+([^;]+);")
LAUNCH = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(<[^<>]*(?:<[^<>]*>[^<>]*)*>)?\s*<<<([^;]*?)>>>\s*\((.*?)\)\s*;",
    re.S)

SYSTEM = ("You are an expert in writing fast, correct CUDA kernels. Answer with a "
          "single Python code block and no explanation.")

PROMPT = """Write a `ModelNew` module that runs the following CUDA kernel through
`torch.utils.cpp_extension.load_inline`.

Kernel: `{symbol}`
Dtype: `{dtype}`
Tensor arguments, in order: {tensors}
Scalar arguments, in order: {scalars}

Use exactly this API:

```python
import torch.utils.cpp_extension
mod = torch.utils.cpp_extension.load_inline(
    name="unique_module_name",
    cpp_sources="torch::Tensor run(torch::Tensor x);",
    cuda_sources="<the kernel plus a run() binding>",
    functions=["run"],
    extra_cuda_cflags=["-O3"],
)
```

`load_inline` accepts `cpp_sources` and `cuda_sources`, not `sources`. Return only the
Python code, no explanation.
"""


def parse_buffers(body):
    """Return [(name, dtype)] in declaration order."""
    out = []
    for match in BUFFER_DECL.finditer(body):
        dtype, decls = match.group(1), match.group(2)
        for part in decls.split(","):
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", part)
            if m:
                out.append((m.group(1), dtype))
    return out


def split_top_level(text, sep=","):
    """Split on ``sep`` only at parenthesis depth zero."""
    parts, depth, current = [], 0, []
    for ch in text:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def parse_launch(body):
    """Return (kernel, template_args, grid, block, [args]) or None."""
    match = LAUNCH.search(body)
    if not match:
        return None
    kernel, tmpl, config, args = match.groups()
    parts = split_top_level(config)
    if len(parts) < 2:
        return None
    grid, block = parts[0], parts[1]
    arg_list = split_top_level(args)
    return kernel, (tmpl or ""), grid, block, arg_list


def output_param_index(kernel_src, kernel):
    """Index of the first non-const pointer parameter among pointer parameters."""
    m = re.search(rf"__global__\s+void\s+{re.escape(kernel)}\s*\(([^)]*)\)", kernel_src, re.S)
    if not m:
        return None
    pointer_index = 0
    for param in split_top_level(m.group(1)):
        if "*" not in param:
            continue
        if "const" not in param:
            return pointer_index
        pointer_index += 1
    return None


def pointer_types(kernel_src, kernel):
    """Base types of the kernel's pointer parameters, in order.

    The harness may declare ``Buffer<T>`` where ``T`` is only a placeholder in the
    harness's own template context; the kernel signature carries the real type.
    """
    m = re.search(rf"__global__\s+void\s+{re.escape(kernel)}\s*\(([^)]*)\)", kernel_src, re.S)
    if not m:
        return []
    out = []
    for param in split_top_level(m.group(1)):
        if "*" not in param:
            continue
        base = param.split("*")[0]
        base = re.sub(r"\b(const|volatile|__restrict__|restrict)\b", "", base).strip()
        out.append(base or None)
    return out


def is_global_kernel(kernel_src, kernel):
    """True when the launch target is a __global__ function defined in the source."""
    return re.search(rf"__global__\s+void\s+{re.escape(kernel)}\s*\(", kernel_src) is not None


def build_row(row):
    body = row["harness_body"]
    buffers = parse_buffers(body)
    launch = parse_launch(body)
    if not buffers or not launch:
        return None, "no buffer/launch"
    kernel, tmpl, grid, block, args = launch

    by_name = dict(buffers)
    tensor_args, scalar_args, call_args = [], [], []
    for arg in args:
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\.p", arg)
        if m and m.group(1) in by_name:
            name = m.group(1)
            tensor_args.append((name, by_name[name]))
            call_args.append(name)
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", arg):
            scalar_args.append(arg)
            call_args.append(arg)
        else:
            return None, f"unparsed arg {arg!r}"

    if not tensor_args:
        return None, "no tensor args"

    cuda = row["cu"]
    # Drop the frozen harness (COMMON + main): the Python wrapper supplies its own
    # driver, and the harness helpers would only add unused code to the sample.
    cut = cuda.find("\n#include <cuda_runtime.h>")
    if cut < 0:
        cut = cuda.find("\nint main(")
    if cut < 0:
        return None, "no harness boundary"
    kernel_src = cuda[:cut].rstrip()

    # A launch target that is not a __global__ function in the answer (for example the
    # host `exercise` wrapper of a device-function fixture) cannot be turned into a
    # run() binding, because the wrapper lives in the harness we just removed.
    if not is_global_kernel(kernel_src, kernel):
        return None, f"launch target {kernel} not a global kernel"

    # The written buffer is the kernel's first non-const pointer parameter. Kernel
    # parameter names need not match buffer names, so match by position among the
    # pointer parameters, which appear in the same order as the tensor arguments.
    out_index = output_param_index(kernel_src, kernel)
    out_name = tensor_args[out_index if out_index is not None
                           and out_index < len(tensor_args) else -1][0]

    # Resolve each tensor's element type from the kernel signature. The harness may
    # declare Buffer<T> with a placeholder that is not a real type in this context.
    ptypes = pointer_types(kernel_src, kernel)
    resolved = []
    for i, (name, dtype) in enumerate(tensor_args):
        real = ptypes[i] if i < len(ptypes) else None
        if real and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:<> ]*", real):
            dtype = real
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:<> ]*", dtype):
            return None, f"unresolved dtype {dtype!r}"
        resolved.append((name, dtype))
    tensor_args = resolved

    # Rebuild the call with the resolved element types.
    call_parts, ti = [], 0
    for arg in args:
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\.p", arg)
        if m and m.group(1) in by_name:
            name, dtype = tensor_args[ti]
            call_parts.append(f"{name}.data_ptr<{dtype}>()")
            ti += 1
        else:
            call_parts.append(arg)
    call = ", ".join(call_parts)

    sig = ", ".join([f"torch::Tensor {n}" for n, _ in tensor_args]
                    + [f"int64_t {s}" for s in scalar_args])
    binding = (
        f"\n\ntorch::Tensor run({sig}) {{\n"
        f"    {kernel}{tmpl}<<<{grid}, {block}>>>({call});\n"
        f"    return {out_name};\n"
        f"}}\n")

    cuda_sources = kernel_src + binding
    tensors = ", ".join(f"`{n}` ({d})" for n, d in tensor_args)
    scalars = ", ".join(f"`{s}`" for s in scalar_args) or "none"
    prompt = PROMPT.format(symbol=row["instance_id"], dtype=row["scope"].get("dtype", "?"),
                           tensors=tensors, scalars=scalars)

    fwd_args = ", ".join(n for n, _ in tensor_args) + \
        (", " if scalar_args else "") + ", ".join(scalar_args)
    fwd_call = ", ".join([n for n, _ in tensor_args] + scalar_args)
    answer = f'''```python
import torch
import torch.nn as nn
import torch.utils.cpp_extension

mod = torch.utils.cpp_extension.load_inline(
    name="{re.sub(r'[^A-Za-z0-9_]', '_', row['instance_id'])}",
    cpp_sources="torch::Tensor run({sig.replace(chr(34), chr(39))});",
    cuda_sources=r"""
{cuda_sources}""",
    functions=["run"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def forward(self, {fwd_args}):
        return mod.run({fwd_call})
```'''

    return {
        "instance_id": row["instance_id"],
        "task_type": "kernelbench_module",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--validate", action="store_true",
                    help="compile each row and keep only the ones that build")
    ap.add_argument("--nvcc", default="/usr/local/cuda-12.8/bin/nvcc")
    ap.add_argument("--arch", default="sm_100a")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows, skipped = [], {}
    with open(args.harness, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            built, why = build_row(row)
            if built is None:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            rows.append(built)
            if args.limit and len(rows) >= args.limit:
                break

    if args.validate:
        rows, dropped = validate_rows(rows, args)
        if dropped:
            skipped["compile_failed"] = dropped

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    for why, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
        print(f"  skipped {count}: {why}")


def validate_rows(rows, args):
    """Drop rows whose cuda_sources does not compile."""
    import sys
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_kbformat_sft import compile_one

    import torch.utils.cpp_extension as cpp
    import sysconfig
    includes = [str(Path(p)) for p in cpp.include_paths()]
    includes.append(sysconfig.get_paths()["include"])

    keep = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(
            compile_one,
            [(i, r, args.nvcc, args.arch, includes) for i, r in enumerate(rows)]))
    ok = {i for i, status, _ in results if status == "ok"}
    for i, row in enumerate(rows):
        if i in ok:
            keep.append(row)
    return keep, len(rows) - len(keep)


if __name__ == "__main__":
    main()
