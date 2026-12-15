"""Task loading and input-size normalisation.

KernelBench level-1 models declare their tensor sizes as module-level constants and
build inputs from them. At the original scale a single reference output is 8-16 GB,
which makes a reward step cost more memory than the policy itself. Rewriting the
constants in the *source* keeps the prompt and the evaluator consistent: the model is
asked for a kernel at the same shapes it will be tested on.
"""
import json
import re

# `dim` is deliberately absent: in several models it is a reduction axis, not a size.
SHRINK = {
    "batch_size": 2, "seq_len": 64, "seq_length": 64,
    "height": 32, "width": 32, "in_channels": 3, "out_channels": 8,
    "num_heads": 2, "hidden_size": 128, "embedding_dim": 128, "num_layers": 2,
    "vocab_size": 1000, "num_classes": 10, "size": 32, "n": 1024,
    "m": 64, "k": 64, "kernel_size": 3, "stride": 1, "padding": 1,
}


def shrink_code(code, sizes=None):
    """Rewrite module-level integer size constants in place."""
    for name, value in (sizes or SHRINK).items():
        code = re.sub(rf"^({name}\s*=\s*)\d+\s*$", rf"\g<1>{value}",
                      code, flags=re.M)
    return code


def load_tasks(path, shrink=True):
    tasks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            code = row["code"]
            tasks.append({"name": row["name"],
                          "code": shrink_code(code) if shrink else code,
                          "level": row.get("level", 1)})
    return tasks
