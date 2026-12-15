"""Score a model-produced kernel against the frozen harness.

This is the RL contract. The model writes **only the kernel**; the evaluator supplies the
inputs, the launch configuration, and the independent reference. That split is what makes
the reward hard to fake:

* the model cannot write the reference, so it cannot make a wrong kernel look right;
* the model cannot choose the inputs, so it cannot pick a trivial case;
* the model cannot choose the launch geometry, so it cannot skip work.

The translation unit is rebuilt as ``kernel + "\\n" + COMMON + harness_body``, which is
exactly the shape that was admitted, so a correct kernel reproduces the recorded pass.

Usage::

    from kernel_training.eval.parity_reward import load_harness, score
    harness = load_harness("data/sft/verified/harness.jsonl")
    result = score(model_kernel, "corpus-op-...", harness, arch="sm_100a")
    reward = result["reward"]          # 1.0 on pass, 0.0 otherwise

Self-test (scores the reference kernel, then a corrupted one)::

    python -m kernel_training.eval.parity_reward --selftest
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from ..harness import COMMON

DEFAULT_HARNESS = Path("data", "sft", "verified", "harness.jsonl")


def load_harness(path=DEFAULT_HARNESS):
    rows = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                rows[row["instance_id"]] = row
    return rows


def build_translation_unit(kernel, instance_id, harness):
    """Rebuild the admitted translation unit around a candidate kernel."""
    row = harness[instance_id]
    return kernel.rstrip("\n") + "\n" + COMMON + row["harness_body"]


MAIN_RE = re.compile(r"^[ \t]*(?:int|void)[ \t]+main[ \t]*\(", re.M)


def strip_main(program):
    """Drop the candidate's own ``main()`` so the evaluator's driver is used instead.

    Cutting at the first ``int main(`` / ``void main(`` is enough: everything before it is
    the kernel and its helpers, everything after is the candidate's driver. This is what
    lets the model be trained on complete runnable programs while the reward still comes
    from a driver the model never sees.
    """
    match = MAIN_RE.search(program)
    return program[: match.start()] if match else program


def score_program(program, instance_id, harness, **kwargs):
    """Score a complete candidate program: keep its kernel, discard its ``main()``."""
    return score(strip_main(program), instance_id, harness, **kwargs)


def score(kernel, instance_id, harness, *, nvcc="nvcc", arch="sm_100a", timeout=180,
          workdir=None):
    """Compile and run one candidate kernel; return a reward receipt.

    ``reward`` is 1.0 only when the program compiles and every comparison passes.
    A compile failure, a CUDA error, a value mismatch, or a timeout all score 0.0.
    """
    if instance_id not in harness:
        raise KeyError(f"no frozen harness for {instance_id}")
    cu = build_translation_unit(kernel, instance_id, harness)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        base = Path(tmp)
        (base / "candidate.cu").write_text(cu, encoding="utf-8")
        binary = base / "candidate"
        build = subprocess.run(
            [nvcc, f"-arch={arch}", "-o", str(binary), "candidate.cu"],
            cwd=base, capture_output=True, text=True, timeout=timeout)
        if build.returncode != 0:
            return {"instance_id": instance_id, "compiled": False, "passed": False,
                    "reward": 0.0, "status": "compile_failed",
                    "diagnostic": (build.stderr or build.stdout)[-2000:]}
        try:
            run = subprocess.run([str(binary)], cwd=base, capture_output=True, text=True,
                                 timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"instance_id": instance_id, "compiled": True, "passed": False,
                    "reward": 0.0, "status": "timeout", "diagnostic": ""}
        passed = run.returncode == 0
        status = ("passed" if passed else
                  "cuda_error" if run.returncode == 2 else
                  "mismatch" if run.returncode == 3 else
                  f"exit_{run.returncode}")
        return {"instance_id": instance_id, "compiled": True, "passed": passed,
                "reward": 1.0 if passed else 0.0, "status": status,
                "diagnostic": (run.stderr or "")[-2000:]}


def _selftest(harness_path, arch, nvcc):
    harness = load_harness(harness_path)
    # Pick a small admitted sample whose reference kernel we can corrupt cheaply.
    pick = None
    for iid, row in harness.items():
        if row["reference"] == "independent_cpu_exact" and len(row["cu"]) < 3000:
            pick = (iid, row)
            break
    if pick is None:
        print("no suitable sample for the self-test")
        return 1
    iid, row = pick
    answer = row["cu"][: row["cu"].index(COMMON)]
    print(f"sample {iid} ({len(answer)} byte kernel)")

    good = score(answer, iid, harness, nvcc=nvcc, arch=arch)
    print(f"  reference kernel -> {good['status']} reward={good['reward']}")

    # Corrupt the kernel body: keep the signature, break the arithmetic.
    broken = re.sub(r"(\{\s*)", r"\1return;\n", answer, count=1)
    bad = score(broken, iid, harness, nvcc=nvcc, arch=arch)
    print(f"  corrupted kernel -> {bad['status']} reward={bad['reward']}")

    # A complete program whose main() lies must still be judged on its kernel.
    liar = "\nint main() { return 0; }\n"
    honest = score_program(answer + liar, iid, harness, nvcc=nvcc, arch=arch)
    print(f"  correct kernel + lying main -> {honest['status']} reward={honest['reward']}")
    cheat = score_program(broken + liar, iid, harness, nvcc=nvcc, arch=arch)
    print(f"  broken kernel + lying main  -> {cheat['status']} reward={cheat['reward']}")

    ok = (good["reward"] == 1.0 and bad["reward"] == 0.0
          and honest["reward"] == 1.0 and cheat["reward"] == 0.0)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, default=DEFAULT_HARNESS)
    parser.add_argument("--arch", default="sm_100a")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if not args.selftest:
        parser.error("only --selftest is implemented; import score() for rollouts")
    return _selftest(args.harness, args.arch, args.nvcc)


if __name__ == "__main__":
    sys.exit(main())
