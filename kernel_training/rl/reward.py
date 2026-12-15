"""Verifiable reward for CUDA kernel RL.

The reward is computed by compiling and running the candidate in a separate process
and comparing its output against a cached reference run. Nothing the model writes can
influence the comparison: the reference output, the inputs and the timing loop all
live in the worker, and the candidate only supplies ``ModelNew``.

Reward shape (following Kevin, arXiv 2507.11948, and CUDA-L1, arXiv 2507.14111):

    compile/run failure, wrong output, or no CUDA kernel   -> 0.0
    correct                                                -> 1.0 + min(speedup, cap)

GRPO normalises within a group, so the absolute scale only sets the ratio between
"correct" and "correct and fast".
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

CUDA_MARKERS = re.compile(r"__global__\s+void|load_inline|cpp_extension")

STATUSES = ("correct", "no_cuda", "compile_failed", "runtime_failed", "mismatch",
            "timeout")


def _flatten(obj):
    if torch.is_tensor(obj):
        return [obj]
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            out.extend(_flatten(item))
        return out
    return []


def _matches(cand, ref, atol, rtol):
    a, b = _flatten(cand), _flatten(ref)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.shape != y.shape:
            return False
        # The reference may live on CPU while the candidate ran on the device.
        if not torch.allclose(x.detach().float().cpu(), y.detach().float().cpu(),
                              atol=atol, rtol=rtol, equal_nan=True):
            return False
    return True


class KernelBenchReward:
    """Compile-and-run reward over KernelBench-style tasks."""

    def __init__(self, workdir, python=None, timeout=300, workers=4,
                 speedup_cap=2.0, atol=1e-2, rtol=1e-2, require_cuda=True,
                 ext_cache=None, reward_mode="speedup", ref_dir=None,
                 ref_device="cpu", shrink=True, gpu=None):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.ref_dir = Path(ref_dir) if ref_dir else self.workdir
        self.ref_dir.mkdir(parents=True, exist_ok=True)
        self.python = python or sys.executable
        self.timeout = timeout
        self.workers = workers
        self.speedup_cap = speedup_cap
        self.atol, self.rtol = atol, rtol
        self.require_cuda = require_cuda
        self.reward_mode = reward_mode
        self.ref_device = ref_device
        self.shrink = shrink
        # Under DDP every rank sees all devices, so the reward subprocesses must be
        # pinned to the rank's own GPU explicitly.
        self.gpu = gpu
        self.ext_cache = Path(ext_cache or (self.workdir / "ext_cache"))
        self.ext_cache.mkdir(parents=True, exist_ok=True)
        self._refs = {}

    # ---------------------------------------------------------------- reference

    def _env(self):
        env = dict(os.environ)
        env["TORCH_EXTENSIONS_DIR"] = str(self.ext_cache)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        # /usr/bin/nvcc is CUDA 12.0 and rejects compute_100; the 12.8 toolkit is the
        # one that can target Blackwell.
        cuda_home = env.get("KB_CUDA_HOME", "/usr/local/cuda-12.8")
        if Path(cuda_home, "bin", "nvcc").exists():
            env["CUDA_HOME"] = cuda_home
            env["PATH"] = f"{cuda_home}/bin:" + env.get("PATH", "")
        env.setdefault("TORCH_CUDA_ARCH_LIST", "10.0")
        return env

    def _run_worker(self, spec, tag):
        spec_path = self.workdir / f"{tag}.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        try:
            proc = subprocess.run(
                [self.python, "-m", "kernel_training.rl.worker", str(spec_path)],
                capture_output=True, text=True, timeout=self.timeout,
                env=self._env())
        except subprocess.TimeoutExpired:
            return None, "timeout", ""
        if proc.returncode != 0:
            return None, "runtime_failed", proc.stderr[-2000:]
        return spec["out"], None, ""

    def prepare(self, tasks, log=None):
        """Compute and cache the reference output for every task.

        References live in ``ref_dir`` so several runs can share one preparation.
        """
        todo = []
        for task in tasks:
            if task["name"] in self._refs:
                continue
            cached = self.ref_dir / f"{task['name']}.ref.pt"
            if cached.exists():
                try:
                    self._refs[task["name"]] = torch.load(cached, weights_only=False)
                    continue
                except Exception:
                    cached.unlink(missing_ok=True)
            todo.append(task)
        if not todo:
            return

        def one(task):
            ref_py = self.ref_dir / f"{task['name']}.ref.py"
            ref_py.write_text(task["code"], encoding="utf-8")
            out = self.ref_dir / f"{task['name']}.ref.pt"
            spec = {"mode": "reference", "code": str(ref_py), "out": str(out),
                    "device": self.ref_device, "shrink": self.shrink}
            path, err, log_text = self._run_worker(spec, f"{task['name']}.ref")
            if err:
                return task["name"], None, err, log_text
            return task["name"], torch.load(path, weights_only=False), None, ""

        failures = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for name, payload, err, log_text in pool.map(one, todo):
                if err:
                    failures += 1
                    self._refs[name] = {"error": err, "log": log_text}
                    if log and failures <= 5:
                        log(f"[ref-fail] {name}: {err} :: "
                            f"{log_text.strip().splitlines()[-1] if log_text.strip() else 'no output'}")
                else:
                    self._refs[name] = payload
        if log:
            log(f"[ref] prepared {len(todo) - failures}/{len(todo)} "
                f"({failures} failed)")

    def reference_ok(self, name):
        ref = self._refs.get(name)
        return bool(ref) and "error" not in ref

    # ------------------------------------------------------------------- scoring

    def _score_one(self, task, code, idx):
        name = task["name"]
        ref = self._refs.get(name)
        if not ref or "error" in ref:
            return {"status": "runtime_failed", "reward": 0.0, "speedup": 0.0,
                    "detail": "reference unavailable"}

        if self.require_cuda and not CUDA_MARKERS.search(code):
            return {"status": "no_cuda", "reward": 0.0, "speedup": 0.0,
                    "detail": "no CUDA kernel in candidate"}

        tag = f"{name}.c{idx}"
        cand_py = self.workdir / f"{tag}.py"
        cand_py.write_text(code, encoding="utf-8")
        out = self.workdir / f"{tag}.pt"
        spec = {"mode": "candidate", "code": str(cand_py), "out": str(out),
                "inputs": str(self.ref_dir / f"{name}.ref.pt")}
        path, err, log = self._run_worker(spec, tag)
        if err == "timeout":
            return {"status": "timeout", "reward": 0.0, "speedup": 0.0,
                    "detail": "timeout"}
        if err:
            status = "compile_failed" if "error:" in log or "ninja" in log \
                else "runtime_failed"
            return {"status": status, "reward": 0.0, "speedup": 0.0,
                    "detail": log[-600:]}

        payload = torch.load(path, weights_only=False)
        if not _matches(payload["output"], ref["output"], self.atol, self.rtol):
            return {"status": "mismatch", "reward": 0.0, "speedup": 0.0,
                    "ms": 0.0, "detail": "output mismatch"}

        return {"status": "correct", "reward": 1.0, "speedup": 0.0,
                "ms": float(payload["ms"]), "detail": ""}

    def score_batch(self, items):
        """items: list of (task, code). Returns one result dict per item.

        Speedup is measured against the fastest correct sample of the same task in
        this batch. That keeps the reward independent of a reference timing, which
        would otherwise need a dedicated GPU run per task.
        """
        def one(arg):
            i, (task, code) = arg
            try:
                return self._score_one(task, code, i)
            except Exception as exc:  # never let one sample kill the step
                return {"status": "runtime_failed", "reward": 0.0, "speedup": 0.0,
                        "ms": 0.0, "detail": f"{type(exc).__name__}: {exc}"}

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(one, enumerate(items)))

        best = {}
        for (task, _), res in zip(items, results):
            if res["status"] == "correct" and res["ms"] > 0:
                name = task["name"]
                best[name] = min(best.get(name, float("inf")), res["ms"])

        for (task, _), res in zip(items, results):
            if res["status"] != "correct":
                continue
            ref_ms = best.get(task["name"], res["ms"])
            speedup = ref_ms / max(res["ms"], 1e-9)
            res["speedup"] = speedup
            res["reward"] = 1.0 if self.reward_mode == "correctness" \
                else 1.0 + min(speedup, self.speedup_cap)
        return results

    def cleanup(self, keep_refs=True):
        for path in self.workdir.glob("*.c[0-9]*.py"):
            path.unlink(missing_ok=True)
        for path in self.workdir.glob("*.c[0-9]*.pt"):
            path.unlink(missing_ok=True)
        if not keep_refs:
            shutil.rmtree(self.workdir, ignore_errors=True)
