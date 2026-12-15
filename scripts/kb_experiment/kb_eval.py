"""Score KernelBench L1 candidates: correctness against the reference, plus speedup."""
import argparse
import json
import os
import pathlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def run_one(mode, code_path, out_path, inputs_path=None, timeout=300):
    spec = {"mode": mode, "code": str(code_path), "out": str(out_path)}
    if inputs_path:
        spec["inputs"] = str(inputs_path)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(spec, fh)
        spec_path = fh.name
    try:
        env = dict(os.environ)
        env["TORCH_EXTENSIONS_DIR"] = str(HERE / "tx" / pathlib.Path(spec_path).stem)
        proc = subprocess.run([sys.executable, str(HERE / "_kb_run.py"), spec_path],
                              capture_output=True, text=True, timeout=timeout, env=env)
        if proc.returncode != 0:
            return None, (proc.stderr or proc.stdout)[-1200:]
        return torch.load(out_path, weights_only=False), None
    except subprocess.TimeoutExpired:
        return None, "timeout"
    finally:
        Path(spec_path).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("level") == 1]
    preds = Path(args.preds)
    work = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)

    def one(r):
        name = r["name"]
        ref_code = work / f"{name}.ref.py"
        ref_code.write_text(r["code"], encoding="utf-8")
        ref, err = run_one("reference", ref_code, work / f"{name}.ref.pt", timeout=args.timeout)
        if ref is None:
            return {"name": name, "status": "reference_failed", "detail": err}
        cand_path = preds / f"{name}.py"
        if not cand_path.exists():
            return {"name": name, "status": "no_prediction"}
        cand, err = run_one("candidate", cand_path, work / f"{name}.cand.pt",
                            inputs_path=work / f"{name}.ref.pt", timeout=args.timeout)
        if cand is None:
            return {"name": name, "status": "candidate_failed", "detail": err}
        try:
            ok = torch.allclose(ref["output"], cand["output"], atol=1e-2, rtol=1e-2)
        except Exception as exc:
            return {"name": name, "status": "compare_failed", "detail": str(exc)[:400]}
        speedup = ref["ms"] / cand["ms"] if cand["ms"] > 0 else 0.0
        return {"name": name, "status": "correct" if ok else "incorrect",
                "speedup": speedup, "ref_ms": ref["ms"], "cand_ms": cand["ms"]}

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(one, rows), 1):
            results.append(res)
            extra = f" speedup={res['speedup']:.2f}" if "speedup" in res else ""
            print(f"{i}/{len(rows)} {res['name']} {res['status']}{extra}", flush=True)

    total = len(results)
    correct = sum(r["status"] == "correct" for r in results)
    speeds = [r["speedup"] for r in results if r["status"] == "correct"]
    summary = {
        "total": total,
        "correct": correct,
        "correct_rate": correct / total if total else 0.0,
        "fast1": sum(s >= 1.0 for s in speeds) / total if total else 0.0,
        "fast2": sum(s >= 2.0 for s in speeds) / total if total else 0.0,
        "median_speedup": sorted(speeds)[len(speeds) // 2] if speeds else None,
        "statuses": {s: sum(r["status"] == s for r in results)
                     for s in {r["status"] for r in results}},
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (work / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
