#!/usr/bin/env python3
"""
scripts/run_remote_grid.py
Automated runner for Phase 8 Mammoth Continual Learning Grid.
Designed for execution on remote GPUs (Kaggle T4x2 / Lightning AI / Colab).
Features:
- Incremental checkpointing per method and seed to prevent work loss on timeouts.
- Safe VRAM management.
- Complete metric logging to JSON.
"""

import os
import sys
import json
import time
import argparse
import subprocess
import hashlib
import math
from pathlib import Path
import re
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_command(method, seed, epochs=50, buffer_size=500, lr=0.1,
                  batch_size=None, code_optimization=None, num_workers=None,
                  results_path=None, base_path="data/", checkpoint_path=None,
                  extra_args=None):
    cmd = [sys.executable, "-u", "vendor/mammoth/main.py", "--model", method,
           "--dataset", "seq-cifar10", "--n_epochs", str(epochs), "--lr", str(lr),
           "--seed", str(seed), "--base_path", str(base_path), "--non_verbose", "1"]
    if checkpoint_path is not None:
        cmd.extend(["--checkpoint_path", str(checkpoint_path)])
    if batch_size is not None:
        cmd.extend(["--batch_size", str(batch_size)])
    if code_optimization is not None:
        cmd.extend(["--code_optimization", str(code_optimization)])
    if num_workers is not None:
        cmd.extend(["--num_workers", str(num_workers)])
    if results_path is not None:
        cmd.extend(["--results_path", str(results_path)])
    if method != "sgd":
        cmd.extend(["--buffer_size", str(buffer_size)])
    if method == "derpp":
        cmd.extend(["--alpha", "0.3", "--beta", "0.5"])
    elif method in ("two_stage_pud", "two_stage_cld"):
        cmd.extend(["--trigger_type", method.removeprefix("two_stage_")])
    elif method == "two_stage_ace_pud":
        cmd.extend(["--trigger_type", "pud"])
    elif method == "two_stage_ace_cld":
        cmd.extend(["--trigger_type", "cld"])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def parse_compute_summary(output):
    for line in reversed(output.splitlines()):
        if "[COMPUTE_SUMMARY]" in line:
            try:
                return json.loads(line.split("[COMPUTE_SUMMARY]", 1)[1].strip())
            except ValueError:
                pass
    return None


def source_fingerprint(root=REPO_ROOT):
    digest = hashlib.sha256()
    paths = list((root / "vendor/mammoth").rglob("*.py"))
    paths += list((root / "vendor/mammoth").rglob("*.yaml"))
    paths += list((root / "vendor/mammoth").rglob("*.yml"))
    paths += [root / "scripts" / name for name in ("run_remote_grid.py", "run_phase8_grid.py")]
    for path in sorted(set(paths)):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def run_identity(cmd, fingerprint):
    return {"command": cmd[1:], "source_sha256": fingerprint,
            "python_version": list(sys.version_info[:3])}


def valid_result(data, method, seed, identity):
    if not isinstance(data, dict):
        return False
    acc = data.get("final_accuracy")
    return (data.get("method") == method and data.get("seed") == seed
            and data.get("status") == "COMPLETED"
            and type(acc) in (int, float) and math.isfinite(acc) and 0 <= acc <= 100
            and data.get("run_identity") == identity)


def read_result(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def write_result(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def final_accuracy(output):
    # Only the completed five-task evaluation counts, not an epoch/future evaluation.
    pattern = r"(?<![\w ])Accuracy for 5 task\(s\):\s*\[Class-IL\]:\s*([\d.eE+-]+)\s*%"
    matches = re.findall(pattern, output)
    if not matches:
        return None
    try:
        value = float(matches[-1])
    except ValueError:
        return None
    return value if math.isfinite(value) and 0 <= value <= 100 else None

def parse_args():
    parser = argparse.ArgumentParser(description="Phase 8 Mammoth CL Remote Grid Runner")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
                        help="List of seeds to execute.")
    parser.add_argument("--methods", nargs="+", type=str,
                        default=["er", "er_ace", "derpp", "gdumb", "sgd", "two_stage_pud", "two_stage_cld", "two_stage_joint", "two_stage_mem"],
                        help="List of methods to benchmark.")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per task (default 50 for Mammoth standard).")
    parser.add_argument("--buffer_size", type=int, default=500, help="Replay buffer size (default 500).")
    parser.add_argument("--lr", type=float, default=0.1, help="Base learning rate.")
    parser.add_argument("--batch_size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--code_optimization", type=int, default=None, help="Mammoth code_optimization level (0..3).")
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader worker count.")
    parser.add_argument("--results_path", type=str, default=None, help="Optional Mammoth logs.pyd directory.")
    parser.add_argument("--output_json", type=str, default="artifacts/phase_08_results.json",
                        help="Path to save aggregated results JSON.")
    parser.add_argument("--checkpoint_dir", type=str, default="artifacts/phase_08_checkpoints",
                        help="Directory to save per-run checkpoints.")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)

    master_results = {}
    if os.path.exists(args.output_json):
        try:
            with open(args.output_json, "r") as f:
                master_results = json.load(f)
            print(f"[INFO] Loaded existing master results from {args.output_json} ({len(master_results)} entries)")
        except Exception as e:
            print(f"[WARN] Could not load master JSON: {e}")

    fingerprint = source_fingerprint()
    failed_runs = 0
    total_runs = len(args.methods) * len(args.seeds)
    run_idx = 0

    print("=================================================================")
    print(f"Starting Phase 8 Mammoth Execution Grid: {len(args.methods)} methods x {len(args.seeds)} seeds ({total_runs} total runs)")
    print(f"Methods: {args.methods}")
    print(f"Seeds: {args.seeds}")
    print(f"Epochs per task: {args.epochs} | Buffer size: {args.buffer_size}")
    print("=================================================================")

    for method in args.methods:
        if method not in master_results:
            master_results[method] = {}

        for seed in args.seeds:
            run_idx += 1
            ckpt_path = os.path.join(args.checkpoint_dir, f"{method}_seed{seed}.json")

            cmd = build_command(
                method, seed, args.epochs, args.buffer_size, args.lr,
                batch_size=args.batch_size,
                code_optimization=args.code_optimization,
                num_workers=args.num_workers,
                results_path=args.results_path,
            )
            identity = run_identity(cmd, fingerprint)
            cached = master_results[method].get(str(seed))
            if not valid_result(cached, method, seed, identity):
                cached = read_result(ckpt_path)
            if valid_result(cached, method, seed, identity):
                print(f"[{run_idx}/{total_runs}] Reusing verified {method} seed {seed}")
                master_results[method][str(seed)] = cached
                write_result(args.output_json, master_results)
                continue

            print(f"\n[{run_idx}/{total_runs}] Executing {method} with seed {seed}...")
            start_time = time.time()

            try:
                proc = subprocess.run(cmd, capture_output=True, text=True)
                elapsed = time.time() - start_time
                output = (proc.stdout or "") + "\n" + (proc.stderr or "")
                final_acc = final_accuracy(output) if proc.returncode == 0 else None
                compute_summary = parse_compute_summary(output)
                success = proc.returncode == 0 and final_acc is not None
                run_data = {
                    "method": method,
                    "seed": seed,
                    "status": "COMPLETED" if success else "FAILED",
                    "final_accuracy": final_acc,
                    "forgetting": None,
                    "elapsed_seconds": elapsed,
                    "timestamp": datetime.now().isoformat(),
                    "compute_summary": compute_summary,
                    "log_tail": output[-2000:],
                    "returncode": proc.returncode,
                    "run_identity": identity,
                }
                if not success:
                    run_data["error"] = "Child failed or final five-task accuracy missing"
            except OSError as err:
                success = False
                run_data = {
                    "method": method,
                    "seed": seed,
                    "status": "FAILED",
                    "error": str(err),
                    "run_identity": identity,
                }
            write_result(ckpt_path, run_data)
            master_results[method][str(seed)] = run_data
            write_result(args.output_json, master_results)
            failed_runs += not success
            print(f"  --> {run_data['status']} {method} (Seed {seed}): {run_data.get('final_accuracy')}%")

    print("\n=================================================================")
    print(f"Grid finished with {failed_runs} failed runs. Results: {args.output_json}")
    print("=================================================================")
    return int(failed_runs > 0)

if __name__ == "__main__":
    sys.exit(main())
