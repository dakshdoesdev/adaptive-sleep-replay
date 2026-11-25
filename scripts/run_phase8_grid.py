#!/usr/bin/env python3
"""Resumable, identity-checked Phase 8 shards for Kaggle commit execution."""
import glob
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from .run_remote_grid import (
        build_command, final_accuracy, parse_compute_summary, read_result,
        run_identity, source_fingerprint, valid_result, write_result,
    )
else:
    from run_remote_grid import (
        build_command, final_accuracy, parse_compute_summary, read_result,
        run_identity, source_fingerprint, valid_result, write_result,
    )

METHODS = ['er', 'er_ace', 'derpp', 'gdumb', 'sgd', 'two_stage_pud',
           'two_stage_cld', 'two_stage_joint', 'two_stage_mem']
SEEDS = list(range(42, 52))
BUNDLE_DIR = "phase_08_results_bundle"
DONE_FILE = os.path.join(BUNDLE_DIR, "completed.jsonl")
RESULTS_DIR = os.path.join(BUNDLE_DIR, "results")
LOGS_DIR = "logs"


def load_completed_ledger(pairs=None, fingerprint=None):
    """A ledger is advisory; only matching successful metrics permit a skip."""
    pairs = list(itertools.product(METHODS, SEEDS)) if pairs is None else pairs
    fingerprint = source_fingerprint() if fingerprint is None else fingerprint
    completed = set()
    for method, seed in pairs:
        identity = run_identity(build_command(method, seed), fingerprint)
        tag = f"{method}_s{seed}"
        local = Path(RESULTS_DIR) / tag / "metrics.json"
        if valid_result(read_result(local), method, seed, identity):
            completed.add((method, seed))
            continue
        for prior in sorted(glob.glob(f"/kaggle/input/**/results/{tag}/metrics.json", recursive=True)):
            if valid_result(read_result(prior), method, seed, identity):
                # Carry metrics and logs forward; importing only a ledger loses the evidence.
                shutil.copytree(Path(prior).parent, local.parent, dirs_exist_ok=True)
                completed.add((method, seed))
                break
    return completed


def my_shard(pairs, shard_id, nshards):
    if nshards <= 0 or not 0 <= shard_id < nshards:
        raise ValueError("Require nshards > 0 and 0 <= shard_id < nshards")
    return pairs[shard_id::nshards]


def extract_metrics(log_path):
    try:
        return final_accuracy(Path(log_path).read_text(errors="replace")), None
    except OSError:
        return None, None


def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scripts/run_phase8_grid.py <gpu_id> <shard_id> <nshards>")
        return 1
    gpu_id, shard_id, nshards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    pairs = my_shard(list(itertools.product(METHODS, SEEDS)), shard_id, nshards)
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id}
    fingerprint = source_fingerprint()
    done = load_completed_ledger(pairs, fingerprint)
    failures = 0
    print(f"[Shard {shard_id}/{nshards}] GPU {gpu_id}: {len(pairs)} pairs, {len(done)} verified cached", flush=True)
    for idx, (method, seed) in enumerate(pairs, 1):
        tag = f"{method}_s{seed}"
        if (method, seed) in done:
            print(f"[{idx}/{len(pairs)}] SKIP {tag} (matching successful metrics)", flush=True)
            continue
        result_dir = Path(RESULTS_DIR) / tag
        result_dir.mkdir(parents=True, exist_ok=True)
        log_file = result_dir / f"{tag}.log"
        cmd = build_command(method, seed)
        identity = run_identity(cmd, fingerprint)
        print(f"[{idx}/{len(pairs)}] START {tag} on GPU {gpu_id}", flush=True)
        start = time.time()
        try:
            with log_file.open("w") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            acc, forgetting = extract_metrics(log_file)
            compute_summary = parse_compute_summary(log_file.read_text(errors="replace")) if log_file.exists() else None
            success = rc == 0 and acc is not None
            data = {"method": method, "seed": seed, "status": "COMPLETED" if success else "FAILED",
                    "final_accuracy": acc if success else None, "forgetting": forgetting,
                    "compute_summary": compute_summary,
                    "returncode": rc, "elapsed_seconds": time.time() - start,
                    "timestamp": time.time(), "run_identity": identity}
            if not success:
                data["error"] = "Child failed or final five-task accuracy missing"
        except OSError as err:
            success = False
            data = {"method": method, "seed": seed, "status": "FAILED",
                    "error": str(err), "run_identity": identity}
        write_result(result_dir / "metrics.json", data)
        if success:
            with open(DONE_FILE, "a") as ledger:
                ledger.write(json.dumps([method, seed]) + "\n")
            hf_repo = os.environ.get("HF_REPO")
            if hf_repo:
                try:
                    upload_rc = subprocess.call([
                        "huggingface-cli", "upload", hf_repo, str(result_dir), tag,
                        "--repo-type", "dataset",
                    ])
                    if upload_rc != 0:
                        print(f"[WARN] Upload failed for {tag}; local results remain available", flush=True)
                except OSError as err:
                    print(f"[WARN] Upload failed for {tag}: {err}", flush=True)
        failures += not success
        print(f"[{idx}/{len(pairs)}] {data['status']} {tag} ({data.get('final_accuracy')}%)", flush=True)
    print(f"[Shard {shard_id}] Finished with {failures} failed runs", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
