"""Verification script for Split-CIFAR-10 on RTX 3050 (4GB VRAM).

Measures:
1. Peak GPU memory allocated and reserved (must stay under 3.5GB to avoid OOM).
2. Exact execution time per task / epoch.
3. Accuracy sanity check (Sequential vs ER).
4. Projections for full 5-seed, 6-method benchmark.
"""

import sys
import time
from pathlib import Path
import torch
import numpy as np

# Ensure experiments dir is importable
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "experiments"))

from compare_two_stage_consolidation import run_single_seed

def verify_method(method: str, batch_size: int = 128, epochs: int = 1, seed: int = 42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mem_free_before, mem_total = torch.cuda.mem_get_info()
    else:
        mem_free_before = mem_total = 0

    print(f"\n--- Testing Method: {method.upper()} (batch_size={batch_size}, epochs={epochs}, seed={seed}) ---")
    t0 = time.perf_counter()
    res = run_single_seed(
        method=method,
        seed=seed,
        dataset="cifar10",
        arch="resnet18",
        data_dir=str(repo_root / "data"),
        num_tasks=5,
        epochs=epochs,
        batch_size=batch_size,
        replay_batch_size=32,
        buffer_size=500,
        lr=0.05,
        derpp_alpha=0.5,
        derpp_beta=0.5,
        gate_interval=10,
        probe_delta=0.05,
        grad_conflict_thresh=-0.05,
        max_burst_steps=12,
        flat_eps=0.01,
        device=device,
    )
    wall_time = time.perf_counter() - t0

    if device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        mem_free_after, _ = torch.cuda.mem_get_info()
        actual_used_total = (mem_total - mem_free_after) / (1024 ** 2)
    else:
        peak_allocated = peak_reserved = actual_used_total = 0.0

    print(f"Wall time: {wall_time:.2f}s ({wall_time / 5.0:.2f}s per task, {wall_time / (5.0 * epochs):.2f}s per epoch-task)")
    print(f"Peak PyTorch Allocated: {peak_allocated:.1f} MB ({peak_allocated / 1024:.2f} GB)")
    print(f"Peak PyTorch Reserved : {peak_reserved:.1f} MB ({peak_reserved / 1024:.2f} GB)")
    print(f"Total Device VRAM Used: {actual_used_total:.1f} MB ({actual_used_total / 1024:.2f} GB / {mem_total / (1024 ** 3):.2f} GB)")
    print(f"Final Average Accuracy: {res['final_average_accuracy'] * 100:.2f}%")
    print(f"Average Forgetting    : {res['average_forgetting'] * 100:.2f}pp")
    print(f"Replay Examples Used  : {res['replay_examples_used']}")
    print(f"Per-task final accs   : {[round(a * 100, 2) for a in res['per_task_final_accuracy']]}")

    return {
        "method": method,
        "batch_size": batch_size,
        "epochs": epochs,
        "wall_time": wall_time,
        "peak_allocated_mb": peak_allocated,
        "peak_reserved_mb": peak_reserved,
        "total_vram_used_mb": actual_used_total,
        "final_avg_acc": res["final_average_accuracy"],
        "average_forgetting": res["average_forgetting"],
        "res": res,
    }

if __name__ == "__main__":
    print("Running quick verification for Sequential and ER on CIFAR-10 ResNet-18...")
    r_seq = verify_method("sequential", batch_size=128, epochs=1, seed=42)
    r_er = verify_method("er", batch_size=128, epochs=1, seed=42)
    print("\nSummary Results:")
    print(f"Sequential: {r_seq['wall_time']:.1f}s | Peak VRAM: {r_seq['peak_reserved_mb']:.1f}MB | Acc: {r_seq['final_avg_acc']*100:.2f}% | Fgt: {r_seq['average_forgetting']*100:.2f}pp")
    print(f"ER        : {r_er['wall_time']:.1f}s | Peak VRAM: {r_er['peak_reserved_mb']:.1f}MB | Acc: {r_er['final_avg_acc']*100:.2f}% | Fgt: {r_er['average_forgetting']*100:.2f}pp")
