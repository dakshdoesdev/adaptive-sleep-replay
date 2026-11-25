#!/usr/bin/env python3
"""
scripts/generate_pareto_artifacts.py
Audited, zero-fabrication aggregation & statistical inference for Phase 8+ Mammoth benchmarks.
"""

import argparse
import glob
import json
import math
import os
import sys
import numpy as np
import torch
from scipy import stats

DEV_SEEDS = [42, 43, 44, 45, 46]
EVAL_SEEDS = [47, 48, 49, 50, 51]
ALL_SEEDS = DEV_SEEDS + EVAL_SEEDS

# Exact per-sample FLOPs measured via PyTorch FlopCounterMode on Mammoth ResNet-18 (3x32x32)
FWD_GFLOPS = 1.11084544
BWD_GFLOPS = 2.218151936
FWD_BWD_GFLOPS = FWD_GFLOPS + BWD_GFLOPS


def _finite_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    val = float(val)
    return val if math.isfinite(val) else None


def load_results(bundle_dirs):
    """
    Loads valid COMPLETED per-run metrics from JSON files.
    Excludes FAILED/non-finite entries, preserves 0.0, deduplicates identical records,
    and raises ValueError on conflicting duplicate records for the same (method, seed).
    """
    results = {}
    for bdir in bundle_dirs:
        if not os.path.exists(bdir):
            continue
        files = sorted(glob.glob(os.path.join(bdir, "**", "*.json"), recursive=True))
        for path in files:
            try:
                with open(path, "r") as f:
                    raw = json.load(f)
            except (OSError, ValueError):
                continue

            entries = []
            if isinstance(raw, dict) and "method" in raw and "seed" in raw:
                entries.append(raw)
            elif isinstance(raw, dict):
                for m_key, s_map in raw.items():
                    if isinstance(s_map, dict):
                        for s_key, rec in s_map.items():
                            if isinstance(rec, dict):
                                r_copy = dict(rec)
                                r_copy.setdefault("method", m_key)
                                r_copy.setdefault("seed", int(s_key))
                                entries.append(r_copy)

            for rec in entries:
                if rec.get("status") != "COMPLETED":
                    continue
                m = rec.get("method")
                s = rec.get("seed")
                if not m or isinstance(s, bool) or s is None:
                    continue
                s = int(s)
                acc = rec.get("final_accuracy")
                if acc is None:
                    acc = rec.get("final_acc")
                if acc is None:
                    acc = rec.get("acc")
                acc_val = _finite_number(acc)
                if acc_val is None:
                    continue

                el = _finite_number(rec.get("elapsed") if rec.get("elapsed") is not None else rec.get("elapsed_seconds"))
                record = {
                    "accuracy": acc_val,
                    "elapsed": el,
                    "forgetting": _finite_number(rec.get("forgetting")),
                    "compute_summary": rec.get("compute_summary"),
                }
                existing = results.get(m, {}).get(s)
                if existing is not None:
                    if not math.isclose(existing["accuracy"], record["accuracy"], rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError(f"Conflicting duplicate records for {m} seed {s}: {existing['accuracy']} vs {record['accuracy']}")
                    continue
                results.setdefault(m, {})[s] = record
    return results


def _holm_adjust(p_values):
    """Exact step-down Holm-Bonferroni correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev_max, p * (m - rank)))
        adjusted[orig_idx] = val
        prev_max = val
    return adjusted


def paired_tests(results, seeds=None):
    """
    Runs paired two-sided Student t-tests & Wilcoxon tests across common seeds
    for two_stage_pud / two_stage_cld vs ER and DER++ with Holm-Bonferroni correction.
    """
    seeds = ALL_SEEDS if seeds is None else list(seeds)
    contrasts = []
    for cand in ("two_stage_pud", "two_stage_cld"):
        if cand not in results:
            continue
        for base in ("er", "derpp"):
            if base not in results:
                continue
            common = [s for s in seeds if s in results[cand] and s in results[base]]
            if len(common) < 2:
                continue
            cv = [results[cand][s]["accuracy"] for s in common]
            bv = [results[base][s]["accuracy"] for s in common]
            diff = np.array(cv) - np.array(bv)
            if np.allclose(diff, 0.0):
                p_t = 1.0
                t_stat = 0.0
            else:
                t_stat, p_t = stats.ttest_rel(cv, bv)
                p_t = float(p_t) if math.isfinite(p_t) else 1.0
            try:
                _, p_w = stats.wilcoxon(cv, bv)
                p_w = float(p_w) if math.isfinite(p_w) else 1.0
            except ValueError:
                p_w = 1.0
            contrasts.append({
                "candidate": cand,
                "baseline": base,
                "seeds": common,
                "n": len(common),
                "mean_diff": float(np.mean(diff)),
                "t_stat": float(t_stat),
                "p_unadjusted": p_t,
                "p_wilcoxon": p_w,
            })
    holm = _holm_adjust([c["p_unadjusted"] for c in contrasts])
    for c, ph in zip(contrasts, holm):
        c["p_holm_four_contrasts"] = ph
    return contrasts


def load_forgetting_from_logs_pyd(raw_root="artifacts/phase_08_kaggle_raw"):
    """Extracts exact Class-IL final accuracy, forgetting (pp), and BWT from logs.pyd."""
    ns = {"device": torch.device, "np": np, "array": np.array, "float64": np.float64}
    out = {}
    for path in sorted(glob.glob(os.path.join(raw_root, "vendor/mammoth/data/results/class-il/seq-cifar10/*/logs.pyd"))):
        m = os.path.basename(os.path.dirname(path))
        out.setdefault(m, {})
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = eval(line, {"__builtins__": {}}, ns)
                except Exception:
                    continue
                s = int(rec["seed"])
                f_vals = []
                for j in range(1, 5):
                    r_tj = [float(rec[f"accuracy_{j}_task{t}"]) for t in range(j, 5) if f"accuracy_{j}_task{t}" in rec]
                    r_5j = rec.get(f"accuracy_{j}_task5")
                    if r_tj and r_5j is not None:
                        f_vals.append(max(r_tj) - float(r_5j))
                out[m][s] = {
                    "accuracy": float(rec["accmean_task5"]),
                    "forgetting": float(np.mean(f_vals)) if f_vals else None,
                }
    return out


def generate_report(results, extra_logs=None):
    if not results:
        raise ValueError("No valid results found.")
    summary = {}
    print("=" * 95)
    print(f"{'Method':<18} | {'Dev (42-46)':<15} | {'Eval (47-51)':<15} | {'Overall Acc (%)':<18} | {'Forgetting (pp)':<16}")
    print("-" * 95)
    for m in sorted(results.keys()):
        md = results[m]
        dev = [md[s]["accuracy"] for s in DEV_SEEDS if s in md]
        ev = [md[s]["accuracy"] for s in EVAL_SEEDS if s in md]
        all_v = [d["accuracy"] for d in md.values()]
        fgts = [
            extra_logs[m][s]["forgetting"]
            for s in md
            if extra_logs and m in extra_logs and s in extra_logs[m] and extra_logs[m][s].get("forgetting") is not None
        ]
        d_s = f"{np.mean(dev):.2f}±{np.std(dev, ddof=1):.2f}" if len(dev) > 1 else (f"{dev[0]:.2f}" if dev else "--")
        e_s = f"{np.mean(ev):.2f}±{np.std(ev, ddof=1):.2f}" if len(ev) > 1 else (f"{ev[0]:.2f}" if ev else "--")
        a_m = float(np.mean(all_v))
        a_sd = float(np.std(all_v, ddof=1)) if len(all_v) > 1 else 0.0
        f_s = f"{np.mean(fgts):.2f}±{np.std(fgts, ddof=1):.2f}" if len(fgts) > 1 else "--"
        print(f"{m:<18} | {d_s:<15} | {e_s:<15} | {a_m:.2f}±{a_sd:.2f} (n={len(all_v)}) | {f_s:<16}")
        summary[m] = {"n": len(all_v), "mean": a_m, "std": a_sd, "forgetting_mean": float(np.mean(fgts)) if fgts else None}
    print("-" * 95)
    for c in paired_tests(results, ALL_SEEDS):
        print(
            f"[Paired] {c['candidate']:<14} vs {c['baseline']:<6} (N={c['n']}): "
            f"diff={c['mean_diff']:+.2f}% | t={c['t_stat']:+.3f} (p={c['p_unadjusted']:.4f}, p_holm={c['p_holm_four_contrasts']:.4f})"
        )
    print("=" * 95)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", default=["artifacts/phase_08_checkpoints"])
    args = parser.parse_args()
    res = load_results(args.dirs)
    extra = load_forgetting_from_logs_pyd()
    generate_report(res, extra_logs=extra)
