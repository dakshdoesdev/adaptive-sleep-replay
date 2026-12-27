"""Preregistered Phase 13A timing × optimizer momentum diagnostic."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import torch

from . import phase12_fixed_placement as p12

LABELS = ("reference_early", "reference_late", "plain_early", "plain_late")
SEEDS = (54, 55, 56, 57)
METRICS = ("final_last_task_accuracy", "final_old_accuracy",
           "final_class_il_accuracy", "mean_forgetting", "newest_task_masked")


def arm_summary(arm):
    return {k: (arm["tasks"][-1]["task_masked_diagnostic"][-1] if k == "newest_task_masked"
                else arm[k]) for k in METRICS}


def effects(arms):
    rows = {label: arm_summary(arms[label]) for label in LABELS}
    delta = {name: {k: 100 * (rows[f"{name}_early"][k] - rows[f"{name}_late"][k])
                    for k in METRICS} for name in ("reference", "plain")}
    return {"early_minus_late_pp": delta, "interaction_pp": {
        k: delta["plain"][k] - delta["reference"][k] for k in METRICS}}


def matching(a, b, window):
    # p12's offset check concerns early versus late only; equal placement
    # must instead have identical slots for every task.
    if a["offset"] != b["offset"]:
        early, late = (a, b) if a["offset"] == 0 else (b, a)
        return p12.budget_checks(early, late, window)
    checks = p12.budget_checks(a, b, window)
    del checks["early_and_late_offsets"]
    checks["same_slots"] = [x["chosen_slots"] for x in a["tasks"]] == [
        x["chosen_slots"] for x in b["tasks"]]
    return checks


def validate_counts(arm, smoke):
    expected = (16, 16, 256, 2, 32, 40) if smoke else (2160, 2160, 276480, 432, 55296, 500)
    actual = tuple(arm[k] for k in ("wake_steps", "optimizer_steps", "wake_examples",
                                   "replay_steps", "replay_examples")) + (
                                       arm["tasks"][-1]["memory_examples"],)
    if actual != expected:
        raise RuntimeError(f"unexpected counts: {actual} != {expected}")


def decision(seed_reports):
    k = METRICS[0]
    refs = [r["effects"]["early_minus_late_pp"]["reference"][k] for r in seed_reports]
    interactions = [r["effects"]["interaction_pp"][k] for r in seed_reports]
    ref_mean, int_mean = round(statistics.mean(refs), 10), round(statistics.mean(interactions), 10)
    complete = tuple(r["config"]["seed"] for r in seed_reports) == SEEDS
    ref_pass = complete and ref_mean <= -2 and sum(x < 0 for x in refs) >= 3
    return {"reference_mean_pp": ref_mean, "interaction_mean_pp": int_mean,
            "replicated_reference_penalty": ref_pass,
            "prioritize_replication": ref_pass and int_mean >= 2
            and sum(x > 0 for x in interactions) >= 3}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--seed", type=int, choices=SEEDS, help="Run one registered seed as a partial study")
    opts = p.parse_args(argv)
    device = torch.device(opts.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if device.type == "cpu" and not opts.smoke:
        p.error("full Phase 13A requires authorized CUDA compute")
    torch.set_num_threads(2)
    xs, ys, train, held = p12.partitions(opts.data_dir)
    opts.out.mkdir(parents=True, exist_ok=False)
    sources = ("phase13_momentum.py", "phase12_fixed_placement.py", "phase10_balance.py",
               "phase10_training.py", "replay_quota.py", "replay_utility.py",
               "forgetting_prediction.py", "compare_two_stage_consolidation.py")
    source_hashes = {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                     for f in sources}
    reports = []
    for index, seed in enumerate((913,) if opts.smoke else SEEDS):
        if opts.seed is not None and seed != opts.seed:
            continue
        root = opts.out / f"seed-{seed}"
        root.mkdir()
        config = dict(seed=seed, tasks=2 if opts.smoke else 5, epochs=1 if opts.smoke else 6,
                      steps_per_epoch=8 if opts.smoke else 0, batch_size=16 if opts.smoke else 128,
                      replay_per_wake=4 if opts.smoke else 32, buffer_size=100 if opts.smoke else 500,
                      warmup=4 if opts.smoke else 32, window=4, lr=.08, no_aug=False,
                      verify_transformed_batches=opts.smoke)
        order = LABELS[index:] + LABELS[:index]
        limit = 12 if opts.smoke else None
        evals = [np.asarray(held[2*t][:limit] + held[2*t+1][:limit])
                 for t in range(config["tasks"])]
        for no_amp in ((True,) if device.type == "cpu" else (False, True)):
            args = SimpleNamespace(**config, no_amp=no_amp)
            schedules, _ = p12.make_schedules(args, ys.numpy(), train)
            report = {"protocol": "phase13a-momentum-v1", "config": vars(args), "complete": False,
                      "official_test_loaded": False, "smoke_only": opts.smoke,
                      "source_sha256": source_hashes, "order": order, "torch": str(torch.__version__),
                      "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                      "heldout_partition_sha256": hashlib.sha256(json.dumps(held).encode()).hexdigest(),
                      "optimizer": {"reference": {"momentum": .9, "nesterov": True},
                                    "plain": {"momentum": 0., "nesterov": False}},
                      "arms": {}}
            if opts.seed is not None:
                report["partial_study"] = True
            try:
                for label in order:
                    recipe, placement = label.split("_")
                    arm = p12.fit(args, placement, xs, ys, schedules, evals, device,
                                  momentum=report["optimizer"][recipe]["momentum"])
                    validate_counts(arm, opts.smoke)
                    report["arms"][label] = arm
                    p12.save(report, root)
            except RuntimeError as exc:
                if no_amp or "skipped AMP update" not in str(exc):
                    raise
                p12.save({**report, "failure": "AMP update skipped"}, root)
                (root / "summary.json").rename(root / "amp-rejected.json")
                continue
            arms = report["arms"]
            checks = {f"{a}_vs_{b}": matching(arms[a], arms[b], args.window)
                      for a, b in itertools.combinations(LABELS, 2)}
            report["matching"] = checks
            if not all(all(group.values()) for group in checks.values()):
                p12.save(report, root)
                raise RuntimeError("all-arm matching failed")
            report["effects"] = effects(arms)
            report["complete"] = True
            p12.save(report, root)
            reports.append(report)
            break
    if not opts.smoke:
        p12.save({"complete": len(reports) == len(SEEDS),
                  **({"partial_study": True} if opts.seed is not None else {}),
                  "seeds": [r["config"]["seed"] for r in reports],
                  "seed_effects": {r["config"]["seed"]: r["effects"] for r in reports},
                  "decision": decision(reports)}, opts.out)
    return reports


if __name__ == "__main__":
    main()
