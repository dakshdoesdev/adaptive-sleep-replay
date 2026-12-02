"""Offline risk-gate feasibility screen on strictly separated whole-seed trajectories."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .forgetting_prediction import score_metrics

POSITION = ("progress", "task_stage", "wake_since_replay", "no_replay_yet_global")
FEATURES = {
    "position_only": POSITION,
    "old_loss_and_position": ("old_total_ce", *POSITION),
    "old_total_drift": ("old_total_ce", *POSITION, "old_total_drift"),
    "decomposed_drift": ("old_total_ce", *POSITION, "within_old_drift",
                        "old_group_competition_drift"),
}


def conformal_offset(seed_max_overestimates, risk):
    """One-sided finite-sample order statistic, at the trajectory (seed) level."""
    if not math.isfinite(risk) or not 0 < risk < 1 or not seed_max_overestimates:
        raise ValueError("require calibration seeds and 0 < risk < 1")
    if not all(math.isfinite(x) for x in seed_max_overestimates):
        raise ValueError("nonfinite calibration residual")
    values = sorted(seed_max_overestimates)
    k = math.ceil((len(values) + 1) * (1 - risk) - 1e-12)
    # Do not infer safety from too few independent calibration trajectories.
    return None if k > len(values) else max(0., values[k - 1])


def matrix(rows, keys):
    return np.asarray([[r["features"][k] for k in keys] for r in rows], dtype=float)


def labels(rows):
    return np.asarray([r["effect"]["endpoint"]["net"] for r in rows], dtype=float)


def fit_ridge(rows, keys, regularization):
    X, y = matrix(rows, keys), labels(rows)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite training values")
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-12] = 1.
    Z = (X - mean) / scale
    # Intercept is not regularized.
    center = y.mean()
    coef = np.linalg.solve(Z.T @ Z + regularization * np.eye(len(keys)), Z.T @ (y - center))
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(),
            "intercept": float(center)}


def predict(rows, keys, fit):
    return (matrix(rows, keys) - fit["mean"]) / fit["scale"] @ fit["coef"] + fit["intercept"]


def validate_seeds(fit, calibration, test):
    splits = [set(g) for g in (fit, calibration, test)]
    if not all(splits) or any(a & b for i, a in enumerate(splits) for b in splits[i + 1:]):
        raise ValueError("fit, calibration, and test require disjoint nonempty whole-seed sets")
    if any(not rows or any(r["seed"] != s for r in rows)
           for group in (fit, calibration, test) for s, rows in group.items()):
        raise ValueError("every trajectory must match its declared nonempty seed")


def evaluate(fit, calibration, test, *, risk=.1, threshold=0., regularization=1.):
    validate_seeds(fit, calibration, test)
    if not math.isfinite(threshold) or threshold < 0 or not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("invalid lower-bound threshold or regularization")
    fit_rows = [r for s in sorted(fit) for r in fit[s]]
    report = {"protocol": "phase10d-whole-seed-risk-gate-v1", "fit_seeds": sorted(fit),
              "calibration_seeds": sorted(calibration), "test_seeds": sorted(test),
              "risk": risk, "min_ce_gain": threshold, "ridge_penalty": regularization,
              "safety_scope": ("Calibration assumes exchangeable, independent whole-seed trajectories "
                               "with fixed opportunity sampling; not a deployment guarantee."),
              "result_scope": "Offline fixed-reference effect at audited checkpoints; no deployed scheduler accuracy.",
              "controls": FEATURES, "models": {}}
    for name, keys in FEATURES.items():
        model = fit_ridge(fit_rows, keys, regularization)
        maxima = {s: float(np.max(predict(rows, keys, model) - labels(rows)))
                  for s, rows in calibration.items()}
        q = conformal_offset(list(maxima.values()), risk)
        by_seed = {}
        for s, rows in test.items():
            observed = labels(rows)
            prediction = predict(rows, keys, model)
            if not np.isfinite(observed).all() or not np.isfinite(prediction).all():
                raise ValueError("nonfinite test values")
            early = np.zeros(len(rows), dtype=bool) if q is None else prediction - q > threshold
            by_seed[s] = {"rank": score_metrics(prediction, observed, threshold),
                         "calibration_sufficient": q is not None,
                         "all_covered_by_lower_bound": None if q is None else bool(np.all(observed >= prediction - q)),
                         "opportunities": len(rows), "early": int(early.sum()),
                         "early_realized_below_threshold": int(np.sum((observed <= threshold) & early)),
                         "mean_realized_utility_vs_delay": float(np.mean(observed * early)),
                         "oracle_mean_utility_vs_delay": float(np.mean(np.maximum(observed, 0))),
                         "always_early_mean_utility_vs_delay": float(np.mean(observed))}
        report["models"][name] = {"model": model, "seed_max_overestimates": maxima,
                                   "calibration_offset": q, "by_test_seed": by_seed}
    return report


def load_group(paths, *, allow_smoke):
    result, signatures = {}, []
    for p in paths:
        summary = json.loads(p.with_name("summary.json").read_text())
        rows = [json.loads(r) for r in p.read_text().splitlines()]
        seed = summary["seed"]
        if (seed in result or summary["status"] != "COMPLETE" or summary["official_test_loaded"]
                or summary["protocol"] != "phase10d-past-probed-sleep-timing-v1"
                or len(rows) != summary["counts"]["pairs"]):
            raise ValueError("duplicate, incomplete or wrong-protocol source")
        if summary["smoke_only"] and not allow_smoke:
            raise ValueError("smoke data cannot be used as a scientific screen")
        result[seed] = rows
        signatures.append((summary["source_sha256"], summary["partition_sha256"],
                           {k: v for k, v in summary["config"].items() if k != "seed"}))
    return result, signatures


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "calibration", "test"):
        p.add_argument(f"--{name}", type=Path, nargs="+", required=True)
    p.add_argument("--risk", type=float, default=.1)
    p.add_argument("--min-ce-gain", type=float, default=0.)
    p.add_argument("--ridge-penalty", type=float, default=1.)
    p.add_argument("--allow-smoke", action="store_true", help="mechanics only; labels results as smoke")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    groups, signatures = [], []
    for name in ("fit", "calibration", "test"):
        data, sig = load_group(getattr(args, name), allow_smoke=args.allow_smoke)
        groups.append(data)
        signatures.extend(sig)
    if any(s != signatures[0] for s in signatures[1:]):
        p.error("source hashes, dataset partition and non-seed settings must match across trajectories")
    result = evaluate(*groups, risk=args.risk, threshold=args.min_ce_gain, regularization=args.ridge_penalty)
    result["smoke_only"] = args.allow_smoke
    result["source_signature"] = signatures[0]
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    main()
